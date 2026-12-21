"""
RePixel Lightweight CPU-Only Python Image Processing Service (v3.0.0-lowram).

Retained tools (3 only):
  1. POST /api/ai/upscale       -> Tiled Lanczos4 + Iterative Back-Projection (explicitly non-AI)
  2. POST /api/ai/color-enhance -> Adaptive OpenCV LAB/HSV/YCrCb color enhancement
  3. POST /api/ai/restore-photo -> Lightweight OpenCV conservative photo restoration

Zero PyTorch / TorchVision / CUDA / Triton dependencies.
All endpoints enforce HMAC-SHA256 authentication and share a global
single-inference admission controller sized for 512 MB RAM CPU containers.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import hmac
import io
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image

from color_enhancer import ColorEnhanceError, ColorEnhancer, parse_mode, parse_strength
from photo_restorer import LightweightPhotoRestorer, PhotoRestoreError
from upscaler import (
    LightweightUpscalerManager,
    UpscalerError,
    cleanup_stale_temp_files,
    get_process_rss_mb,
    get_system_resources,
)


def load_env_file(path: Path, ignore_keys: set[str] | None = None) -> None:
    if not path.exists():
        return
    skip = ignore_keys or set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in skip:
            continue
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parent
load_env_file(BASE_DIR / ".env")
# Load shared secret locally from repixel-server/.env without hijacking Node's PORT.
load_env_file(BASE_DIR.parent / "repixel-server" / ".env", ignore_keys={"PORT"})

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("repixel.ai_service")

SERVICE_VERSION = "3.0.0-lowram"
AI_SERVICE_SECRET = os.environ.get("AI_SERVICE_SECRET", "").strip()
PORT = int(os.environ.get("AI_SERVICE_PORT") or os.environ.get("PORT") or "8000")
MAX_TIMESTAMP_SKEW_SECONDS = 300

# Strict low-RAM defaults (override via env after benchmarking)
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "10"))
MAX_DOWNLOAD_BYTES = int(
    os.environ.get("REPIXEL_MAX_INPUT_BYTES", str(int(max(1.0, MAX_UPLOAD_MB) * 1024 * 1024)))
)
MAX_CONCURRENT_INFERENCES = max(1, int(os.environ.get("MAX_CONCURRENT_INFERENCES", "1")))
MAX_WAITING_REQUESTS = max(
    0,
    int(
        os.environ.get("MAX_WAITING_REQUESTS")
        or os.environ.get("REPIXEL_MAX_WAITING_REQUESTS")
        or "2"
    ),
)
QUEUE_WAIT_SEC = max(5, int(os.environ.get("REPIXEL_QUEUE_WAIT_SEC", "60")))
SUPPORTED_OUTPUT_FORMATS = {"PNG", "JPEG", "JPG", "WEBP"}
ACTIVE_TOOL_ENDPOINTS = ("upscale", "color-enhance", "restore-photo")

# Global admission control: at most MAX_CONCURRENT_INFERENCES active + MAX_WAITING_REQUESTS waiting
_max_in_flight = MAX_CONCURRENT_INFERENCES + MAX_WAITING_REQUESTS
_admission_lock = threading.Lock()
_in_flight_requests = 0
_active_requests = 0
_infer_semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)

app = Flask(__name__)

# Lightweight pure-OpenCV/Pillow managers (zero model weights loaded at startup)
upscaler_manager = LightweightUpscalerManager()
color_enhancer = ColorEnhancer()
photo_restorer = LightweightPhotoRestorer()


def log_structured(level: int, event: str, **fields) -> None:
    payload = {"event": event, **fields}
    logger.log(level, json.dumps(payload, default=str))


def sanitize_error_message(message: str) -> str:
    """Strip local filesystem paths so internals never leak to callers."""
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", str(message or ""))
    cleaned = re.sub(r"/(?:home|usr|var|tmp|opt|root|Users)/[^\s'\"]+", "[path]", cleaned)
    return cleaned.strip() or "Internal image processing error"


def verify_hmac_signature(raw_body: bytes, timestamp: str, signature: str) -> tuple[bool, str]:
    if not AI_SERVICE_SECRET:
        return False, "AI_SERVICE_SECRET is not configured"
    if not timestamp or not signature:
        return False, "Missing X-AI-Timestamp or X-AI-Signature"
    try:
        ts = int(timestamp)
    except ValueError:
        return False, "Invalid X-AI-Timestamp"

    if abs(int(time.time()) - ts) > MAX_TIMESTAMP_SKEW_SECONDS:
        return False, "Request timestamp expired"

    expected = hmac.new(
        AI_SERVICE_SECRET.encode("utf-8"),
        f"{timestamp}.{raw_body.decode('utf-8')}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected, signature):
        return False, "Invalid HMAC signature"
    return True, "ok"


def _acquire_inference_slot(timeout_sec: int = QUEUE_WAIT_SEC) -> bool:
    """Admits up to MAX_WAITING_REQUESTS queued behind MAX_CONCURRENT_INFERENCES active."""
    global _in_flight_requests, _active_requests
    with _admission_lock:
        if _in_flight_requests >= _max_in_flight:
            return False
        _in_flight_requests += 1

    acquired = _infer_semaphore.acquire(timeout=timeout_sec)
    if not acquired:
        with _admission_lock:
            _in_flight_requests = max(0, _in_flight_requests - 1)
        return False

    with _admission_lock:
        _active_requests += 1
    return True


def _release_inference_slot() -> None:
    global _in_flight_requests, _active_requests
    with _admission_lock:
        _active_requests = max(0, _active_requests - 1)
        _in_flight_requests = max(0, _in_flight_requests - 1)
    _infer_semaphore.release()


def fetch_input_image_with_timings(image_url: str) -> tuple[Image.Image, str, dict[str, float]]:
    parsed = urllib.parse.urlparse(str(image_url))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UpscalerError(
            "INVALID_INPUT_URL",
            "inputImageUrl must be a valid HTTP or HTTPS URL.",
            status_code=400,
        )

    t_dl = time.perf_counter()
    data = None
    last_dl_err = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                image_url,
                headers={"User-Agent": f"RePixel-AI-Service/{SERVICE_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read(MAX_DOWNLOAD_BYTES + 1)
            break
        except Exception as exc:
            last_dl_err = exc
            if attempt == 0:
                time.sleep(1.0)
    if data is None:
        raise UpscalerError(
            "INPUT_DOWNLOAD_FAILED",
            "Unable to download input image from storage. Please try again.",
            status_code=502,
            retryable=True,
        ) from last_dl_err
    download_ms = round((time.perf_counter() - t_dl) * 1000, 1)

    if len(data) > MAX_DOWNLOAD_BYTES:
        raise UpscalerError(
            "INPUT_FILE_TOO_LARGE",
            f"Input image exceeds maximum allowed file size ({MAX_UPLOAD_MB:g} MB).",
            status_code=400,
        )
    if not data:
        raise UpscalerError("EMPTY_IMAGE", "Input image file is empty.", status_code=400)

    t_dec = time.perf_counter()
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise UpscalerError(
            "INVALID_IMAGE",
            "Uploaded file could not be decoded as a valid image.",
            status_code=400,
            retryable=False,
        ) from exc
    decode_ms = round((time.perf_counter() - t_dec) * 1000, 1)
    del data

    source_format = (img.format or "PNG").upper()
    if source_format == "JPG":
        source_format = "JPEG"
    return img, source_format, {"downloadMs": download_ms, "decodeMs": decode_ms}


def encode_pil_to_base64(
    img: Image.Image,
    output_format: str = "PNG",
    icc_profile: bytes | None = None,
) -> tuple[str, str]:
    fmt = output_format.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in ("PNG", "JPEG", "WEBP"):
        fmt = "PNG"

    # Never drop alpha channel: upgrade JPEG request to PNG if transparency is present
    if fmt == "JPEG" and img.mode in ("RGBA", "LA", "PA"):
        fmt = "PNG"

    save_kwargs: dict = {}
    if fmt == "JPEG":
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        save_kwargs = {"quality": 95, "subsampling": 0}
    elif fmt == "WEBP":
        if img.mode in ("RGBA", "LA"):
            save_kwargs = {"lossless": True, "quality": 95, "method": 3}
        else:
            save_kwargs = {"quality": 95, "method": 3}
    else:
        save_kwargs = {"compress_level": 3}

    if icc_profile and fmt in ("PNG", "JPEG", "WEBP"):
        save_kwargs["icc_profile"] = icc_profile

    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    raw_bytes = buf.getvalue()
    buf.close()

    # Guard against Cloudinary free-tier 10 MB upload cap
    if len(raw_bytes) > 8.5 * 1024 * 1024 and fmt == "JPEG":
        fallback_buf = io.BytesIO()
        jpg_kwargs: dict = {"quality": 92, "optimize": True}
        if icc_profile:
            jpg_kwargs["icc_profile"] = icc_profile
        img.save(fallback_buf, format="JPEG", **jpg_kwargs)
        raw_bytes = fallback_buf.getvalue()
        fallback_buf.close()
    elif len(raw_bytes) > 9 * 1024 * 1024 and fmt == "PNG" and img.mode not in ("RGBA", "LA", "PA"):
        fmt = "JPEG"
        fallback_buf = io.BytesIO()
        jpg_img = img if img.mode in ("RGB", "L") else img.convert("RGB")
        jpg_kwargs = {"quality": 95, "subsampling": 0}
        if icc_profile:
            jpg_kwargs["icc_profile"] = icc_profile
        jpg_img.save(fallback_buf, format="JPEG", **jpg_kwargs)
        raw_bytes = fallback_buf.getvalue()
        fallback_buf.close()

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    del raw_bytes
    return b64, fmt.lower()


def parse_upscale_factor(settings: dict) -> int:
    raw = settings.get("scale", settings.get("upscaleFactor", 2))
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise UpscalerError("INVALID_UPSCALE_FACTOR", "Upscale factor must be 2 or 4.", status_code=400)
    if val not in (2, 4):
        raise UpscalerError("INVALID_UPSCALE_FACTOR", "Upscale factor must be 2 or 4.", status_code=400)
    return val


def _authorize_request() -> tuple[bool, dict, str | None, int]:
    raw_body = request.get_data()
    timestamp = request.headers.get("X-AI-Timestamp", "")
    signature = request.headers.get("X-AI-Signature", "")
    valid, reason = verify_hmac_signature(raw_body, timestamp, signature)
    if not valid:
        return False, {}, reason, 401
    payload = request.get_json(silent=True) or {}
    return True, payload, None, 200


@app.get("/health")
def health():
    cleanup_stale_temp_files(
        upscaler_manager.config.temp_dir,
        upscaler_manager.config.temp_max_age_sec,
    )
    upscaler_health = upscaler_manager.health_status()
    color_health = color_enhancer.health_status()
    restore_health = photo_restorer.health_status()
    resources = get_system_resources()

    all_ready = bool(
        upscaler_health.get("ready")
        and color_health.get("ready")
        and restore_health.get("ready")
    )

    with _admission_lock:
        active_reqs = _active_requests
        in_flight = _in_flight_requests

    return jsonify(
        {
            "status": "ok" if all_ready else "degraded",
            "service": "repixel-ai-service",
            "version": SERVICE_VERSION,
            "runtime": "cpu-only",
            "cudaAvailable": False,
            "device": "cpu",
            "secretConfigured": bool(AI_SERVICE_SECRET),
            "ready": all_ready,
            "totalRamMb": resources["totalRamMb"],
            "availableRamMb": resources["availableRamMb"],
            "processRssMb": resources["processRssMb"],
            "memoryWarning": upscaler_health.get("memoryWarning"),
            "loadedModels": [],
            "tools": list(ACTIVE_TOOL_ENDPOINTS),
            "endpoints": [f"/api/ai/{key}" for key in ACTIVE_TOOL_ENDPOINTS],
            "toolStatus": {
                "upscale": upscaler_health,
                "color-enhance": color_health,
                "restore-photo": restore_health,
            },
            "supportsDynamicEndpoints": False,
            "limits": {
                "maxUploadMb": MAX_UPLOAD_MB,
                "maxInputDim": upscaler_manager.config.max_input_dim,
                "maxOutputDim": upscaler_manager.config.max_output_dim,
                "timeoutSec": upscaler_manager.config.timeout_sec,
            },
            "concurrency": {
                "activeRequests": active_reqs,
                "inFlightRequests": in_flight,
                "maxConcurrentInferences": MAX_CONCURRENT_INFERENCES,
                "maxWaitingRequests": MAX_WAITING_REQUESTS,
                "queueWaitSec": QUEUE_WAIT_SEC,
            },
            # Backward-compatible nested sections
            "upscaler": upscaler_health,
            "colorEnhancer": color_health,
            "photoRestorer": restore_health,
        }
    )


@app.post("/api/ai/upscale")
def handle_upscale():
    ok, payload, reason, err_code = _authorize_request()
    if not ok:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), err_code

    request_id = request.headers.get("X-Request-Id") or None
    job_id = payload.get("jobId")
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    settings = payload.get("settings") or {}
    acquired = False
    t_req_start = time.perf_counter()
    rss_before = get_process_rss_mb()

    try:
        scale = parse_upscale_factor(settings)
        req_format = str(settings.get("outputFormat", "")).upper().strip()
        if req_format and req_format not in SUPPORTED_OUTPUT_FORMATS:
            raise UpscalerError(
                "UNSUPPORTED_OUTPUT_FORMAT",
                "outputFormat must be PNG, JPEG, or WebP.",
                status_code=400,
            )

        acquired = _acquire_inference_slot()
        if not acquired:
            raise UpscalerError(
                "AI_WORKER_BUSY",
                "The image processing queue is currently busy. Please retry shortly.",
                status_code=503,
                retryable=True,
            )

        input_img, source_fmt, io_timings = fetch_input_image_with_timings(input_url)
        result = upscaler_manager.upscale_image(input_img, scale=scale, source_format=source_fmt)
        del input_img
        out_img = result["image"]

        desired_fmt = req_format or (source_fmt if source_fmt in ("PNG", "JPEG", "WEBP") else "PNG")
        if result["hasAlpha"] and desired_fmt == "JPEG":
            desired_fmt = "PNG"

        t_enc = time.perf_counter()
        output_b64, final_fmt = encode_pil_to_base64(
            out_img,
            desired_fmt,
            icc_profile=result.get("iccProfile"),
        )
        del out_img
        gc.collect()
        encode_ms = round((time.perf_counter() - t_enc) * 1000, 1)
        total_ms = round((time.perf_counter() - t_req_start) * 1000, 1)
        rss_after = get_process_rss_mb()

        timings = {
            **io_timings,
            **(result.get("timings") or {}),
            "encodeMs": encode_ms,
            "totalMs": total_ms,
        }

        log_structured(
            logging.INFO,
            "upscale_completed",
            requestId=request_id,
            jobId=job_id,
            toolName="image_upscaling",
            scale=scale,
            engine=result["engine"],
            processingMethod=result["processingMethod"],
            isAIEnhanced=result["isAIEnhanced"],
            inputSize=result["originalDimensions"],
            outputSize=result["enhancedDimensions"],
            tileCount=result.get("tileCount"),
            format=final_fmt,
            rssBeforeMb=rss_before,
            rssAfterMb=rss_after,
            durationMs=total_ms,
        )

        return jsonify(
            {
                "jobId": job_id,
                "toolName": payload.get("toolName") or "image_upscaling",
                "modelId": payload.get("modelId") or result["modelName"],
                "modelName": result["modelName"],
                "engine": result["engine"],
                "engineLabel": result["engineLabel"],
                "processingMethod": result["processingMethod"],
                "isAIEnhanced": result["isAIEnhanced"],
                "fallbackReason": result["fallbackReason"],
                "engineNotice": result["fallbackReason"],
                "upscaleFactor": scale,
                "device": "cpu",
                "tileSize": result["tileSize"],
                "tileCount": result.get("tileCount"),
                "deblockApplied": result.get("deblockApplied", False),
                "noiseReductionApplied": result.get("noiseReductionApplied", False),
                "edgeSharpenApplied": result.get("edgeSharpenApplied", False),
                "upscaleParams": result.get("upscaleParams"),
                "format": final_fmt,
                "originalDimensions": result["originalDimensions"],
                "enhancedDimensions": result["enhancedDimensions"],
                "width": result["enhancedDimensions"]["width"],
                "height": result["enhancedDimensions"]["height"],
                "processingDurationMs": total_ms,
                "timings": timings,
                "analysis": result.get("analysis"),
                "resources": {
                    **(result.get("resources") or {}),
                    "rssBeforeMb": rss_before,
                    "rssAfterMb": rss_after,
                },
                "outputBase64": output_b64,
            }
        )
    except UpscalerError as exc:
        log_structured(
            logging.WARNING,
            "upscale_failed",
            requestId=request_id,
            jobId=job_id,
            toolName="image_upscaling",
            code=exc.code,
            statusCode=exc.status_code,
            retryable=exc.retryable,
            message=exc.message,
        )
        return (
            jsonify({"code": exc.code, "message": exc.message, "retryable": exc.retryable}),
            exc.status_code,
        )
    except Exception as exc:
        log_structured(
            logging.ERROR,
            "upscale_unexpected_error",
            requestId=request_id,
            jobId=job_id,
            toolName="image_upscaling",
            errorType=type(exc).__name__,
            message=sanitize_error_message(str(exc)),
        )
        return (
            jsonify(
                {
                    "code": "AI_PROCESSING_FAILED",
                    "message": "Image upscaling failed due to an internal processing error.",
                    "retryable": False,
                }
            ),
            500,
        )
    finally:
        if acquired:
            _release_inference_slot()


@app.post("/api/ai/color-enhance")
def handle_color_enhance():
    ok, payload, reason, err_code = _authorize_request()
    if not ok:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), err_code

    request_id = request.headers.get("X-Request-Id") or None
    job_id = payload.get("jobId")
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    settings = payload.get("settings") or {}
    acquired = False
    t_req_start = time.perf_counter()
    rss_before = get_process_rss_mb()

    try:
        mode = parse_mode(settings)
        strength = parse_strength(settings)
        req_format = str(settings.get("outputFormat", "")).upper().strip()
        if req_format and req_format not in SUPPORTED_OUTPUT_FORMATS:
            raise ColorEnhanceError(
                "UNSUPPORTED_OUTPUT_FORMAT",
                "outputFormat must be PNG, JPEG, or WebP.",
                status_code=400,
            )

        acquired = _acquire_inference_slot()
        if not acquired:
            raise ColorEnhanceError(
                "AI_WORKER_BUSY",
                "The image processing queue is currently busy. Please retry shortly.",
                status_code=503,
                retryable=True,
            )

        input_img, source_fmt, io_timings = fetch_input_image_with_timings(input_url)
        result = color_enhancer.enhance_image(input_img, mode=mode, strength=strength)
        del input_img
        out_img = result["image"]

        desired_fmt = req_format or (source_fmt if source_fmt in ("PNG", "JPEG", "WEBP") else "PNG")
        if result["hasAlpha"] and desired_fmt == "JPEG":
            desired_fmt = "PNG"

        t_enc = time.perf_counter()
        output_b64, final_fmt = encode_pil_to_base64(
            out_img,
            desired_fmt,
            icc_profile=result.get("iccProfile"),
        )
        del out_img
        gc.collect()
        encode_ms = round((time.perf_counter() - t_enc) * 1000, 1)
        total_ms = round((time.perf_counter() - t_req_start) * 1000, 1)
        rss_after = get_process_rss_mb()

        log_structured(
            logging.INFO,
            "color_enhance_completed",
            requestId=request_id,
            jobId=job_id,
            toolName="color_enhancement",
            mode=mode,
            engine=result["engine"],
            inputSize=result["originalDimensions"],
            outputSize=result["enhancedDimensions"],
            format=final_fmt,
            rssBeforeMb=rss_before,
            rssAfterMb=rss_after,
            durationMs=total_ms,
        )

        return jsonify(
            {
                "jobId": job_id,
                "toolName": payload.get("toolName") or "color_enhancement",
                "modelId": payload.get("modelId") or "repixel-color-enhance-v1",
                "engine": result["engine"],
                "processingMethod": result["processingMethod"],
                "isAIEnhanced": result["isAIEnhanced"],
                "enhancementMode": mode,
                "format": final_fmt,
                "hasAlpha": result["hasAlpha"],
                "isGrayscale": result["isGrayscale"],
                "originalDimensions": result["originalDimensions"],
                "enhancedDimensions": result["enhancedDimensions"],
                "width": result["enhancedDimensions"]["width"],
                "height": result["enhancedDimensions"]["height"],
                "analysis": result["analysis"],
                "processingDurationMs": total_ms,
                "timings": {
                    **io_timings,
                    "inferenceMs": result["processingDurationMs"],
                    "encodeMs": encode_ms,
                    "totalMs": total_ms,
                },
                "resources": {"rssBeforeMb": rss_before, "rssAfterMb": rss_after},
                "outputBase64": output_b64,
            }
        )
    except (ColorEnhanceError, UpscalerError) as exc:
        log_structured(
            logging.WARNING,
            "color_enhance_failed",
            requestId=request_id,
            jobId=job_id,
            toolName="color_enhancement",
            code=exc.code,
            statusCode=exc.status_code,
            retryable=exc.retryable,
            message=exc.message,
        )
        return (
            jsonify({"code": exc.code, "message": exc.message, "retryable": exc.retryable}),
            exc.status_code,
        )
    except Exception as exc:
        log_structured(
            logging.ERROR,
            "color_enhance_unexpected_error",
            requestId=request_id,
            jobId=job_id,
            toolName="color_enhancement",
            errorType=type(exc).__name__,
            message=sanitize_error_message(str(exc)),
        )
        return (
            jsonify(
                {
                    "code": "AI_PROCESSING_FAILED",
                    "message": "Color enhancement failed due to an internal processing error.",
                    "retryable": False,
                }
            ),
            500,
        )
    finally:
        if acquired:
            _release_inference_slot()


@app.post("/api/ai/restore-photo")
def handle_restore_photo():
    ok, payload, reason, err_code = _authorize_request()
    if not ok:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), err_code

    request_id = request.headers.get("X-Request-Id") or None
    job_id = payload.get("jobId")
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    settings = payload.get("settings") or {}
    acquired = False
    t_req_start = time.perf_counter()
    rss_before = get_process_rss_mb()

    try:
        req_format = str(settings.get("outputFormat", "")).upper().strip()
        if req_format and req_format not in SUPPORTED_OUTPUT_FORMATS:
            raise PhotoRestoreError(
                "UNSUPPORTED_OUTPUT_FORMAT",
                "outputFormat must be PNG, JPEG, or WebP.",
                status_code=400,
            )

        acquired = _acquire_inference_slot()
        if not acquired:
            raise PhotoRestoreError(
                "AI_WORKER_BUSY",
                "The image processing queue is currently busy. Please retry shortly.",
                status_code=503,
                retryable=True,
            )

        input_img, source_fmt, io_timings = fetch_input_image_with_timings(input_url)
        result = photo_restorer.restore_image(input_img, settings=settings)
        del input_img
        out_img = result["image"]

        desired_fmt = req_format or (source_fmt if source_fmt in ("PNG", "JPEG", "WEBP") else "PNG")
        if result["hasAlpha"] and desired_fmt == "JPEG":
            desired_fmt = "PNG"

        t_enc = time.perf_counter()
        output_b64, final_fmt = encode_pil_to_base64(
            out_img,
            desired_fmt,
            icc_profile=result.get("iccProfile"),
        )
        del out_img
        gc.collect()
        encode_ms = round((time.perf_counter() - t_enc) * 1000, 1)
        total_ms = round((time.perf_counter() - t_req_start) * 1000, 1)
        rss_after = get_process_rss_mb()

        log_structured(
            logging.INFO,
            "restore_photo_completed",
            requestId=request_id,
            jobId=job_id,
            toolName="old_photo_restoration",
            engine=result["engine"],
            inputSize=result["originalDimensions"],
            outputSize=result["enhancedDimensions"],
            inpaintingApplied=result["restorationMetrics"]["inpaintingApplied"],
            scratchPct=result["restorationMetrics"]["scratchPixelsPercent"],
            format=final_fmt,
            rssBeforeMb=rss_before,
            rssAfterMb=rss_after,
            durationMs=total_ms,
        )

        return jsonify(
            {
                "jobId": job_id,
                "toolName": payload.get("toolName") or "old_photo_restoration",
                "modelId": payload.get("modelId") or result["modelName"],
                "engine": result["engine"],
                "processingMethod": result["processingMethod"],
                "isAIEnhanced": result["isAIEnhanced"],
                "engineNotice": result["engineNotice"],
                "colorizeRequested": result["colorizeRequested"],
                "colorizeSupported": result["colorizeSupported"],
                "format": final_fmt,
                "hasAlpha": result["hasAlpha"],
                "isGrayscale": result["isGrayscale"],
                "originalDimensions": result["originalDimensions"],
                "enhancedDimensions": result["enhancedDimensions"],
                "width": result["enhancedDimensions"]["width"],
                "height": result["enhancedDimensions"]["height"],
                "restorationMetrics": result["restorationMetrics"],
                "processingDurationMs": total_ms,
                "timings": {
                    **io_timings,
                    "inferenceMs": result["processingDurationMs"],
                    "encodeMs": encode_ms,
                    "totalMs": total_ms,
                },
                "resources": {"rssBeforeMb": rss_before, "rssAfterMb": rss_after},
                "outputBase64": output_b64,
            }
        )
    except (PhotoRestoreError, UpscalerError) as exc:
        log_structured(
            logging.WARNING,
            "restore_photo_failed",
            requestId=request_id,
            jobId=job_id,
            toolName="old_photo_restoration",
            code=exc.code,
            statusCode=exc.status_code,
            retryable=exc.retryable,
            message=exc.message,
        )
        return (
            jsonify({"code": exc.code, "message": exc.message, "retryable": exc.retryable}),
            exc.status_code,
        )
    except Exception as exc:
        log_structured(
            logging.ERROR,
            "restore_photo_unexpected_error",
            requestId=request_id,
            jobId=job_id,
            toolName="old_photo_restoration",
            errorType=type(exc).__name__,
            message=sanitize_error_message(str(exc)),
        )
        return (
            jsonify(
                {
                    "code": "AI_PROCESSING_FAILED",
                    "message": "Photo restoration failed due to an internal processing error.",
                    "retryable": False,
                }
            ),
            500,
        )
    finally:
        if acquired:
            _release_inference_slot()


@app.post("/api/ai/<tool_endpoint>")
def handle_removed_or_unknown_tool(tool_endpoint: str):
    return (
        jsonify(
            {
                "code": "UNSUPPORTED_TOOL",
                "message": f"Unsupported or removed AI endpoint: {tool_endpoint}",
            }
        ),
        404,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)
