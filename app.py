import base64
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

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image, ImageOps

from upscaler import RealESRGANManager, UpscalerError, cleanup_stale_temp_files
from color_enhancer import ColorEnhanceError, ColorEnhancer, parse_mode, parse_strength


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
load_env_file(BASE_DIR.parent / "repixel-server" / ".env", ignore_keys={"PORT"})

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("repixel.ai_service")

AI_SERVICE_SECRET = os.environ.get("AI_SERVICE_SECRET", "").strip()
PORT = int(os.environ.get("AI_SERVICE_PORT") or os.environ.get("PORT") or "8000")
MAX_TIMESTAMP_SKEW_SECONDS = 300
MAX_DOWNLOAD_BYTES = int(os.environ.get("REPIXEL_MAX_INPUT_BYTES", str(30 * 1024 * 1024)))
MAX_CONCURRENT_UPSCALE_WAITERS = max(1, int(os.environ.get("REPIXEL_MAX_WAITING_REQUESTS", "2")))
UPSCALE_QUEUE_WAIT_SEC = max(5, int(os.environ.get("REPIXEL_QUEUE_WAIT_SEC", "90")))
SUPPORTED_OUTPUT_FORMATS = {"PNG", "JPEG", "JPG", "WEBP"}

_upscale_admission_sem = threading.BoundedSemaphore(MAX_CONCURRENT_UPSCALE_WAITERS)
_upscale_state_lock = threading.Lock()
_active_upscale_requests = 0

app = Flask(__name__)

# Single process-wide Real-ESRGAN manager (weights loaded once & reused across requests)
upscaler_manager = RealESRGANManager()
color_enhancer = ColorEnhancer()
if os.environ.get("REPIXEL_PRELOAD_MODELS", "false").lower() == "true":
    for _scale in (2, 4):
        try:
            upscaler_manager.get_model(_scale)
        except UpscalerError as _exc:
            logger.warning("Preload skipped for %sx model: %s", _scale, _exc.message)


def log_structured(level: int, event: str, **fields) -> None:
    payload = {"event": event, **fields}
    logger.log(level, json.dumps(payload, default=str))


def sanitize_error_message(message: str) -> str:
    """Strip local filesystem paths so internals never leak to callers."""
    cleaned = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", str(message or ""))
    cleaned = re.sub(r"/(?:home|usr|var|tmp|opt|root|Users)/[^\s'\"]+", "[path]", cleaned)
    return cleaned.strip() or "Internal AI processing error"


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


def fetch_input_image(image_url: str) -> tuple[Image.Image, str]:
    img, source_fmt, _ = fetch_input_image_with_timings(image_url)
    return img, source_fmt


def fetch_input_image_with_timings(image_url: str) -> tuple[Image.Image, str, dict[str, float]]:
    parsed = urllib.parse.urlparse(str(image_url))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UpscalerError(
            "INVALID_INPUT_URL",
            "inputImageUrl must be a valid HTTP or HTTPS URL.",
            status_code=400,
        )

    t_dl = time.perf_counter()
    req = urllib.request.Request(
        image_url,
        headers={"User-Agent": "RePixel-AI-Service/2.2"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    download_ms = round((time.perf_counter() - t_dl) * 1000, 1)

    if len(data) > MAX_DOWNLOAD_BYTES:
        raise UpscalerError(
            "INPUT_FILE_TOO_LARGE",
            "Input image exceeds maximum allowed file size.",
            status_code=400,
        )
    if not data:
        raise UpscalerError("EMPTY_IMAGE", "Input image file is empty.", status_code=400)

    t_dec = time.perf_counter()
    img = Image.open(io.BytesIO(data))
    img.load()
    decode_ms = round((time.perf_counter() - t_dec) * 1000, 1)

    source_format = (img.format or "PNG").upper()
    if source_format == "JPG":
        source_format = "JPEG"
    return img, source_format, {"downloadMs": download_ms, "decodeMs": decode_ms}


def pil_to_cv2_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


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
        if img.mode != "RGB" and img.mode != "L":
            img = img.convert("RGB")
        # 4:4:4 chroma subsampling prevents color bleeding along fine text & sharp edges
        save_kwargs = {"quality": 95, "subsampling": 0}
    elif fmt == "WEBP":
        if img.mode in ("RGBA", "LA"):
            save_kwargs = {"lossless": True, "quality": 95, "method": 3}
        else:
            save_kwargs = {"quality": 95, "method": 3}
    else:
        # Avoid slow PIL optimize=True brute-force zlib sweep on large upscaled PNGs
        save_kwargs = {"compress_level": 3}

    if icc_profile and fmt in ("PNG", "JPEG", "WEBP"):
        save_kwargs["icc_profile"] = icc_profile

    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)

    # Guard against cloud storage free-tier 10MB limit for very large opaque PNGs/JPEGs
    raw_bytes = buf.getvalue()
    if len(raw_bytes) > 8.5 * 1024 * 1024 and fmt == "JPEG":
        fallback_buf = io.BytesIO()
        jpg_kwargs: dict = {"quality": 92, "optimize": True}
        if icc_profile:
            jpg_kwargs["icc_profile"] = icc_profile
        img.save(fallback_buf, format="JPEG", **jpg_kwargs)
        raw_bytes = fallback_buf.getvalue()
    elif len(raw_bytes) > 9 * 1024 * 1024 and fmt == "PNG" and img.mode not in ("RGBA", "LA", "PA"):
        fmt = "JPEG"
        fallback_buf = io.BytesIO()
        jpg_img = img if img.mode in ("RGB", "L") else img.convert("RGB")
        jpg_kwargs = {"quality": 95, "subsampling": 0}
        if icc_profile:
            jpg_kwargs["icc_profile"] = icc_profile
        jpg_img.save(fallback_buf, format="JPEG", **jpg_kwargs)
        raw_bytes = fallback_buf.getvalue()

    return base64.b64encode(raw_bytes).decode("ascii"), fmt.lower()


def suppress_compression_artifacts(bgr: np.ndarray, denoise_strength: float) -> np.ndarray:
    if denoise_strength <= 0.02:
        return bgr

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    chroma_d = 5 if denoise_strength < 0.5 else 7
    chroma_sigma = 12 + denoise_strength * 28
    cr_ch = cv2.bilateralFilter(cr_ch, chroma_d, chroma_sigma, chroma_sigma)
    cb_ch = cv2.bilateralFilter(cb_ch, chroma_d, chroma_sigma, chroma_sigma)
    cleaned = cv2.cvtColor(cv2.merge((y_ch, cr_ch, cb_ch)), cv2.COLOR_YCrCb2BGR)

    h_luma = 1.5 + denoise_strength * 5.5
    h_color = 2.0 + denoise_strength * 6.0
    if max(bgr.shape[:2]) <= 1800:
        denoised = cv2.fastNlMeansDenoisingColored(cleaned, None, h_luma, h_color, 7, 17)
        blend = min(0.85, 0.35 + denoise_strength * 0.55)
        return cv2.addWeighted(denoised, blend, cleaned, 1.0 - blend, 0)

    sigma_s = 12 + denoise_strength * 22
    sigma_r = 0.08 + denoise_strength * 0.14
    epf = cv2.edgePreservingFilter(cleaned, flags=1, sigma_s=sigma_s, sigma_r=sigma_r)
    blend = min(0.8, 0.3 + denoise_strength * 0.5)
    return cv2.addWeighted(epf, blend, cleaned, 1.0 - blend, 0)


def super_resolve_ibp(
    bgr: np.ndarray,
    target_w: int,
    target_h: int,
    iterations: int = 4,
    gain: float = 0.45,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    if target_w <= w and target_h <= h:
        return bgr

    lr = bgr.astype(np.float32)
    hr = cv2.resize(lr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    for _ in range(iterations):
        simulated_lr = cv2.resize(hr, (w, h), interpolation=cv2.INTER_AREA)
        residual_lr = lr - simulated_lr
        residual_hr = cv2.resize(residual_lr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        hr = np.clip(hr + gain * residual_hr, 0.0, 255.0)

    hr_u8 = hr.astype(np.uint8)
    edge_smooth = cv2.bilateralFilter(hr_u8, d=5, sigmaColor=14, sigmaSpace=14)
    return cv2.addWeighted(hr_u8, 0.72, edge_smooth, 0.28, 0)


def anti_ringing_sharpen(
    bgr: np.ndarray,
    amount: float = 0.55,
    radius: float = 1.2,
    edge_threshold: float = 4.0,
) -> np.ndarray:
    if amount <= 0.01:
        return bgr

    img_f = bgr.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=radius, sigmaY=radius)
    detail = img_f - blurred

    magnitude = np.abs(detail)
    mask = np.clip((magnitude - edge_threshold) / max(1.0, edge_threshold * 2.0), 0.0, 1.0)
    sharpened = img_f + detail * (amount * mask)

    kernel = np.ones((3, 3), np.uint8)
    local_min = cv2.erode(bgr, kernel).astype(np.float32) - 4.0
    local_max = cv2.dilate(bgr, kernel).astype(np.float32) + 4.0
    clamped = np.clip(sharpened, np.maximum(0.0, local_min), np.minimum(255.0, local_max))
    return clamped.astype(np.uint8)


def apply_hdr_color_balance(bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
    img_f = bgr.astype(np.float32)

    means = np.mean(img_f, axis=(0, 1))
    gray_mean = float(np.mean(means))
    gains = np.clip(gray_mean / np.maximum(means, 1.0), 0.88, 1.12)
    wb = np.clip(img_f * gains, 0.0, 255.0)
    balanced = cv2.addWeighted(wb.astype(np.uint8), 0.4 * strength, bgr, 1.0 - 0.4 * strength, 0)

    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_f = l_ch.astype(np.float32) / 255.0

    shadow_lift = l_f + (0.10 * strength) * ((1.0 - l_f) ** 2.2) * l_f * 3.0
    l_lifted = np.clip(shadow_lift * 255.0, 0.0, 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.2 + 0.35 * strength, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_lifted)
    l_final = cv2.addWeighted(l_clahe, 0.28 * strength, l_lifted, 1.0 - 0.28 * strength, 0)

    merged = cv2.cvtColor(cv2.merge((l_final, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(merged, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    vibrance_gain = 1.0 + (0.16 * strength) * (1.0 - sat)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance_gain, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def process_restore_photo(img: Image.Image, settings: dict) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]

    if settings.get("scratchRemoval", True):
        median = cv2.medianBlur(bgr, 3)
        diff = np.max(np.abs(bgr.astype(np.int16) - median.astype(np.int16)), axis=2)
        scratch_mask = (diff > 26).astype(np.uint8)
        scratch_mask = cv2.dilate(scratch_mask, np.ones((2, 2), np.uint8))
        repaired = bgr.copy()
        repaired[scratch_mask > 0] = median[scratch_mask > 0]
        bgr = suppress_compression_artifacts(repaired, denoise_strength=0.45)
    else:
        bgr = suppress_compression_artifacts(bgr, denoise_strength=0.25)

    if max(w, h) < 1600:
        bgr = super_resolve_ibp(
            bgr,
            min(3200, int(w * 2)),
            min(3200, int(h * 2)),
            iterations=4,
            gain=0.4,
        )

    restored = apply_hdr_color_balance(bgr, strength=0.6)
    final_bgr = anti_ringing_sharpen(restored, amount=0.5, radius=1.2, edge_threshold=4.0)
    return cv2_bgr_to_pil(final_bgr)


LEGACY_TOOL_HANDLERS = {
    "restore-photo": (process_restore_photo, "PNG"),
}

ACTIVE_TOOL_ENDPOINTS = ("upscale", "color-enhance", "restore-photo")


def parse_upscale_factor(settings: dict) -> int:
    raw = settings.get("scale", settings.get("upscaleFactor", 2))
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise UpscalerError("INVALID_UPSCALE_FACTOR", "Upscale factor must be 2 or 4.", status_code=400)
    if val not in (2, 4):
        raise UpscalerError("INVALID_UPSCALE_FACTOR", "Upscale factor must be 2 or 4.", status_code=400)
    return val


@app.get("/health")
def health():
    cleanup_stale_temp_files(
        upscaler_manager.config.temp_dir,
        upscaler_manager.config.temp_max_age_sec,
    )
    upscaler_health = upscaler_manager.health_status()
    with _upscale_state_lock:
        active_reqs = _active_upscale_requests
    return jsonify(
        {
            "status": "ok" if upscaler_health.get("ready", True) else "degraded",
            "service": "repixel-ai-service",
            "version": "2.2.0",
            "secretConfigured": bool(AI_SERVICE_SECRET),
            "tools": list(ACTIVE_TOOL_ENDPOINTS),
            "endpoints": [f"/api/ai/{key}" for key in ACTIVE_TOOL_ENDPOINTS],
            "supportsDynamicEndpoints": False,
            "upscaler": upscaler_health,
            "concurrency": {
                "activeUpscaleRequests": active_reqs,
                "maxWaitingRequests": MAX_CONCURRENT_UPSCALE_WAITERS,
                "queueWaitSec": UPSCALE_QUEUE_WAIT_SEC,
            },
            "colorEnhancer": color_enhancer.health_status(),
        }
    )


@app.post("/api/ai/color-enhance")
def handle_color_enhance():
    raw_body = request.get_data()
    timestamp = request.headers.get("X-AI-Timestamp", "")
    signature = request.headers.get("X-AI-Signature", "")

    valid, reason = verify_hmac_signature(raw_body, timestamp, signature)
    if not valid:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), 401

    payload = request.get_json(silent=True) or {}
    job_id = payload.get("jobId")
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    settings = payload.get("settings") or {}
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

        input_img, source_fmt = fetch_input_image(input_url)
        result = color_enhancer.enhance_image(input_img, mode=mode, strength=strength)
        out_img = result["image"]

        desired_fmt = req_format or (source_fmt if source_fmt in ("PNG", "JPEG", "WEBP") else "PNG")
        if result["hasAlpha"] and desired_fmt == "JPEG":
            desired_fmt = "PNG"

        output_b64, final_fmt = encode_pil_to_base64(
            out_img,
            desired_fmt,
            icc_profile=result.get("iccProfile"),
        )

        log_structured(
            logging.INFO,
            "color_enhance_completed",
            jobId=job_id,
            mode=mode,
            inputSize=result["originalDimensions"],
            outputSize=result["enhancedDimensions"],
            format=final_fmt,
            hasAlpha=result["hasAlpha"],
            isGrayscale=result["isGrayscale"],
            isWellBalanced=result["analysis"]["isWellBalanced"],
            correctionApplied=result["analysis"]["correctionApplied"],
            durationMs=result["processingDurationMs"],
        )

        return jsonify(
            {
                "jobId": job_id,
                "toolName": payload.get("toolName") or "color_enhancement",
                "modelId": payload.get("modelId") or "repixel-color-enhance-v1",
                "enhancementMode": mode,
                "format": final_fmt,
                "hasAlpha": result["hasAlpha"],
                "isGrayscale": result["isGrayscale"],
                "originalDimensions": result["originalDimensions"],
                "enhancedDimensions": result["enhancedDimensions"],
                "width": result["enhancedDimensions"]["width"],
                "height": result["enhancedDimensions"]["height"],
                "analysis": result["analysis"],
                "processingDurationMs": result["processingDurationMs"],
                "outputBase64": output_b64,
            }
        )
    except (ColorEnhanceError, UpscalerError) as exc:
        log_structured(
            logging.WARNING,
            "color_enhance_rejected_or_failed",
            jobId=job_id,
            code=exc.code,
            statusCode=exc.status_code,
            retryable=exc.retryable,
            message=exc.message,
        )
        return (
            jsonify(
                {
                    "code": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                }
            ),
            exc.status_code,
        )
    except Exception as exc:
        safe_msg = sanitize_error_message(str(exc))
        log_structured(
            logging.ERROR,
            "color_enhance_unexpected_error",
            jobId=job_id,
            errorType=type(exc).__name__,
            message=safe_msg,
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


@app.post("/api/ai/upscale")
def handle_upscale():
    raw_body = request.get_data()
    timestamp = request.headers.get("X-AI-Timestamp", "")
    signature = request.headers.get("X-AI-Signature", "")

    valid, reason = verify_hmac_signature(raw_body, timestamp, signature)
    if not valid:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), 401

    payload = request.get_json(silent=True) or {}
    job_id = payload.get("jobId")
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    global _active_upscale_requests
    settings = payload.get("settings") or {}
    acquired = False
    t_req_start = time.perf_counter()
    try:
        scale = parse_upscale_factor(settings)
        req_format = str(settings.get("outputFormat", "")).upper().strip()
        if req_format and req_format not in SUPPORTED_OUTPUT_FORMATS:
            raise UpscalerError(
                "UNSUPPORTED_OUTPUT_FORMAT",
                "outputFormat must be PNG, JPEG, or WebP.",
                status_code=400,
            )

        acquired = _upscale_admission_sem.acquire(timeout=UPSCALE_QUEUE_WAIT_SEC)
        if not acquired:
            raise UpscalerError(
                "AI_WORKER_BUSY",
                "The upscaling worker is currently busy processing other images. Please retry shortly.",
                status_code=503,
                retryable=True,
            )
        with _upscale_state_lock:
            _active_upscale_requests += 1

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
        encode_ms = round((time.perf_counter() - t_enc) * 1000, 1)
        total_ms = round((time.perf_counter() - t_req_start) * 1000, 1)

        timings = {
            **io_timings,
            **(result.get("timings") or {}),
            "encodeMs": encode_ms,
            "totalMs": total_ms,
        }

        log_structured(
            logging.INFO,
            "upscale_completed",
            jobId=job_id,
            scale=scale,
            model=result["modelName"],
            device=result["device"],
            half=result["half"],
            tileSize=result["tileSize"],
            tileCount=result.get("tileCount"),
            deblockApplied=result.get("deblockApplied", False),
            inputSize=result["originalDimensions"],
            outputSize=result["enhancedDimensions"],
            format=final_fmt,
            hasAlpha=result["hasAlpha"],
            isGrayscale=result["isGrayscale"],
            timings=timings,
            resources=result.get("resources"),
        )

        return jsonify(
            {
                "jobId": job_id,
                "toolName": payload.get("toolName") or "image_upscaling",
                "modelId": payload.get("modelId") or f"repixel-upscale-{scale}x",
                "modelName": result["modelName"],
                "upscaleFactor": scale,
                "device": result["device"],
                "tileSize": result["tileSize"],
                "tileCount": result.get("tileCount"),
                "deblockApplied": result.get("deblockApplied", False),
                "format": final_fmt,
                "originalDimensions": result["originalDimensions"],
                "enhancedDimensions": result["enhancedDimensions"],
                "width": result["enhancedDimensions"]["width"],
                "height": result["enhancedDimensions"]["height"],
                "processingDurationMs": total_ms,
                "timings": timings,
                "analysis": result.get("analysis"),
                "resources": result.get("resources"),
                "outputBase64": output_b64,
            }
        )
    except UpscalerError as exc:
        log_structured(
            logging.WARNING,
            "upscale_rejected_or_failed",
            jobId=job_id,
            code=exc.code,
            statusCode=exc.status_code,
            retryable=exc.retryable,
            message=exc.message,
        )
        return (
            jsonify(
                {
                    "code": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                }
            ),
            exc.status_code,
        )
    except Exception as exc:
        safe_msg = sanitize_error_message(str(exc))
        log_structured(
            logging.ERROR,
            "upscale_unexpected_error",
            jobId=job_id,
            errorType=type(exc).__name__,
            message=safe_msg,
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
            with _upscale_state_lock:
                _active_upscale_requests = max(0, _active_upscale_requests - 1)
            _upscale_admission_sem.release()


@app.post("/api/ai/<tool_endpoint>")
def handle_ai_tool(tool_endpoint: str):
    if not re.fullmatch(r"[a-z0-9-]+", tool_endpoint) or tool_endpoint not in LEGACY_TOOL_HANDLERS:
        return (
            jsonify(
                {
                    "code": "UNSUPPORTED_TOOL",
                    "message": f"Unsupported or removed AI endpoint: {tool_endpoint}",
                }
            ),
            404,
        )

    raw_body = request.get_data()
    timestamp = request.headers.get("X-AI-Timestamp", "")
    signature = request.headers.get("X-AI-Signature", "")

    valid, reason = verify_hmac_signature(raw_body, timestamp, signature)
    if not valid:
        return jsonify({"code": "UNAUTHORIZED_AI_REQUEST", "message": reason}), 401

    payload = request.get_json(silent=True) or {}
    input_url = payload.get("inputImageUrl")
    if not input_url:
        return jsonify({"code": "MISSING_INPUT_URL", "message": "inputImageUrl is required"}), 400

    settings = payload.get("settings") or {}
    handler, default_fmt = LEGACY_TOOL_HANDLERS[tool_endpoint]
    output_format = str(settings.get("outputFormat", default_fmt)).upper()

    t0 = time.perf_counter()
    try:
        input_img, _ = fetch_input_image(input_url)
        orig_w, orig_h = ImageOps.exif_transpose(input_img).size
        processed_img = handler(input_img, settings)
        output_b64, final_fmt = encode_pil_to_base64(processed_img, output_format)
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    except UpscalerError as exc:
        return jsonify({"code": exc.code, "message": exc.message, "retryable": exc.retryable}), exc.status_code
    except Exception as exc:
        safe_msg = sanitize_error_message(str(exc))
        log_structured(logging.ERROR, "tool_processing_failed", tool=tool_endpoint, message=safe_msg)
        return (
            jsonify(
                {
                    "code": "AI_PROCESSING_FAILED",
                    "message": "AI processing failed due to an internal error.",
                    "retryable": False,
                }
            ),
            500,
        )

    return jsonify(
        {
            "jobId": payload.get("jobId"),
            "toolName": payload.get("toolName"),
            "modelId": payload.get("modelId"),
            "format": final_fmt,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": processed_img.width, "height": processed_img.height},
            "width": processed_img.width,
            "height": processed_img.height,
            "processingDurationMs": duration_ms,
            "outputBase64": output_b64,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, threaded=True)
