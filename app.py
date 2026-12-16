import base64
import hashlib
import hmac
import io
import os
import re
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parent
load_env_file(BASE_DIR / ".env")
load_env_file(BASE_DIR.parent / "repixel-server" / ".env")

AI_SERVICE_SECRET = os.environ.get("AI_SERVICE_SECRET", "").strip()
PORT = int(os.environ.get("AI_SERVICE_PORT", "8000"))
MAX_TIMESTAMP_SKEW_SECONDS = 300

app = Flask(__name__)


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


def fetch_input_image(image_url: str) -> Image.Image:
    req = urllib.request.Request(
        image_url,
        headers={"User-Agent": "RePixel-AI-Service/2.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    return Image.open(io.BytesIO(data))


def pil_to_cv2_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def encode_pil_to_base64(img: Image.Image, output_format: str = "PNG") -> str:
    fmt = output_format.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt == "JPEG" and img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    save_kwargs = {"quality": 96} if fmt in ("JPEG", "WEBP") else {"optimize": True}
    img.save(buf, format=fmt, **save_kwargs)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def suppress_compression_artifacts(bgr: np.ndarray, denoise_strength: float) -> np.ndarray:
    """
    Removes JPEG blocking and chroma noise without smearing high-frequency facial/fabric textures.
    denoise_strength is normalized in [0.0, 1.0].
    """
    if denoise_strength <= 0.02:
        return bgr

    # Chroma denoising in YCrCb removes color blotches cleanly while keeping luma crisp
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    chroma_d = 5 if denoise_strength < 0.5 else 7
    chroma_sigma = 12 + denoise_strength * 28
    cr_ch = cv2.bilateralFilter(cr_ch, chroma_d, chroma_sigma, chroma_sigma)
    cb_ch = cv2.bilateralFilter(cb_ch, chroma_d, chroma_sigma, chroma_sigma)
    cleaned = cv2.cvtColor(cv2.merge((y_ch, cr_ch, cb_ch)), cv2.COLOR_YCrCb2BGR)

    # Edge-preserving luma smoothing scaled carefully by user slider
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
    """
    Edge-preserving Iterative Back-Projection (IBP) super-resolution.
    Synthesizes higher pixel density while minimizing Lanczos blur and preventing ringing.
    """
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

    # Smooth staircase aliasing along diagonal edges without losing crispness
    hr_u8 = hr.astype(np.uint8)
    edge_smooth = cv2.bilateralFilter(hr_u8, d=5, sigmaColor=14, sigmaSpace=14)
    return cv2.addWeighted(hr_u8, 0.72, edge_smooth, 0.28, 0)


def anti_ringing_sharpen(
    bgr: np.ndarray,
    amount: float = 0.55,
    radius: float = 1.2,
    edge_threshold: float = 4.0,
) -> np.ndarray:
    """
    Multi-scale unsharp mask with local neighborhood overshoot clamping so edges become
    crisp without producing white/black halos or broken pixelated outlines.
    """
    if amount <= 0.01:
        return bgr

    img_f = bgr.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=radius, sigmaY=radius)
    detail = img_f - blurred

    # Suppress sharpening on flat noise regions
    magnitude = np.abs(detail)
    mask = np.clip((magnitude - edge_threshold) / max(1.0, edge_threshold * 2.0), 0.0, 1.0)
    sharpened = img_f + detail * (amount * mask)

    # Clamp overshoot within local 3x3 bounds (prevents pixel breaking & edge halos)
    kernel = np.ones((3, 3), np.uint8)
    local_min = cv2.erode(bgr, kernel).astype(np.float32) - 4.0
    local_max = cv2.dilate(bgr, kernel).astype(np.float32) + 4.0
    clamped = np.clip(sharpened, np.maximum(0.0, local_min), np.minimum(255.0, local_max))
    return clamped.astype(np.uint8)


def apply_hdr_color_balance(bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """
    Natural HDR tone & white-balance enhancement:
    - Percentile-clipped gray-world white balance
    - Soft shadow recovery & highlight protection (no crushed blacks or blown faces)
    - Subtle blended CLAHE + skin-safe vibrance
    """
    img_f = bgr.astype(np.float32)

    # 1. Gentle white-balance centering
    means = np.mean(img_f, axis=(0, 1))
    gray_mean = float(np.mean(means))
    gains = np.clip(gray_mean / np.maximum(means, 1.0), 0.88, 1.12)
    wb = np.clip(img_f * gains, 0.0, 255.0)
    balanced = cv2.addWeighted(wb.astype(np.uint8), 0.4 * strength, bgr, 1.0 - 0.4 * strength, 0)

    # 2. Gentle shadow lift + micro-CLAHE on luminance only
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_f = l_ch.astype(np.float32) / 255.0

    # Soft shadow recovery curve that leaves midtones/highlights natural
    shadow_lift = l_f + (0.10 * strength) * ((1.0 - l_f) ** 2.2) * l_f * 3.0
    l_lifted = np.clip(shadow_lift * 255.0, 0.0, 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.2 + 0.35 * strength, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_lifted)
    l_final = cv2.addWeighted(l_clahe, 0.28 * strength, l_lifted, 1.0 - 0.28 * strength, 0)

    merged = cv2.cvtColor(cv2.merge((l_final, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 3. Selective vibrance boost (protects already-saturated skin tones)
    hsv = cv2.cvtColor(merged, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    vibrance_gain = 1.0 + (0.16 * strength) * (1.0 - sat)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance_gain, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def process_enhance(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]

    denoise_raw = settings.get("denoiseLevel", settings.get("noiseReduction"))
    if denoise_raw is not None:
        denoise_strength = max(0.0, min(1.0, float(denoise_raw) / 100.0))
    else:
        denoise_strength = max(0.0, min(1.0, float(settings.get("denoiseStrength", 0.35))))

    quality_mode = str(settings.get("quality", settings.get("mode", "high"))).lower()
    if quality_mode not in ("balanced", "high", "ultra"):
        quality_mode = "high"

    # Stage 1: Clean compression artifacts & chroma noise before adding pixels
    cleaned = suppress_compression_artifacts(bgr, denoise_strength)

    # Stage 2: Super-resolution pixel synthesis so low/medium-res photos gain real resolution
    max_dim = max(w, h)
    if quality_mode == "ultra":
        scale = 2.0 if max_dim >= 900 else 2.5
        ibp_iters = 5
        sharpen_amt = 0.65
    elif quality_mode == "high":
        scale = 2.0 if max_dim <= 2048 else 1.5
        ibp_iters = 4
        sharpen_amt = 0.52
    else:  # balanced
        scale = 1.5 if max_dim < 1600 else 1.0
        ibp_iters = 3
        sharpen_amt = 0.38

    target_w = min(4096, max(w, int(round(w * scale))))
    target_h = min(4096, max(h, int(round(h * scale))))
    upscaled = super_resolve_ibp(cleaned, target_w, target_h, iterations=ibp_iters, gain=0.45)

    # Stage 3: HDR Color Enhancement (only applied meaningfully when enabled)
    color_boost = bool(
        settings.get("colorBoost")
        or settings.get("hdrColorEnhancement")
        or settings.get("colorCorrection")
    )
    if color_boost:
        toned = apply_hdr_color_balance(
            upscaled,
            strength=0.75 if quality_mode == "ultra" else 0.55,
        )
    else:
        toned = apply_hdr_color_balance(upscaled, strength=0.18)

    # Stage 4: Anti-ringing edge-clamped micro-sharpening
    user_sharpen = settings.get("sharpen")
    if user_sharpen is not None:
        sharpen_amt = max(0.15, min(0.85, float(user_sharpen)))

    final_bgr = anti_ringing_sharpen(toned, amount=sharpen_amt, radius=1.15, edge_threshold=3.5)
    return cv2_bgr_to_pil(final_bgr)


def process_upscale(img: Image.Image, settings: dict) -> Image.Image:
    scale = 4 if int(settings.get("scale", settings.get("upscaleFactor", 2))) == 4 else 2
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]

    # Clean source compression noise before magnifying 2x/4x
    cleaned = suppress_compression_artifacts(bgr, denoise_strength=0.28)

    max_dim = 6000
    # Progressive 2x stages avoid Lanczos ringing and keep curves silky smooth
    step1_w = min(max_dim, w * 2)
    step1_h = min(max_dim, h * 2)
    stage1 = super_resolve_ibp(cleaned, step1_w, step1_h, iterations=4, gain=0.45)
    stage1 = anti_ringing_sharpen(stage1, amount=0.35, radius=1.0, edge_threshold=3.5)

    if scale == 4:
        final_w = min(max_dim, w * 4)
        final_h = min(max_dim, h * 4)
        stage2 = super_resolve_ibp(stage1, final_w, final_h, iterations=3, gain=0.38)
        final_bgr = anti_ringing_sharpen(stage2, amount=0.42, radius=1.1, edge_threshold=3.5)
    else:
        final_bgr = anti_ringing_sharpen(stage1, amount=0.45, radius=1.1, edge_threshold=3.5)

    if settings.get("faceEnhance"):
        final_bgr = apply_frequency_separated_portrait(final_bgr, fidelity=0.72)

    return cv2_bgr_to_pil(final_bgr)


def process_restore_photo(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]

    if settings.get("scratchRemoval", True):
        # Targeted outlier dust/scratch repair: only replace pixels that differ strongly from median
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


def apply_frequency_separated_portrait(bgr: np.ndarray, fidelity: float = 0.7) -> np.ndarray:
    """
    Frequency separation: smooths skin blemishes in the low-frequency layer while
    preserving and subtly crispening natural high-frequency hair/eye/lash textures.
    """
    fidelity = max(0.3, min(0.95, float(fidelity)))
    low_freq = cv2.bilateralFilter(bgr, d=9, sigmaColor=36, sigmaSpace=36)
    high_freq = bgr.astype(np.float32) - cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), 2.0)

    detail_gain = 0.85 + fidelity * 0.45
    recombined = np.clip(low_freq.astype(np.float32) + high_freq * detail_gain, 0.0, 255.0).astype(
        np.uint8
    )
    return cv2.addWeighted(recombined, fidelity, bgr, 1.0 - fidelity, 0)


def process_restore_face(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]
    fidelity = max(0.3, min(0.95, float(settings.get("fidelityWeight", 0.7))))

    cleaned = suppress_compression_artifacts(bgr, denoise_strength=0.3)

    if settings.get("upscaleBackground", True) and max(w, h) < 1600:
        cleaned = super_resolve_ibp(
            cleaned,
            min(3200, w * 2),
            min(3200, h * 2),
            iterations=4,
            gain=0.45,
        )

    portrait = apply_frequency_separated_portrait(cleaned, fidelity=fidelity)
    toned = apply_hdr_color_balance(portrait, strength=0.35)
    final_bgr = anti_ringing_sharpen(toned, amount=0.45, radius=1.1, edge_threshold=3.5)
    return cv2_bgr_to_pil(final_bgr)


def process_remove_background(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]

    scale = min(1.0, 640.0 / max(h, w))
    small_w = max(32, int(w * scale))
    small_h = max(32, int(h * scale))
    small_bgr = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    mask = np.zeros((small_h, small_w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    margin_x = max(2, int(small_w * 0.05))
    margin_y = max(2, int(small_h * 0.05))
    rect = (margin_x, margin_y, small_w - 2 * margin_x, small_h - 2 * margin_y)

    cv2.grabCut(small_bgr, mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")

    # Remove tiny disconnected noise islands and fill internal holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    alpha = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    if settings.get("alphaMatting", True):
        # Edge-aware bilateral smoothing preserves sharp hair/collar silhouettes without blocky fringes
        alpha = cv2.bilateralFilter(alpha, d=7, sigmaColor=40, sigmaSpace=7)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack((rgb, alpha))
    return Image.fromarray(rgba, mode="RGBA")


def process_denoise(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    strength = float(settings.get("denoiseStrength", 0.6))
    strength = max(0.1, min(1.0, strength))
    h_luma = 3.0 + strength * 7.0
    h_chroma = 4.0 + strength * 8.0
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=h_luma, hColor=h_chroma, templateWindowSize=7, searchWindowSize=21
    )
    final_bgr = anti_ringing_sharpen(denoised, amount=0.2, radius=1.0, edge_threshold=4.0)
    return cv2_bgr_to_pil(final_bgr)


def process_sharpen(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    amount = max(0.2, min(1.5, float(settings.get("sharpen", 0.85))))
    radius = max(0.6, min(2.5, float(settings.get("radius", 1.1))))
    cleaned = suppress_compression_artifacts(bgr, denoise_strength=0.15)
    sharpened = anti_ringing_sharpen(cleaned, amount=amount, radius=radius, edge_threshold=3.0)
    return cv2_bgr_to_pil(sharpened)


def process_hdr(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    strength = max(0.2, min(1.0, float(settings.get("hdrStrength", 0.75))))
    toned = apply_hdr_color_balance(bgr, strength=strength)
    final_bgr = anti_ringing_sharpen(toned, amount=0.45, radius=1.1, edge_threshold=3.5)
    return cv2_bgr_to_pil(final_bgr)


def process_colorize(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    cleaned = suppress_compression_artifacts(bgr, denoise_strength=0.35)
    warm_strength = max(0.2, min(1.0, float(settings.get("warmth", 0.55))))
    hsv = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.35 * warm_strength) + 12.0 * warm_strength, 0, 255)
    vibrant = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    b, g, r = cv2.split(vibrant.astype(np.float32))
    r = np.clip(r * (1.0 + 0.06 * warm_strength), 0, 255)
    b = np.clip(b * (1.0 - 0.04 * warm_strength), 0, 255)
    warm = cv2.merge([b, g, r]).astype(np.uint8)
    toned = apply_hdr_color_balance(warm, strength=0.4)
    return cv2_bgr_to_pil(toned)


def process_blur_background(img: Image.Image, settings: dict) -> Image.Image:
    bgr = pil_to_cv2_bgr(img)
    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small_w = max(32, int(w * scale))
    small_h = max(32, int(h * scale))
    small_bgr = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    mask = np.zeros((small_h, small_w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    margin_x = max(2, int(small_w * 0.06))
    margin_y = max(2, int(small_h * 0.06))
    rect = (margin_x, margin_y, small_w - 2 * margin_x, small_h - 2 * margin_y)

    cv2.grabCut(small_bgr, mask, rect, bg_model, fg_model, 4, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    alpha = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (15, 15), 0).astype(np.float32) / 255.0
    alpha_3 = np.dstack([alpha, alpha, alpha])

    blur_radius = max(9, int(settings.get("blurStrength", 25)) | 1)
    blurred_bg = cv2.GaussianBlur(bgr, (blur_radius, blur_radius), 0)
    composite = np.clip(bgr.astype(np.float32) * alpha_3 + blurred_bg.astype(np.float32) * (1.0 - alpha_3), 0, 255).astype(np.uint8)
    return cv2_bgr_to_pil(composite)


TOOL_HANDLERS = {
    "enhance": (process_enhance, "PNG"),
    "upscale": (process_upscale, "PNG"),
    "restore-photo": (process_restore_photo, "PNG"),
    "restore-face": (process_restore_face, "PNG"),
    "remove-background": (process_remove_background, "PNG"),
    "denoise": (process_denoise, "PNG"),
    "sharpen": (process_sharpen, "PNG"),
    "hdr": (process_hdr, "PNG"),
    "colorize": (process_colorize, "PNG"),
    "blur-background": (process_blur_background, "PNG"),
}


def resolve_dynamic_tool_handler(tool_endpoint: str, tool_name: str = ""):
    if tool_endpoint in TOOL_HANDLERS:
        return TOOL_HANDLERS[tool_endpoint]

    hint = f"{tool_endpoint} {tool_name}".lower()
    if any(k in hint for k in ("upscal", "4x", "2x", "super", "resolu", "zoom", "enlarg")):
        return (process_upscale, "PNG")
    if any(k in hint for k in ("blur", "bokeh", "depth", "dof")):
        return (process_blur_background, "PNG")
    if any(k in hint for k in ("remove", "bg", "background", "cutout", "transparent", "eraser", "isolat")):
        return (process_remove_background, "PNG")
    if any(k in hint for k in ("face", "portrait", "skin", "selfie", "beauty", "retouch")):
        return (process_restore_face, "PNG")
    if any(k in hint for k in ("restor", "old", "scratch", "repair", "damage", "vintage")):
        return (process_restore_photo, "PNG")
    if any(k in hint for k in ("color", "warm", "film", "tint", "sepia")):
        return (process_colorize, "PNG")
    if any(k in hint for k in ("denois", "noise", "grain", "clean", "smooth")):
        return (process_denoise, "PNG")
    if any(k in hint for k in ("sharp", "crisp", "detail", "clarity", "focus")):
        return (process_sharpen, "PNG")
    if any(k in hint for k in ("hdr", "contrast", "light", "bright", "glow", "exposure", "vibran")):
        return (process_hdr, "PNG")
    return (process_enhance, "PNG")


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "repixel-ai-service",
            "version": "2.0.0",
            "secretConfigured": bool(AI_SERVICE_SECRET),
            "tools": list(TOOL_HANDLERS.keys()),
            "endpoints": [f"/api/ai/{key}" for key in TOOL_HANDLERS.keys()],
            "supportsDynamicEndpoints": True,
        }
    )


@app.post("/api/ai/<tool_endpoint>")
def handle_ai_tool(tool_endpoint: str):
    if not re.fullmatch(r"[a-z0-9-]+", tool_endpoint):
        return jsonify({"code": "UNSUPPORTED_TOOL", "message": f"Invalid AI endpoint: {tool_endpoint}"}), 404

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
    handler, default_fmt = resolve_dynamic_tool_handler(tool_endpoint, str(payload.get("toolName") or ""))
    output_format = str(settings.get("outputFormat", default_fmt)).upper()

    try:
        input_img = fetch_input_image(input_url)
        processed_img = handler(input_img, settings)
        output_b64 = encode_pil_to_base64(processed_img, output_format)
    except Exception as exc:
        return jsonify({"code": "AI_PROCESSING_FAILED", "message": str(exc)}), 500

    return jsonify(
        {
            "jobId": payload.get("jobId"),
            "toolName": payload.get("toolName"),
            "modelId": payload.get("modelId"),
            "format": output_format.lower(),
            "width": processed_img.width,
            "height": processed_img.height,
            "outputBase64": output_b64,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, threaded=True)
