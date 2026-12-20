"""
Lightweight CPU-only Old Photo Restoration engine for RePixel (512 MB RAM profile).

Uses OpenCV headless, NumPy, and Pillow ONLY — zero PyTorch, TensorFlow, CUDA,
GFPGAN, LaMa, or external neural weights.

Capabilities:
  - Minor scratches, dust specks, spots & thin crease cleanup via conservative
    morphological top-hat / black-hat detection (on a memory-safe working proxy
    for large images) + OpenCV TELEA inpainting, capped at <=2.5% image area so
    faces, hair, and fine textures are never destroyed.
  - Fading recovery (adaptive LAB percentile stretch on <=512 px proxy).
  - Gentle brightness & local contrast recovery (shadow lift + subtle CLAHE).
  - Gentle color-cast neutralization (yellowed/greenish vintage print balancing,
    capped to preserve original scene and skin tones).
  - Memory-safe denoising (Non-local means on <=1200 px, YCrCb bilateral above).
  - Optional mild anti-ringing sharpening.
  - Exact original output dimensions, aspect ratio, EXIF orientation, ICC profile,
    grayscale neutrality (L/LA), and alpha transparency (RGBA/LA) preserved.

Honesty guarantee:
  - Never applies aggressive smoothing or artificial face reconstruction.
  - Never fakes AI colorization of monochrome prints.
  - Explicitly reports engine="opencv_conservative_restore", isAIEnhanced=False,
    colorizeSupported=False, and processingMethod="Lightweight Photo Restoration (OpenCV)".
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from upscaler import get_process_rss_mb, get_system_resources

ENGINE_ID = "opencv_conservative_restore"
PROCESSING_METHOD = "Lightweight Photo Restoration (OpenCV)"
VALID_MODES = ("general", "conservative")
ENGINE_NOTICE = (
    "Lightweight CPU restoration targets fading, noise, mild contrast loss, and minor scratches/dust/creases. "
    "Severe damage, missing facial details, and monochrome colorization require a dedicated AI model."
)


class PhotoRestoreError(Exception):
    """Structured HTTP-safe error without internal filesystem paths."""

    def __init__(self, code: str, message: str, status_code: int = 400, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class PhotoRestoreConfig:
    max_input_dim: int
    timeout_sec: int
    nlm_max_dim: int
    proxy_max_dim: int
    min_available_ram_mb: int

    @classmethod
    def from_env(cls) -> "PhotoRestoreConfig":
        return cls(
            max_input_dim=max(
                64,
                int(
                    os.environ.get("REPIXEL_RESTORE_MAX_INPUT_DIM")
                    or os.environ.get("MAX_INPUT_DIM")
                    or "4096"
                ),
            ),
            timeout_sec=max(
                10,
                int(
                    os.environ.get("REPIXEL_RESTORE_TIMEOUT_SEC")
                    or os.environ.get("AI_REQUEST_TIMEOUT")
                    or "120"
                ),
            ),
            nlm_max_dim=max(256, int(os.environ.get("REPIXEL_RESTORE_NLM_MAX_DIM", "1200"))),
            proxy_max_dim=max(256, min(1024, int(os.environ.get("REPIXEL_RESTORE_PROXY_MAX_DIM", "768")))),
            min_available_ram_mb=max(0, int(os.environ.get("REPIXEL_MIN_AVAILABLE_RAM_MB", "64"))),
        )


def _parse_strength(settings: dict[str, Any], mode: str) -> float:
    default = 0.45 if mode == "conservative" else 0.65
    raw = settings.get("strength", default * 100.0)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val > 1.0:
        val /= 100.0
    cap = 0.70 if mode == "conservative" else 1.0
    return float(np.clip(val, 0.1, cap))


def _parse_mode(settings: dict[str, Any]) -> str:
    raw = str(settings.get("mode", "general")).strip().lower()
    if raw not in VALID_MODES:
        raise PhotoRestoreError(
            "INVALID_RESTORATION_MODE",
            "Invalid restoration mode. Supported modes are: general, conservative.",
            status_code=400,
        )
    return raw


def _make_proxy(arr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return arr
    scale = max_dim / float(longest)
    return cv2.resize(
        arr,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _detect_scratches_and_creases(
    gray_u8: np.ndarray,
    strength: float,
    proxy_max_dim: int,
) -> tuple[np.ndarray, float]:
    """
    Detects minor bright/dark dust spots, scratches, and thin creases using
    morphological top-hat / black-hat residuals on a memory-safe working proxy.
    Conservatively aborts (returns empty mask) if >2.5% of pixels trigger so
    textured areas, faces, and hair are never damaged.
    """
    orig_h, orig_w = gray_u8.shape[:2]
    proxy = _make_proxy(gray_u8, proxy_max_dim)
    ph, pw = proxy.shape[:2]
    total_px = max(1, ph * pw)

    # Small elliptical kernel targets dust specks & thin scratches
    spot_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tophat = cv2.morphologyEx(proxy, cv2.MORPH_TOPHAT, spot_kernel)
    blackhat = cv2.morphologyEx(proxy, cv2.MORPH_BLACKHAT, spot_kernel)

    # Thin directional kernels catch faint horizontal/vertical creases
    h_line = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    v_line = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
    th_h = cv2.morphologyEx(proxy, cv2.MORPH_TOPHAT, h_line)
    th_v = cv2.morphologyEx(proxy, cv2.MORPH_TOPHAT, v_line)

    thresh_spot = max(32, min(62, int(round(58 - strength * 22))))
    thresh_crease = max(38, min(72, int(round(68 - strength * 24))))

    mask_proxy = (
        (tophat > thresh_spot)
        | (blackhat > thresh_spot)
        | (th_h > thresh_crease)
        | (th_v > thresh_crease)
    ).astype(np.uint8) * 255
    del tophat, blackhat, th_h, th_v

    # Check affected fraction before dilation; high density means texture/noise, not scratches
    affected_ratio = float(np.count_nonzero(mask_proxy)) / total_px
    if affected_ratio <= 0.0001:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), 0.0
    if affected_ratio > 0.02:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), round(affected_ratio * 100.0, 2)

    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_proxy = cv2.dilate(mask_proxy, dil_kernel, iterations=1)
    affected_ratio = float(np.count_nonzero(mask_proxy)) / total_px
    if affected_ratio > 0.025:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), round(affected_ratio * 100.0, 2)

    if (ph, pw) != (orig_h, orig_w):
        full_mask = cv2.resize(mask_proxy, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        del mask_proxy
        return full_mask, round(affected_ratio * 100.0, 2)

    return mask_proxy, round(affected_ratio * 100.0, 2)


def _recover_fading_brightness_contrast(
    l_u8: np.ndarray,
    strength: float,
    enable_fading: bool,
) -> tuple[np.ndarray, bool, bool]:
    """
    Computes tone stats on a <=512 px proxy (minimal RAM) and applies:
      - Conservative percentile fading stretch (when dynamic range is compressed)
      - Gentle shadow/brightness lift (only for underexposed prints)
      - Subtle LAB CLAHE local contrast recovery
    """
    sample = _make_proxy(l_u8, 512)
    p2, p50, p98 = [float(v) for v in np.percentile(sample, [2, 50, 98])]
    luma_mean = float(sample.mean()) / 255.0
    span = p98 - p2
    del sample

    fading_corrected = False
    brightness_adjusted = False
    out_l = l_u8

    # 1. Conservative fading stretch: only on genuinely washed-out/faded prints
    #    (compressed tonal span AND lifted black floor p2 >= 45)
    if enable_fading and 12.0 < span < 175.0 and p2 >= 45.0:
        target_lo = max(8.0, p2 - min(42.0, (p2 - 8.0) * 0.55))
        target_hi = min(247.0, p98 + min(42.0, (247.0 - p98) * 0.55))
        lut_x = np.arange(256, dtype=np.float32)
        lut_s = np.clip((lut_x - p2) * ((target_hi - target_lo) / span) + target_lo, 0.0, 255.0).astype(np.uint8)
        stretched = cv2.LUT(out_l, lut_s)
        blend = min(0.50, 0.16 + strength * 0.32)
        out_l = cv2.addWeighted(stretched, blend, out_l, 1.0 - blend, 0)
        del stretched
        fading_corrected = True

    # 2. Gentle gamma lift for dark/underexposed prints (never blows highlights)
    if enable_fading and luma_mean < 0.36 and p50 < 100.0:
        gamma = float(np.clip(0.88 - (0.36 - luma_mean) * 0.55 * strength, 0.72, 0.94))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        lifted = cv2.LUT(out_l, lut)
        out_l = cv2.addWeighted(lifted, min(0.7, 0.35 + strength * 0.3), out_l, 1.0 - min(0.7, 0.35 + strength * 0.3), 0)
        del lifted
        brightness_adjusted = True

    # 3. Subtle local contrast recovery (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=1.05 + 0.35 * strength, tileGridSize=(8, 8))
    l_clahe = clahe.apply(out_l)
    clahe_blend = min(0.30, 0.12 + strength * 0.18)
    final_l = cv2.addWeighted(l_clahe, clahe_blend, out_l, 1.0 - clahe_blend, 0)
    del l_clahe
    return final_l, fading_corrected, brightness_adjusted


def _anti_ringing_mild_sharpen(img_u8: np.ndarray, amount: float) -> np.ndarray:
    """Gentle edge-gated unsharp mask with local min/max clamping (strip-processed for low RAM)."""
    if amount <= 0.02:
        return img_u8

    h = img_u8.shape[0]
    out = np.empty_like(img_u8)
    kernel = np.ones((3, 3), np.uint8)
    strip_rows = 512
    pad = 4

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        py0 = max(0, y0 - pad)
        py1 = min(h, y1 + pad)
        patch = img_u8[py0:py1]

        img_f = patch.astype(np.float32)
        blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.0, sigmaY=1.0)
        detail = img_f - blurred
        del blurred

        mask = np.clip((np.abs(detail) - 4.0) / 10.0, 0.0, 1.0)
        sharpened = img_f + detail * (amount * mask)
        del detail, mask, img_f

        lo = cv2.erode(patch, kernel).astype(np.float32) - 3.0
        hi = cv2.dilate(patch, kernel).astype(np.float32) + 3.0
        np.clip(sharpened, np.maximum(0.0, lo), np.minimum(255.0, hi), out=sharpened)
        del lo, hi

        top = y0 - py0
        bottom = top + (y1 - y0)
        out[y0:y1] = (sharpened[top:bottom] + 0.5).astype(np.uint8)
        del sharpened

    return out


class LightweightPhotoRestorer:
    """Zero-PyTorch, low-RAM conservative vintage photo restoration engine."""

    def __init__(self, config: PhotoRestoreConfig | None = None):
        self.config = config or PhotoRestoreConfig.from_env()

    def restore_image(
        self,
        img: Image.Image,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = settings or {}
        t0 = time.perf_counter()
        rss_before = get_process_rss_mb()
        icc_profile = img.info.get("icc_profile")
        orig_mode = img.mode

        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size

        if orig_w < 1 or orig_h < 1:
            raise PhotoRestoreError("INVALID_IMAGE", "Image dimensions are invalid.", status_code=400)
        if orig_w > self.config.max_input_dim or orig_h > self.config.max_input_dim:
            raise PhotoRestoreError(
                "IMAGE_TOO_LARGE",
                f"Input image ({orig_w}x{orig_h}) exceeds maximum allowed dimension ({self.config.max_input_dim}px).",
                status_code=400,
            )

        resources = get_system_resources()
        if (
            self.config.min_available_ram_mb > 0
            and 0 < resources["availableRamMb"] < self.config.min_available_ram_mb
        ):
            raise PhotoRestoreError(
                "INSUFFICIENT_MEMORY",
                "The server is temporarily low on memory. Please try again shortly or upload a smaller image.",
                status_code=503,
                retryable=True,
            )

        mode = _parse_mode(cfg)
        strength = _parse_strength(cfg, mode)
        scratch_removal = bool(cfg.get("scratchRemoval", True))
        fading_correction = bool(cfg.get("fadingCorrection", True))
        mild_sharpen = bool(cfg.get("mildSharpen", True))
        colorize_requested = bool(cfg.get("colorize", False))

        is_grayscale = orig_mode in ("L", "LA", "I", "I;16", "1")
        has_alpha = orig_mode in ("RGBA", "LA", "PA") or (
            orig_mode == "P" and "transparency" in img.info
        )

        alpha_np: np.ndarray | None = None
        inpainting_applied = False
        scratch_pct = 0.0
        fading_corrected = False
        brightness_adjusted = False
        cast_neutralized = False
        denoise_method = "none"
        sharpen_applied = False

        try:
            if has_alpha:
                if is_grayscale:
                    la_np = np.array(img if img.mode == "LA" else img.convert("LA"))
                    work_gray = la_np[:, :, 0].copy()
                    alpha_np = la_np[:, :, 1].copy()
                    del la_np
                    work_bgr = None
                else:
                    rgba_np = np.array(img if img.mode == "RGBA" else img.convert("RGBA"))
                    work_bgr = cv2.cvtColor(rgba_np[:, :, :3], cv2.COLOR_RGB2BGR)
                    alpha_np = rgba_np[:, :, 3].copy()
                    del rgba_np
                    work_gray = None
            elif is_grayscale:
                work_gray = np.array(img if img.mode == "L" else img.convert("L"))
                work_bgr = None
            else:
                rgb_np = np.array(img if img.mode == "RGB" else img.convert("RGB"))
                work_bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
                del rgb_np
                work_gray = None

            longest = max(orig_w, orig_h)

            if is_grayscale and work_gray is not None:
                if scratch_removal:
                    mask, scratch_pct = _detect_scratches_and_creases(
                        work_gray, strength, self.config.proxy_max_dim
                    )
                    if np.any(mask):
                        work_gray = cv2.inpaint(work_gray, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
                        inpainting_applied = True
                    del mask

                if longest <= self.config.nlm_max_dim:
                    h_val = 2.0 + strength * 4.0
                    denoised = cv2.fastNlMeansDenoising(work_gray, None, h_val, 7, 15)
                    work_gray = cv2.addWeighted(denoised, 0.50, work_gray, 0.50, 0)
                    del denoised
                    denoise_method = "fast_nl_means"
                else:
                    bilat = cv2.bilateralFilter(work_gray, 5, 12 + strength * 14, 12 + strength * 14)
                    work_gray = cv2.addWeighted(bilat, 0.42, work_gray, 0.58, 0)
                    del bilat
                    denoise_method = "bilateral"

                work_gray, fading_corrected, brightness_adjusted = _recover_fading_brightness_contrast(
                    work_gray, strength, enable_fading=fading_correction
                )

                if mild_sharpen:
                    work_gray = _anti_ringing_mild_sharpen(work_gray, amount=0.18 + strength * 0.14)
                    sharpen_applied = True

                if has_alpha and alpha_np is not None:
                    out_img = Image.fromarray(np.dstack((work_gray, alpha_np)), mode="LA")
                    del alpha_np
                else:
                    out_img = Image.fromarray(work_gray, mode="L")
                del work_gray
            else:
                assert work_bgr is not None
                if scratch_removal:
                    gray_for_mask = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
                    mask, scratch_pct = _detect_scratches_and_creases(
                        gray_for_mask, strength, self.config.proxy_max_dim
                    )
                    del gray_for_mask
                    if np.any(mask):
                        work_bgr = cv2.inpaint(work_bgr, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
                        inpainting_applied = True
                    del mask

                if longest <= self.config.nlm_max_dim:
                    h_luma = 2.0 + strength * 3.5
                    h_col = 2.5 + strength * 4.0
                    denoised = cv2.fastNlMeansDenoisingColored(work_bgr, None, h_luma, h_col, 7, 15)
                    work_bgr = cv2.addWeighted(denoised, 0.48, work_bgr, 0.52, 0)
                    del denoised
                    denoise_method = "fast_nl_means_colored"
                else:
                    ycrcb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2YCrCb)
                    y_c, cr_c, cb_c = cv2.split(ycrcb)
                    del ycrcb
                    cr_c = cv2.bilateralFilter(cr_c, 5, 14 + strength * 16, 14 + strength * 16)
                    cb_c = cv2.bilateralFilter(cb_c, 5, 14 + strength * 16, 14 + strength * 16)
                    y_b = cv2.bilateralFilter(y_c, 5, 9 + strength * 11, 9 + strength * 11)
                    y_c = cv2.addWeighted(y_b, 0.38, y_c, 0.62, 0)
                    del y_b
                    work_bgr = cv2.cvtColor(cv2.merge((y_c, cr_c, cb_c)), cv2.COLOR_YCrCb2BGR)
                    del y_c, cr_c, cb_c
                    denoise_method = "ycrcb_bilateral"

                lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                del lab

                l_ch, fading_corrected, brightness_adjusted = _recover_fading_brightness_contrast(
                    l_ch, strength, enable_fading=fading_correction
                )

                # Subtle cast centering on a <=512px proxy (preserves scene & skin tones)
                if fading_correction:
                    a_sample = _make_proxy(a_ch, 512)
                    b_sample = _make_proxy(b_ch, 512)
                    a_shift = float(np.clip((128.0 - float(a_sample.mean())) * 0.32 * strength, -10.0, 10.0))
                    b_shift = float(np.clip((128.0 - float(b_sample.mean())) * 0.32 * strength, -10.0, 10.0))
                    del a_sample, b_sample
                    if abs(a_shift) >= 1.8:
                        lut_a = np.clip(np.arange(256, dtype=np.float32) + a_shift, 0, 255).astype(np.uint8)
                        a_ch = cv2.LUT(a_ch, lut_a)
                        cast_neutralized = True
                    if abs(b_shift) >= 1.8:
                        lut_b = np.clip(np.arange(256, dtype=np.float32) + b_shift, 0, 255).astype(np.uint8)
                        b_ch = cv2.LUT(b_ch, lut_b)
                        cast_neutralized = True

                merged_bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                del l_ch, a_ch, b_ch, work_bgr

                if mild_sharpen:
                    final_bgr = _anti_ringing_mild_sharpen(merged_bgr, amount=0.16 + strength * 0.14)
                    sharpen_applied = True
                else:
                    final_bgr = merged_bgr
                del merged_bgr

                out_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)
                del final_bgr

                if has_alpha and alpha_np is not None:
                    out_img = Image.fromarray(np.dstack((out_rgb, alpha_np)), mode="RGBA")
                    del alpha_np
                else:
                    out_img = Image.fromarray(out_rgb, mode="RGB")
                del out_rgb
        except MemoryError as exc:
            gc.collect()
            raise PhotoRestoreError(
                "INSUFFICIENT_MEMORY",
                "Insufficient server memory to restore this image. Please try a smaller image.",
                status_code=503,
                retryable=False,
            ) from exc

        gc.collect()
        rss_after = get_process_rss_mb()
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "image": out_img,
            "iccProfile": icc_profile,
            "hasAlpha": has_alpha,
            "isGrayscale": is_grayscale,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": out_img.width, "height": out_img.height},
            "modelName": ENGINE_ID,
            "engine": ENGINE_ID,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "engineNotice": ENGINE_NOTICE,
            "colorizeRequested": colorize_requested,
            "colorizeSupported": False,
            "restorationMetrics": {
                "mode": mode,
                "strength": round(strength, 2),
                "scratchRemovalRequested": scratch_removal,
                "scratchPixelsPercent": scratch_pct,
                "inpaintingApplied": inpainting_applied,
                "fadingCorrected": fading_corrected,
                "brightnessAdjusted": brightness_adjusted,
                "colorCastNeutralized": cast_neutralized,
                "denoiseMethod": denoise_method,
                "sharpenApplied": sharpen_applied,
                "analysisProxyDim": self.config.proxy_max_dim,
            },
            "resources": {
                "rssBeforeMb": rss_before,
                "rssAfterMb": rss_after,
            },
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "modes": list(VALID_MODES),
            "engine": ENGINE_ID,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "requiresExternalWeights": False,
            "colorizeSupported": False,
            "maxInputDim": self.config.max_input_dim,
            "nlmMaxDim": self.config.nlm_max_dim,
            "proxyMaxDim": self.config.proxy_max_dim,
            "timeoutSec": self.config.timeout_sec,
        }
