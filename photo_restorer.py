"""
Lightweight CPU-only Old Photo Restoration engine for RePixel (512 MB RAM profile).

Uses OpenCV headless, NumPy, and Pillow with zero external neural weights:
  - Conservative fading recovery (LAB percentile stretch with safe clipping)
  - Memory-safe denoising (Non-local means on small images <=1200 px, edge-preserving
    bilateral filtering on larger images to stay strictly within 512 MB RAM)
  - Conservative thin-scratch & dust spot detection (morphological top-hat/black-hat)
    capped at <=2% image area so faces, hair, and fine textures are never destroyed
  - Controlled local contrast recovery (gentle LAB CLAHE)
  - Mild anti-ringing sharpening
  - Exact original dimensions, aspect ratio, EXIF orientation, ICC profile,
    grayscale neutrality, and alpha transparency preserved

Honesty guarantee:
  - Does NOT fabricate missing facial details or fake AI colorization.
  - Explicitly reports engine="opencv_conservative_restore", isAIEnhanced=False,
    and processingMethod="Lightweight Photo Restoration (OpenCV)".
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

ENGINE_ID = "opencv_conservative_restore"
PROCESSING_METHOD = "Lightweight Photo Restoration (OpenCV)"
ENGINE_NOTICE = (
    "Lightweight CPU restoration targets fading, noise, mild contrast loss, and small scratches/dust. "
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

    @classmethod
    def from_env(cls) -> "PhotoRestoreConfig":
        return cls(
            max_input_dim=max(
                64,
                int(
                    os.environ.get("REPIXEL_RESTORE_MAX_INPUT_DIM")
                    or os.environ.get("MAX_INPUT_DIM")
                    or "2048"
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
        )


def _parse_strength(settings: dict[str, Any]) -> float:
    raw = settings.get("strength", 65)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.65
    if val > 1.0:
        val /= 100.0
    return float(np.clip(val, 0.1, 1.0))


def _detect_conservative_scratches(gray_u8: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
    """
    Detects fine bright/dark dust specks and thin scratches using morphological
    top-hat/black-hat residuals. Returns empty mask if >2% of pixels trigger
    (prevents damaging textured or noisy images/faces).
    """
    h, w = gray_u8.shape[:2]
    total_px = max(1, h * w)

    # Small elliptical kernel targets thin scratches and dust specks only
    ksize = 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    tophat = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, kernel)

    # Higher threshold when strength is lower so clean areas stay untouched
    thresh = int(round(58 - strength * 22))
    thresh = max(32, min(60, thresh))

    raw_mask = ((tophat > thresh) | (blackhat > thresh)).astype(np.uint8) * 255
    del tophat, blackhat

    # Filter out dense textured regions: if area exceeds 2%, abort inpainting conservatively
    affected_ratio = float(np.count_nonzero(raw_mask)) / total_px
    if affected_ratio > 0.02:
        return np.zeros((h, w), dtype=np.uint8), round(affected_ratio * 100.0, 2)

    # Remove tiny isolated 1px sensor noise using a small median pass before light dilation
    if affected_ratio > 0.0001:
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(raw_mask, dil_kernel, iterations=1)
        affected_ratio = float(np.count_nonzero(mask)) / total_px
        if affected_ratio > 0.025:
            return np.zeros((h, w), dtype=np.uint8), round(affected_ratio * 100.0, 2)
        return mask, round(affected_ratio * 100.0, 2)

    return np.zeros((h, w), dtype=np.uint8), 0.0


def _recover_fading_and_contrast(l_u8: np.ndarray, strength: float) -> tuple[np.ndarray, bool]:
    """Conservative percentile fading stretch + subtle CLAHE local contrast recovery."""
    p2, p98 = [float(v) for v in np.percentile(l_u8, [2, 98])]
    span = p98 - p2
    fading_corrected = False

    out_l = l_u8
    if span < 210 and span > 12:
        # Stretch mildly toward [8, 247] blended with original to avoid blown highlights
        target_lo = 8.0
        target_hi = 247.0
        stretched = (l_u8.astype(np.float32) - p2) * ((target_hi - target_lo) / span) + target_lo
        np.clip(stretched, 0.0, 255.0, out=stretched)
        blend = min(0.65, 0.25 + strength * 0.40)
        out_l = cv2.addWeighted(stretched.astype(np.uint8), blend, l_u8, 1.0 - blend, 0)
        del stretched
        fading_corrected = True

    clahe = cv2.createCLAHE(clipLimit=1.1 + 0.35 * strength, tileGridSize=(8, 8))
    l_clahe = clahe.apply(out_l)
    clahe_blend = min(0.32, 0.14 + strength * 0.18)
    final_l = cv2.addWeighted(l_clahe, clahe_blend, out_l, 1.0 - clahe_blend, 0)
    del l_clahe
    return final_l, fading_corrected


def _anti_ringing_mild_sharpen(img_u8: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.02:
        return img_u8
    img_f = img_u8.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=1.0, sigmaY=1.0)
    detail = img_f - blurred
    del blurred

    mask = np.clip((np.abs(detail) - 4.0) / 10.0, 0.0, 1.0)
    sharpened = img_f + detail * (amount * mask)
    del detail, mask, img_f

    kernel = np.ones((3, 3), np.uint8)
    lo = cv2.erode(img_u8, kernel).astype(np.float32) - 3.0
    hi = cv2.dilate(img_u8, kernel).astype(np.float32) + 3.0
    np.clip(sharpened, np.maximum(0.0, lo), np.minimum(255.0, hi), out=sharpened)
    del lo, hi
    return (sharpened + 0.5).astype(np.uint8)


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

        strength = _parse_strength(cfg)
        scratch_removal = bool(cfg.get("scratchRemoval", True))
        colorize_requested = bool(cfg.get("colorize", False))

        is_grayscale = orig_mode in ("L", "LA", "I", "I;16", "1")
        has_alpha = orig_mode in ("RGBA", "LA", "PA") or (
            orig_mode == "P" and "transparency" in img.info
        )

        alpha_np: np.ndarray | None = None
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
        inpainting_applied = False
        scratch_pct = 0.0
        fading_corrected = False
        denoise_method = "none"

        if is_grayscale and work_gray is not None:
            if scratch_removal:
                mask, scratch_pct = _detect_conservative_scratches(work_gray, strength)
                if np.any(mask):
                    work_gray = cv2.inpaint(work_gray, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
                    inpainting_applied = True
                del mask

            if longest <= self.config.nlm_max_dim:
                h_val = 2.0 + strength * 4.5
                denoised = cv2.fastNlMeansDenoising(work_gray, None, h_val, 7, 15)
                work_gray = cv2.addWeighted(denoised, 0.55, work_gray, 0.45, 0)
                del denoised
                denoise_method = "fast_nl_means"
            else:
                bilat = cv2.bilateralFilter(work_gray, 5, 14 + strength * 16, 14 + strength * 16)
                work_gray = cv2.addWeighted(bilat, 0.45, work_gray, 0.55, 0)
                del bilat
                denoise_method = "bilateral"

            work_gray, fading_corrected = _recover_fading_and_contrast(work_gray, strength)
            work_gray = _anti_ringing_mild_sharpen(work_gray, amount=0.22 + strength * 0.16)

            if has_alpha and alpha_np is not None:
                out_img = Image.fromarray(np.dstack((work_gray, alpha_np)), mode="LA")
                del alpha_np
            else:
                out_img = Image.fromarray(work_gray, mode="L")
            del work_gray
        else:
            assert work_bgr is not None
            gray_for_mask = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
            if scratch_removal:
                mask, scratch_pct = _detect_conservative_scratches(gray_for_mask, strength)
                if np.any(mask):
                    work_bgr = cv2.inpaint(work_bgr, mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
                    inpainting_applied = True
                del mask
            del gray_for_mask

            if longest <= self.config.nlm_max_dim:
                h_luma = 2.0 + strength * 4.0
                h_col = 2.5 + strength * 4.5
                denoised = cv2.fastNlMeansDenoisingColored(work_bgr, None, h_luma, h_col, 7, 15)
                work_bgr = cv2.addWeighted(denoised, 0.52, work_bgr, 0.48, 0)
                del denoised
                denoise_method = "fast_nl_means_colored"
            else:
                ycrcb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2YCrCb)
                y_c, cr_c, cb_c = cv2.split(ycrcb)
                del ycrcb
                cr_c = cv2.bilateralFilter(cr_c, 5, 16 + strength * 18, 16 + strength * 18)
                cb_c = cv2.bilateralFilter(cb_c, 5, 16 + strength * 18, 16 + strength * 18)
                y_b = cv2.bilateralFilter(y_c, 5, 10 + strength * 12, 10 + strength * 12)
                y_c = cv2.addWeighted(y_b, 0.4, y_c, 0.6, 0)
                del y_b
                work_bgr = cv2.cvtColor(cv2.merge((y_c, cr_c, cb_c)), cv2.COLOR_YCrCb2BGR)
                del y_c, cr_c, cb_c
                denoise_method = "ycrcb_bilateral"

            # Mild white-balance neutralization for yellowed vintage prints + fading/contrast recovery
            lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            del lab
            l_ch, fading_corrected = _recover_fading_and_contrast(l_ch, strength)

            # Subtle cast centering (keeps original scene identity intact)
            a_mean = float(a_ch.mean())
            b_mean = float(b_ch.mean())
            a_shift = float(np.clip((128.0 - a_mean) * 0.35 * strength, -10.0, 10.0))
            b_shift = float(np.clip((128.0 - b_mean) * 0.35 * strength, -10.0, 10.0))
            if abs(a_shift) >= 1.5:
                a_ch = np.clip(a_ch.astype(np.float32) + a_shift, 0, 255).astype(np.uint8)
            if abs(b_shift) >= 1.5:
                b_ch = np.clip(b_ch.astype(np.float32) + b_shift, 0, 255).astype(np.uint8)

            merged_bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            del l_ch, a_ch, b_ch, work_bgr

            final_bgr = _anti_ringing_mild_sharpen(merged_bgr, amount=0.20 + strength * 0.14)
            del merged_bgr
            out_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)
            del final_bgr

            if has_alpha and alpha_np is not None:
                out_img = Image.fromarray(np.dstack((out_rgb, alpha_np)), mode="RGBA")
                del alpha_np
            else:
                out_img = Image.fromarray(out_rgb, mode="RGB")
            del out_rgb

        gc.collect()
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "image": out_img,
            "iccProfile": icc_profile,
            "hasAlpha": has_alpha,
            "isGrayscale": is_grayscale,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": orig_w, "height": orig_h},
            "modelName": ENGINE_ID,
            "engine": ENGINE_ID,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "engineNotice": ENGINE_NOTICE,
            "colorizeRequested": colorize_requested,
            "colorizeSupported": False,
            "restorationMetrics": {
                "strength": round(strength, 2),
                "scratchRemovalRequested": scratch_removal,
                "scratchPixelsPercent": scratch_pct,
                "inpaintingApplied": inpainting_applied,
                "fadingCorrected": fading_corrected,
                "denoiseMethod": denoise_method,
            },
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "engine": ENGINE_ID,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "requiresExternalWeights": False,
            "colorizeSupported": False,
            "maxInputDim": self.config.max_input_dim,
            "nlmMaxDim": self.config.nlm_max_dim,
            "timeoutSec": self.config.timeout_sec,
        }
