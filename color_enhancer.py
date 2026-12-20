"""
Adaptive, color-space-aware Color Enhancement engine for RePixel.

Uses commercially clean OpenCV, NumPy, and Pillow operations (no research-only
or non-commercial pretrained weights). Preserves exact original dimensions,
aspect ratio, EXIF orientation, ICC profile, grayscale neutrality, and alpha
channel transparency.

Modes:
  - natural : balanced brightness, neutral white balance, gentle contrast, minimal saturation change
  - vibrant : richer color depth with skin-tone-protected vibrance, no oversaturation
  - auto    : analyzes image exposure, contrast, saturation, and color cast; avoids altering well-balanced photos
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

VALID_MODES = ("natural", "vibrant", "auto")


class ColorEnhanceError(Exception):
    """Structured HTTP-safe error without internal filesystem paths."""

    def __init__(self, code: str, message: str, status_code: int = 400, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class ColorEnhanceConfig:
    max_input_dim: int
    analysis_max_dim: int
    timeout_sec: int

    @classmethod
    def from_env(cls) -> "ColorEnhanceConfig":
        return cls(
            max_input_dim=max(
                64,
                int(
                    os.environ.get("REPIXEL_COLOR_MAX_INPUT_DIM")
                    or os.environ.get("MAX_INPUT_DIM")
                    or "4096"
                ),
            ),
            analysis_max_dim=max(128, int(os.environ.get("REPIXEL_COLOR_ANALYSIS_MAX_DIM", "768"))),
            timeout_sec=max(
                5,
                int(
                    os.environ.get("REPIXEL_COLOR_TIMEOUT_SEC")
                    or os.environ.get("AI_REQUEST_TIMEOUT")
                    or "120"
                ),
            ),
        )


def parse_mode(settings: dict[str, Any]) -> str:
    raw = settings.get("mode") or settings.get("enhancementMode") or settings.get("profile") or "auto"
    mode = str(raw).strip().lower()
    if mode not in VALID_MODES:
        raise ColorEnhanceError(
            "INVALID_ENHANCEMENT_MODE",
            f"Invalid enhancement mode '{mode}'. Supported modes are: natural, vibrant, auto.",
            status_code=400,
        )
    return mode


def parse_strength(settings: dict[str, Any]) -> float:
    raw = settings.get("strength", 100)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if val > 1.0:
        val /= 100.0
    return float(np.clip(val, 0.0, 1.0))


def _proxy_for_analysis(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb
    scale = max_dim / float(longest)
    return cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def analyze_image(rgb_u8: np.ndarray, is_grayscale: bool, max_dim: int = 1024) -> dict[str, Any]:
    """Compute perceptual exposure, contrast, saturation, and LAB color-cast metrics."""
    sample = _proxy_for_analysis(rgb_u8, max_dim)

    if is_grayscale:
        gray = sample[:, :, 0].astype(np.float32) / 255.0
        luma_mean = float(gray.mean())
        p2, p98 = [float(v) for v in np.percentile(gray, [2, 98])]
        contrast_range = p98 - p2
        shadow_clip = float((gray <= 0.02).mean())
        highlight_clip = float((gray >= 0.98).mean())
        is_well_balanced = (
            0.36 <= luma_mean <= 0.64
            and contrast_range >= 0.58
            and shadow_clip < 0.08
            and highlight_clip < 0.08
        )
        return {
            "lumaMean": round(luma_mean, 4),
            "p2": round(p2, 4),
            "p98": round(p98, 4),
            "contrastRange": round(contrast_range, 4),
            "shadowClipRatio": round(shadow_clip, 4),
            "highlightClipRatio": round(highlight_clip, 4),
            "satMean": 0.0,
            "satP90": 0.0,
            "aShift": 0.0,
            "bShift": 0.0,
            "castMagnitude": 0.0,
            "isWellBalanced": is_well_balanced,
        }

    bgr = cv2.cvtColor(sample, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_norm = lab[:, :, 0] / 255.0
    a_centered = lab[:, :, 1] - 128.0
    b_centered = lab[:, :, 2] - 128.0

    luma_mean = float(l_norm.mean())
    p2, p98 = [float(v) for v in np.percentile(l_norm, [2, 98])]
    contrast_range = p98 - p2
    shadow_clip = float((l_norm <= 0.02).mean())
    highlight_clip = float((l_norm >= 0.98).mean())

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    sat_mean = float(sat.mean())
    sat_p90 = float(np.percentile(sat, 90))

    # Robust neutral cast estimation: exclude extreme clipped pixels and very high-chroma pixels
    chroma = np.hypot(a_centered, b_centered)
    neutral_mask = (l_norm >= 0.15) & (l_norm <= 0.88) & (chroma <= 28.0)
    if int(neutral_mask.sum()) >= max(64, int(sample.shape[0] * sample.shape[1] * 0.05)):
        a_shift = float(np.median(a_centered[neutral_mask]))
        b_shift = float(np.median(b_centered[neutral_mask]))
    else:
        a_shift = 0.0
        b_shift = 0.0
    cast_mag = float(np.hypot(a_shift, b_shift))

    # Avoid fighting intentionally monochrome/near-gray or heavily stylized scenes
    is_well_balanced = (
        0.38 <= luma_mean <= 0.62
        and contrast_range >= 0.56
        and cast_mag <= 4.5
        and 0.18 <= sat_mean <= 0.52
        and shadow_clip < 0.08
        and highlight_clip < 0.08
    )

    return {
        "lumaMean": round(luma_mean, 4),
        "p2": round(p2, 4),
        "p98": round(p98, 4),
        "contrastRange": round(contrast_range, 4),
        "shadowClipRatio": round(shadow_clip, 4),
        "highlightClipRatio": round(highlight_clip, 4),
        "satMean": round(sat_mean, 4),
        "satP90": round(sat_p90, 4),
        "aShift": round(a_shift, 3),
        "bShift": round(b_shift, 3),
        "castMagnitude": round(cast_mag, 3),
        "isWellBalanced": is_well_balanced,
    }


def _compute_skin_mask(bgr_u8: np.ndarray) -> np.ndarray:
    """Soft skin-tone protection mask in [0, 1] using YCrCb thresholds."""
    ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    raw = (
        (y_ch > 45)
        & (cr_ch >= 133)
        & (cr_ch <= 173)
        & (cb_ch >= 77)
        & (cb_ch <= 127)
    ).astype(np.float32)
    if float(raw.mean()) < 0.002:
        return raw
    return cv2.GaussianBlur(raw, (11, 11), 0)


def _apply_tone_curve(
    l_norm: np.ndarray,
    gamma: float,
    contrast: float,
    shadow_lift: float,
    highlight_compress: float,
) -> np.ndarray:
    """
    Smooth float32 luminance curve with soft shadow & highlight shoulders
    to prevent clipping and 8-bit banding.
    """
    out = np.clip(l_norm, 0.0, 1.0)

    if abs(gamma - 1.0) > 1e-3:
        out = np.power(np.maximum(out, 1e-6), gamma)

    if shadow_lift > 1e-4:
        # Smoothly lifts shadows while tapering off above midtones
        out = out + shadow_lift * ((1.0 - out) ** 2.4) * np.sqrt(np.maximum(out, 1e-6))

    if highlight_compress > 1e-4:
        # Gently rolls back bright highlights without muddying midtones
        out = out - highlight_compress * (out ** 2.8) * (1.0 - 0.15 * out)

    if abs(contrast) > 1e-3:
        # Midtone-anchored S-curve (continuous, monotone for moderate contrast)
        s_curve = out - contrast * np.sin(2.0 * np.pi * out) / (2.0 * np.pi)
        out = s_curve

    return np.clip(out, 0.0, 1.0)


def _plan_corrections(stats: dict[str, Any], mode: str, user_strength: float) -> dict[str, float]:
    """
    Compute image-adaptive correction parameters.
    Never applies the exact same correction strength to every image.
    """
    luma = stats["lumaMean"]
    dr = stats["contrastRange"]
    sat = stats["satMean"]
    cast = stats["castMagnitude"]
    well_balanced = stats["isWellBalanced"]

    # Exposure target: gentle nudge toward balanced midtone (~0.50), capped strictly
    target_luma = 0.50
    luma_err = target_luma - luma  # >0 means dark, <0 means overexposed

    if mode == "auto" and well_balanced:
        # Preserve already well-balanced photographs with near-identity processing
        return {
            "gamma": 1.0,
            "shadowLift": 0.0,
            "highlightCompress": 0.0,
            "contrast": 0.0,
            "claheBlend": 0.0,
            "wbStrength": 0.0,
            "vibrance": 0.0,
            "correctionApplied": 0.0,
        }

    # Adaptive exposure / gamma
    # Protect bright studio/product photos: only darken strongly if highlights clip OR shadows are washed out (p2 high)
    genuinely_overexposed = (
        luma_err < -0.06
        and (stats["highlightClipRatio"] >= 0.05 or stats["p2"] >= 0.58)
    )
    if luma_err > 0.04:
        # Dark photo: lift gamma smoothly & recover shadows
        gamma = float(np.clip(1.0 - luma_err * 0.95, 0.58, 0.98))
        shadow_lift = float(np.clip(luma_err * 0.42, 0.0, 0.18))
        highlight_compress = 0.03
    elif genuinely_overexposed:
        # Overexposed photo: gently bring highlights down
        gamma = float(np.clip(1.0 + (-luma_err) * 1.15, 1.02, 1.48))
        shadow_lift = 0.0
        highlight_compress = float(np.clip((-luma_err) * 0.35, 0.0, 0.18))
    else:
        gamma = 1.0
        shadow_lift = 0.015 if luma < 0.45 else 0.0
        highlight_compress = 0.015 if stats["highlightClipRatio"] > 0.03 else 0.0

    # Adaptive contrast & local depth (only boost when dull / narrow dynamic range)
    dullness = float(np.clip((0.72 - dr) / 0.50, 0.0, 1.0))
    contrast = dullness * (0.34 if mode == "vibrant" else 0.24)
    clahe_blend = dullness * (0.24 if mode == "vibrant" else 0.16)

    # Adaptive white balance (skip negligible casts and cap strong casts)
    if cast <= 3.0:
        wb_strength = 0.0
    else:
        wb_strength = float(np.clip((cast - 3.0) / 16.0, 0.0, 0.65 if mode == "natural" else 0.55))

    # Adaptive vibrance (protected against oversaturation & skin tones)
    if mode == "natural":
        sat_room = float(np.clip((0.40 - sat) / 0.40, 0.0, 1.0))
        vibrance = sat_room * 0.12
    elif mode == "vibrant":
        sat_room = float(np.clip((0.68 - sat) / 0.55, 0.18, 1.0))
        vibrance = sat_room * 0.38
    else:  # auto
        sat_room = float(np.clip((0.44 - sat) / 0.44, 0.0, 1.0))
        vibrance = sat_room * 0.24

    # Scale gently if Natural mode & already fairly balanced
    mode_scale = 0.78 if (mode == "natural" and well_balanced) else 1.0
    if mode == "vibrant" and well_balanced:
        # Still add subtle vibrance/depth without altering exposure or white balance heavily
        gamma = 1.0
        wb_strength *= 0.25
        contrast = max(contrast, 0.14)
        vibrance = max(vibrance, 0.22)

    factor = user_strength * mode_scale
    gamma = 1.0 + (gamma - 1.0) * factor
    shadow_lift *= factor
    highlight_compress *= factor
    contrast *= factor
    clahe_blend *= factor
    wb_strength *= factor
    vibrance *= factor

    correction_applied = float(
        min(
            1.0,
            abs(gamma - 1.0) * 1.5
            + shadow_lift * 2.0
            + highlight_compress * 2.0
            + contrast * 1.2
            + wb_strength * 0.8
            + vibrance * 1.2,
        )
    )

    return {
        "gamma": round(gamma, 4),
        "shadowLift": round(shadow_lift, 4),
        "highlightCompress": round(highlight_compress, 4),
        "contrast": round(contrast, 4),
        "claheBlend": round(clahe_blend, 4),
        "wbStrength": round(wb_strength, 4),
        "vibrance": round(vibrance, 4),
        "correctionApplied": round(correction_applied, 4),
    }


def _apply_enhancement_gray(l_u8: np.ndarray, plan: dict[str, float]) -> np.ndarray:
    if plan["correctionApplied"] < 1e-4:
        return l_u8

    h, w = l_u8.shape[:2]
    out = np.empty_like(l_u8)
    strip_rows = 512
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        l_norm = l_u8[y0:y1, :].astype(np.float32) / 255.0
        toned = _apply_tone_curve(
            l_norm,
            gamma=plan["gamma"],
            contrast=plan["contrast"],
            shadow_lift=plan["shadowLift"],
            highlight_compress=plan["highlightCompress"],
        )
        out[y0:y1, :] = np.clip(toned * 255.0 + 0.5, 0, 255).astype(np.uint8)

    if plan["claheBlend"] > 0.01:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_clahe = clahe.apply(out)
        cv2.addWeighted(out, 1.0 - plan["claheBlend"], l_clahe, plan["claheBlend"], 0.0, dst=out)
        del l_clahe

    return out


def _apply_enhancement_rgb(
    rgb_u8: np.ndarray,
    stats: dict[str, Any],
    plan: dict[str, float],
) -> np.ndarray:
    if plan["correctionApplied"] < 1e-4:
        return rgb_u8

    h, w = rgb_u8.shape[:2]
    out_rgb = np.empty_like(rgb_u8)
    use_clahe = plan["claheBlend"] > 0.01
    use_wb = plan["wbStrength"] > 0.01
    use_vibrance = plan["vibrance"] > 0.005

    a_delta = float(np.clip(stats["aShift"] * plan["wbStrength"], -12.0, 12.0)) if use_wb else 0.0
    b_delta = float(np.clip(stats["bShift"] * plan["wbStrength"], -12.0, 12.0)) if use_wb else 0.0

    # Precompute a smooth 256-entry tone LUT so global CLAHE sees consistent luminance
    # across the entire image with minimal memory (1 byte/pixel).
    lut_x = np.arange(256, dtype=np.float32) / 255.0
    lut_y = _apply_tone_curve(
        lut_x,
        gamma=plan["gamma"],
        contrast=plan["contrast"],
        shadow_lift=plan["shadowLift"],
        highlight_compress=plan["highlightCompress"],
    )
    tone_lut = np.clip(lut_y * 255.0 + 0.5, 0, 255).astype(np.uint8)

    clahe_l_full: np.ndarray | None = None
    if use_clahe:
        # Compute full-frame uint8 L once so CLAHE tiles match seamlessly across strips
        l_guide = np.empty((h, w), dtype=np.uint8)
        for y0 in range(0, h, 512):
            y1 = min(h, y0 + 512)
            strip_bgr = cv2.cvtColor(rgb_u8[y0:y1, :], cv2.COLOR_RGB2BGR)
            strip_lab = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2LAB)
            l_guide[y0:y1, :] = cv2.LUT(strip_lab[:, :, 0], tone_lut)
        clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
        clahe_l_full = clahe.apply(l_guide)
        cv2.addWeighted(l_guide, 1.0 - plan["claheBlend"], clahe_l_full, plan["claheBlend"], 0.0, dst=clahe_l_full)
        del l_guide

    strip_rows = 512
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        strip_bgr = cv2.cvtColor(rgb_u8[y0:y1, :], cv2.COLOR_RGB2BGR)
        skin_mask = _compute_skin_mask(strip_bgr) if (use_wb or use_vibrance) else None

        lab = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2LAB)
        if clahe_l_full is not None:
            lab[:, :, 0] = clahe_l_full[y0:y1, :]
        else:
            lab[:, :, 0] = cv2.LUT(lab[:, :, 0], tone_lut)

        if use_wb and skin_mask is not None:
            wb_factor = 1.0 - 0.55 * skin_mask
            a_f = lab[:, :, 1].astype(np.float32) - a_delta * wb_factor
            b_f = lab[:, :, 2].astype(np.float32) - b_delta * wb_factor
            lab[:, :, 1] = np.clip(a_f + 0.5, 0.0, 255.0).astype(np.uint8)
            lab[:, :, 2] = np.clip(b_f + 0.5, 0.0, 255.0).astype(np.uint8)

        merged_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        del lab

        if use_vibrance and skin_mask is not None:
            hsv = cv2.cvtColor(merged_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            sat_norm = hsv[:, :, 1] / 255.0
            room = (1.0 - sat_norm) ** 1.15
            skin_protection = 1.0 - 0.70 * skin_mask
            luma_gate = np.clip((hsv[:, :, 2] / 255.0 - 0.05) / 0.15, 0.0, 1.0)
            gain = 1.0 + plan["vibrance"] * room * skin_protection * luma_gate
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * gain, 0.0, 255.0)
            merged_bgr = cv2.cvtColor(np.clip(hsv + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            del hsv

        out_rgb[y0:y1, :] = cv2.cvtColor(merged_bgr, cv2.COLOR_BGR2RGB)
        del merged_bgr, strip_bgr, skin_mask

    if clahe_l_full is not None:
        del clahe_l_full
    return out_rgb


class ColorEnhancer:
    """Reusable, stateless Color Enhancement processor."""

    def __init__(self, config: ColorEnhanceConfig | None = None):
        self.config = config or ColorEnhanceConfig.from_env()

    def enhance_image(
        self,
        img: Image.Image,
        mode: str = "auto",
        strength: float = 1.0,
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ColorEnhanceError(
                "INVALID_ENHANCEMENT_MODE",
                f"Invalid enhancement mode '{mode}'. Supported modes are: natural, vibrant, auto.",
                status_code=400,
            )

        t0 = time.perf_counter()
        icc_profile = img.info.get("icc_profile")
        orig_mode = img.mode

        # Preserve true EXIF orientation without changing dimensions/aspect ratio
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size

        if orig_w < 1 or orig_h < 1:
            raise ColorEnhanceError("INVALID_IMAGE", "Image dimensions are invalid.", status_code=400)

        if orig_w > self.config.max_input_dim or orig_h > self.config.max_input_dim:
            raise ColorEnhanceError(
                "IMAGE_TOO_LARGE",
                f"Input image ({orig_w}x{orig_h}) exceeds maximum allowed dimension ({self.config.max_input_dim}px).",
                status_code=400,
            )

        is_grayscale = orig_mode in ("L", "LA", "I", "I;16", "1")
        has_alpha = orig_mode in ("RGBA", "LA", "PA") or (
            orig_mode == "P" and "transparency" in img.info
        )

        alpha_np: np.ndarray | None = None
        if has_alpha:
            if is_grayscale:
                la = img.convert("LA")
                l_np, alpha_np = np.array(la.split()[0]), np.array(la.split()[1])
                rgb_np = np.stack([l_np, l_np, l_np], axis=2)
            else:
                rgba_np = np.array(img.convert("RGBA"))
                rgb_np = rgba_np[:, :, :3]
                alpha_np = rgba_np[:, :, 3]
        elif is_grayscale:
            l_np = np.array(img.convert("L"))
            rgb_np = np.stack([l_np, l_np, l_np], axis=2)
        else:
            rgb_np = np.array(img.convert("RGB"))

        stats = analyze_image(rgb_np, is_grayscale=is_grayscale, max_dim=self.config.analysis_max_dim)
        plan = _plan_corrections(stats, mode=mode, user_strength=strength)

        try:
            if is_grayscale:
                out_gray = _apply_enhancement_gray(rgb_np[:, :, 0], plan)
                if has_alpha and alpha_np is not None:
                    out_img = Image.fromarray(np.dstack((out_gray, alpha_np)), mode="LA")
                else:
                    out_img = Image.fromarray(out_gray, mode="L")
            else:
                out_rgb = _apply_enhancement_rgb(rgb_np, stats, plan)
                if has_alpha and alpha_np is not None:
                    out_img = Image.fromarray(np.dstack((out_rgb, alpha_np)), mode="RGBA")
                else:
                    out_img = Image.fromarray(out_rgb, mode="RGB")
        finally:
            gc.collect()

        duration_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "image": out_img,
            "iccProfile": icc_profile,
            "hasAlpha": has_alpha,
            "isGrayscale": is_grayscale,
            "enhancementMode": mode,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": out_img.width, "height": out_img.height},
            "analysis": {
                "isWellBalanced": stats["isWellBalanced"],
                "lumaMean": stats["lumaMean"],
                "contrastRange": stats["contrastRange"],
                "satMean": stats["satMean"],
                "castMagnitude": stats["castMagnitude"],
                "correctionApplied": plan["correctionApplied"],
            },
            "plan": plan,
            "engine": "adaptive_lab_hsv_opencv",
            "processingMethod": "Adaptive Color Enhancement (OpenCV)",
            "isAIEnhanced": False,
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        return {
            "ready": True,
            "modes": list(VALID_MODES),
            "maxInputDim": self.config.max_input_dim,
            "analysisMaxDim": self.config.analysis_max_dim,
            "timeoutSec": self.config.timeout_sec,
            "engine": "adaptive_lab_hsv_opencv",
            "processingMethod": "Adaptive Color Enhancement (OpenCV)",
            "isAIEnhanced": False,
            "requiresExternalWeights": False,
        }
