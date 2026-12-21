"""
Lightweight CPU-only Image Upscaler for RePixel (512 MB RAM profile).

Removes PyTorch, TorchVision, CUDA, and heavyweight neural runtime dependencies.
Uses tiled Lanczos4 interpolation with gentle, anti-ringing Iterative Back-Projection (IBP)
using only NumPy, OpenCV headless, and Pillow.

Honesty guarantee:
  - Explicitly reports engine="standard_lanczos_ibp", isAIEnhanced=False, and
    processingMethod="Standard High-Quality Upscaling".
  - Never misrepresents conventional upscaling as AI/Real-ESRGAN super-resolution.
  - Preserves exact 2x / 4x dimensions, aspect ratio, EXIF orientation, ICC profile,
    grayscale neutrality, and PNG/WebP alpha transparency.
  - Keeps the same public interface so a neural engine can be plugged in later
    without changing backend or frontend API contracts.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("repixel.upscaler")

BASE_DIR = Path(__file__).resolve().parent

ENGINE_ID = "standard_lanczos_ibp"
PROCESSING_METHOD = "Standard High-Quality Upscaling"
ENGINE_LABEL = "Standard High-Quality Upscaling (CPU Low-RAM)"
FALLBACK_REASON = (
    "Running the lightweight 512 MB CPU-only profile (Lanczos4 + mild noise reduction + "
    "luminance Iterative Back-Projection + edge-gated sharpening). "
    "Neural AI super-resolution (e.g. Real-ESRGAN) is disabled on this low-RAM host."
)

# Retained constants for optional future/external model scripts (download_models.py)
OFFICIAL_MODEL_URLS = {
    2: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    4: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}
OFFICIAL_MODEL_FILENAMES = {
    2: "RealESRGAN_x2plus.pth",
    4: "RealESRGAN_x4plus.pth",
}


class UpscalerError(Exception):
    """Structured error carrying an HTTP-safe code and message without internal paths."""

    def __init__(self, code: str, message: str, status_code: int = 500, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


def get_process_rss_mb() -> float:
    """Stdlib-only current process RSS in MB (Windows K32GetProcessMemoryInfo / Linux /proc)."""
    try:
        if sys.platform == "win32":
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            p = PMC()
            p.cb = ctypes.sizeof(PMC)
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(PMC),
                ctypes.c_ulong,
            ]
            k.K32GetProcessMemoryInfo.restype = ctypes.c_int
            if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb):
                return round(p.WorkingSetSize / (1024 * 1024), 1)
        elif Path("/proc/self/statm").exists():
            rss_pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
            return round((rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def get_system_resources() -> dict[str, Any]:
    """Stdlib-only CPU and RAM (cgroup v1/v2-aware on Linux/Render) detector."""
    cpu_count = os.cpu_count() or 1
    total_ram_mb = 0
    available_ram_mb = 0

    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_ram_mb = int(stat.ullTotalPhys // (1024 * 1024))
                available_ram_mb = int(stat.ullAvailPhys // (1024 * 1024))
        elif Path("/proc/meminfo").exists():
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1]) // 1024
            total_ram_mb = info.get("MemTotal", 0)
            available_ram_mb = info.get("MemAvailable", info.get("MemFree", 0))

            # Respect cgroup v2 memory limits (Render / Docker), excluding reclaimable file cache
            cg2_max = Path("/sys/fs/cgroup/memory.max")
            cg2_cur = Path("/sys/fs/cgroup/memory.current")
            cg2_stat = Path("/sys/fs/cgroup/memory.stat")
            if cg2_max.exists() and cg2_cur.exists():
                raw_max = cg2_max.read_text(encoding="utf-8").strip()
                if raw_max.isdigit():
                    limit_mb = int(raw_max) // (1024 * 1024)
                    used_b = int(cg2_cur.read_text(encoding="utf-8").strip())
                    reclaimable_b = 0
                    if cg2_stat.exists():
                        for sline in cg2_stat.read_text(encoding="utf-8").splitlines():
                            sp = sline.split()
                            if len(sp) == 2 and sp[0] in ("inactive_file", "file") and sp[1].isdigit():
                                if sp[0] == "inactive_file":
                                    reclaimable_b = int(sp[1])
                                    break
                    used_mb = max(0, used_b - reclaimable_b) // (1024 * 1024)
                    if 0 < limit_mb < (total_ram_mb or limit_mb + 1):
                        total_ram_mb = limit_mb
                        available_ram_mb = max(0, limit_mb - used_mb)
            else:
                # Respect cgroup v1 memory limits
                cg1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                cg1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                if cg1_max.exists() and cg1_cur.exists():
                    raw_max = cg1_max.read_text(encoding="utf-8").strip()
                    if raw_max.isdigit():
                        limit_mb = int(raw_max) // (1024 * 1024)
                        used_mb = int(cg1_cur.read_text(encoding="utf-8").strip()) // (1024 * 1024)
                        if 0 < limit_mb < (total_ram_mb or limit_mb + 1):
                            total_ram_mb = limit_mb
                            available_ram_mb = max(0, limit_mb - used_mb)
    except Exception:
        pass

    return {
        "cpuCount": cpu_count,
        "totalRamMb": total_ram_mb,
        "availableRamMb": available_ram_mb,
        "processRssMb": get_process_rss_mb(),
        "cudaAvailable": False,
        "runtime": "cpu-only",
        "maxConcurrentInferences": 1,
    }


@dataclass(frozen=True)
class UpscalerConfig:
    model_dir: Path
    x2_model_path: Path
    x4_model_path: Path
    tile_size: int
    tile_pad: int
    max_input_dim: int
    max_output_dim: int
    timeout_sec: int
    temp_dir: Path
    temp_max_age_sec: int
    min_available_ram_mb: int
    ibp_iterations: int
    auto_deblock_jpeg: bool

    @classmethod
    def from_env(cls) -> "UpscalerConfig":
        model_dir = Path(os.environ.get("REPIXEL_MODEL_DIR", str(BASE_DIR / "models"))).resolve()
        x2_path = Path(
            os.environ.get("REALESRGAN_X2_MODEL_PATH", str(model_dir / OFFICIAL_MODEL_FILENAMES[2]))
        ).resolve()
        x4_path = Path(
            os.environ.get("REALESRGAN_X4_MODEL_PATH", str(model_dir / OFFICIAL_MODEL_FILENAMES[4]))
        ).resolve()

        max_input_dim = max(
            64,
            int(os.environ.get("MAX_INPUT_DIM") or os.environ.get("REPIXEL_MAX_INPUT_DIM") or "4096"),
        )
        max_output_dim = max(
            256,
            int(os.environ.get("REPIXEL_MAX_OUTPUT_DIM", "8192")),
        )
        timeout_sec = max(
            10,
            int(
                os.environ.get("AI_REQUEST_TIMEOUT")
                or os.environ.get("REPIXEL_PROCESSING_TIMEOUT_SEC")
                or "120"
            ),
        )
        tile_size = max(128, min(1024, int(os.environ.get("REPIXEL_TILE_SIZE", "512"))))
        tile_pad = max(8, min(32, int(os.environ.get("REPIXEL_TILE_PAD", "16"))))
        temp_dir = Path(os.environ.get("REPIXEL_TEMP_DIR", str(BASE_DIR / "tmp"))).resolve()
        temp_max_age_sec = max(60, int(os.environ.get("REPIXEL_TEMP_MAX_AGE_SEC", "1800")))
        min_available_ram_mb = max(0, int(os.environ.get("REPIXEL_MIN_AVAILABLE_RAM_MB", "64")))
        ibp_iterations = max(0, min(4, int(os.environ.get("REPIXEL_IBP_ITERATIONS", "2"))))
        auto_deblock_jpeg = os.environ.get("REPIXEL_AUTO_DEBLOCK_JPEG", "true").strip().lower() != "false"

        return cls(
            model_dir=model_dir,
            x2_model_path=x2_path,
            x4_model_path=x4_path,
            tile_size=tile_size,
            tile_pad=tile_pad,
            max_input_dim=max_input_dim,
            max_output_dim=max_output_dim,
            timeout_sec=timeout_sec,
            temp_dir=temp_dir,
            temp_max_age_sec=temp_max_age_sec,
            min_available_ram_mb=min_available_ram_mb,
            ibp_iterations=ibp_iterations,
            auto_deblock_jpeg=auto_deblock_jpeg,
        )

    def model_path_for(self, scale: int) -> Path:
        return self.x2_model_path if scale == 2 else self.x4_model_path


def cleanup_stale_temp_files(temp_dir: Path, max_age_sec: int) -> int:
    """Deletes expired temporary files safely without raising on missing files."""
    if not temp_dir.exists():
        return 0
    removed = 0
    cutoff = time.time() - max_age_sec
    for entry in temp_dir.iterdir():
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def analyze_image(
    img: Image.Image,
    source_format: str = "PNG",
    has_alpha: bool = False,
    is_grayscale: bool = False,
) -> dict[str, Any]:
    """Lightweight pre-inference analysis (<2 ms) on a <=256 px proxy."""
    orig_w, orig_h = img.size
    aspect_ratio = round(orig_w / max(1, orig_h), 3)
    megapixels = round((orig_w * orig_h) / 1_000_000.0, 3)

    max_side = max(orig_w, orig_h)
    if max_side > 256:
        scale_down = 256.0 / max_side
        pw = max(16, int(round(orig_w * scale_down)))
        ph = max(16, int(round(orig_h * scale_down)))
        proxy = img.convert("RGB").resize((pw, ph), Image.Resampling.BILINEAR)
    else:
        proxy = img if img.mode == "RGB" else img.convert("RGB")

    rgb = np.array(proxy, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(lap.var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_density = float(np.mean(np.sqrt(gx * gx + gy * gy) > 65.0))

    # Fast Immerkaer noise sigma estimate (<0.5 ms) on a native-resolution center crop
    # so downsampling never averages away real sensor/compression noise.
    h_full, w_full = img.height, img.width
    if h_full > 256 or w_full > 256:
        cw = min(256, w_full)
        ch = min(256, h_full)
        cx0 = (w_full - cw) // 2
        cy0 = (h_full - ch) // 2
        noise_crop = img.crop((cx0, cy0, cx0 + cw, cy0 + ch)).convert("L")
        noise_gray = np.array(noise_crop, dtype=np.float32)
    else:
        noise_gray = gray.astype(np.float32)

    noise_level = 0.0
    if noise_gray.shape[0] >= 8 and noise_gray.shape[1] >= 8:
        noise_kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
        resp = cv2.filter2D(noise_gray, cv2.CV_32F, noise_kernel)
        inner = np.abs(resp[1:-1, 1:-1])
        # Use median-based robust scale so sharp edges don't masquerade as noise
        mad_sigma = float(np.median(inner)) * 1.4826 / 6.0
        mean_sigma = float(np.mean(inner)) * (np.sqrt(0.5 * np.pi) / 6.0)
        noise_level = min(mean_sigma, mad_sigma) if mad_sigma > 0 else mean_sigma

    gf = gray.astype(np.float32)
    h_g, w_g = gray.shape

    blockiness = 1.0
    if h_g >= 24 and w_g >= 24:
        h_diff = np.abs(np.diff(gf, axis=1))
        v_diff = np.abs(np.diff(gf, axis=0))
        hb = float(np.mean(h_diff[:, 7::8])) if h_diff.shape[1] >= 8 else 0.0
        vb = float(np.mean(v_diff[7::8, :])) if v_diff.shape[0] >= 8 else 0.0
        hi = float(np.mean(h_diff)) + 1e-4
        vi = float(np.mean(v_diff)) + 1e-4
        blockiness = 0.5 * ((hb / hi) + (vb / vi))

    return {
        "width": orig_w,
        "height": orig_h,
        "aspectRatio": aspect_ratio,
        "format": str(source_format or "PNG").upper(),
        "colorMode": img.mode,
        "hasAlpha": bool(has_alpha),
        "isGrayscale": bool(is_grayscale),
        "megapixels": megapixels,
        "sharpness": round(sharpness, 1),
        "edgeDensity": round(edge_density, 3),
        "noiseLevel": round(noise_level, 2),
        "blockinessScore": round(blockiness, 3),
    }


def _plan_upscale_enhancement(
    analysis: dict[str, Any],
    scale: int,
    base_ibp_iterations: int,
    is_grayscale: bool,
    auto_deblock_jpeg: bool,
    detected_fmt: str,
) -> dict[str, Any]:
    """
    Choose gentle, image-adaptive parameters for Lanczos4 + mild denoise + Y-IBP
    + halo-free edge sharpening. Avoids oversharpening crisp text/graphics and
    avoids magnifying grain on noisy or compressed photos.
    """
    sharpness = float(analysis.get("sharpness", 250.0))
    noise_level = float(analysis.get("noiseLevel", 0.0))
    blockiness = float(analysis.get("blockinessScore", 1.0))
    edge_density = float(analysis.get("edgeDensity", 0.1))

    # Mild noise reduction: skip on ultra-clean graphics/text, scale gently on noisy photos
    jpeg_blocky = (
        auto_deblock_jpeg
        and not is_grayscale
        and detected_fmt in ("JPEG", "JPG")
        and blockiness >= 1.15
        and edge_density < 0.25
    )
    if noise_level >= 2.5 or jpeg_blocky:
        noise_factor = max(0.0, (noise_level - 2.0) / 14.0)
        block_factor = max(0.0, (blockiness - 1.10) * 0.55) if jpeg_blocky else 0.0
        denoise_strength = float(np.clip(max(noise_factor, block_factor), 0.08, 0.30))
    else:
        denoise_strength = 0.0

    # Adaptive IBP gain (damped on noisy images so grain is never amplified)
    base_gain = 0.34 if scale == 2 else 0.30
    if noise_level > 6.0:
        ibp_gain = round(max(0.18, base_gain - (noise_level - 6.0) * 0.014), 3)
    else:
        ibp_gain = base_gain

    # Adaptive intelligent edge sharpening on luminance (Y) only
    if sharpness < 180.0:
        sharpen_amount = 0.42 if scale == 2 else 0.38
    elif sharpness < 750.0:
        sharpen_amount = 0.32 if scale == 2 else 0.30
    else:
        sharpen_amount = 0.22 if scale == 2 else 0.20

    # Slightly reduce sharpening on visibly noisy photos & raise dead-zone floor
    if noise_level > 4.0:
        sharpen_amount *= max(0.62, 1.0 - (noise_level - 4.0) * 0.028)
    edge_threshold = float(np.clip(2.8 + max(0.0, noise_level - 1.8) * 0.45, 2.8, 7.5))
    sharpen_sigma = 0.85 if scale == 2 else 1.05
    clamp_margin = 3.5 if scale == 2 else 4.0

    return {
        "denoiseStrength": round(denoise_strength, 3),
        "deblockApplied": bool(jpeg_blocky and denoise_strength > 0.02),
        "noiseReductionApplied": bool(denoise_strength > 0.02),
        "ibpIterations": int(base_ibp_iterations),
        "ibpGain": round(ibp_gain, 3),
        "sharpenAmount": round(float(sharpen_amount), 3),
        "sharpenSigma": sharpen_sigma,
        "edgeThreshold": round(edge_threshold, 2),
        "clampMargin": clamp_margin,
        "edgeSharpenApplied": bool(sharpen_amount > 0.02),
    }


def _apply_mild_denoise_y_and_chroma(
    y_ch: np.ndarray,
    cr_ch: np.ndarray | None,
    cb_ch: np.ndarray | None,
    strength: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Mild edge-preserving bilateral denoising applied per tile before upscaling.
    Chroma channels receive slightly stronger smoothing than luminance so color
    speckle disappears while true textures and sharp edges remain crisp.
    """
    if strength <= 0.02:
        return y_ch, cr_ch, cb_ch

    # Very light luma blend so real fine details/skin texture are preserved
    luma_sigma = 6.0 + strength * 18.0
    y_soft = cv2.bilateralFilter(y_ch, 5, luma_sigma, luma_sigma)
    y_blend = min(0.28, strength * 0.90)
    y_out = cv2.addWeighted(y_soft, y_blend, y_ch, 1.0 - y_blend, 0)
    del y_soft

    cr_out = cr_ch
    cb_out = cb_ch
    if cr_ch is not None and cb_ch is not None:
        chroma_sigma = 10.0 + strength * 26.0
        cr_soft = cv2.bilateralFilter(cr_ch, 5, chroma_sigma, chroma_sigma)
        cb_soft = cv2.bilateralFilter(cb_ch, 5, chroma_sigma, chroma_sigma)
        c_blend = min(0.55, 0.20 + strength * 1.15)
        cr_out = cv2.addWeighted(cr_soft, c_blend, cr_ch, 1.0 - c_blend, 0)
        cb_out = cv2.addWeighted(cb_soft, c_blend, cb_ch, 1.0 - c_blend, 0)
        del cr_soft, cb_soft

    return y_out, cr_out, cb_out


def _enhance_luma_plane_u8(
    lr_y_u8: np.ndarray,
    scale: int,
    params: dict[str, Any],
) -> np.ndarray:
    """
    Resample a single luminance (Y / L) plane with Lanczos4, apply gentle
    Iterative Back-Projection (IBP) and intelligent edge-gated unsharp masking,
    then clamp strictly to the local LINEAR neighborhood to eliminate halos,
    ringing, and artificial textures. Uses 1-channel float32 (3x less RAM).
    """
    h, w = lr_y_u8.shape[:2]
    target_w = w * scale
    target_h = h * scale

    hr_u8 = cv2.resize(lr_y_u8, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    iterations = int(params.get("ibpIterations", 2))
    ibp_gain = float(params.get("ibpGain", 0.34))
    sharpen_amount = float(params.get("sharpenAmount", 0.30))
    sharpen_sigma = float(params.get("sharpenSigma", 0.85))
    edge_threshold = float(params.get("edgeThreshold", 3.0))
    clamp_margin = float(params.get("clampMargin", 3.5))

    if iterations <= 0 and sharpen_amount <= 0.02:
        return hr_u8

    hr_f = hr_u8.astype(np.float32)
    del hr_u8

    # 1. Luminance-only Iterative Back-Projection (recovers crisp structural contrast)
    if iterations > 0 and ibp_gain > 0.0:
        lr_f = lr_y_u8.astype(np.float32)
        for _ in range(iterations):
            sim_lr = cv2.resize(hr_f, (w, h), interpolation=cv2.INTER_AREA)
            residual_lr = lr_f - sim_lr
            del sim_lr
            residual_hr = cv2.resize(residual_lr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            del residual_lr
            hr_f += ibp_gain * residual_hr
            del residual_hr
            np.clip(hr_f, 0.0, 255.0, out=hr_f)
        del lr_f

    # 2. Intelligent edge-gated sharpening (dead-zone protects smooth skin/sky from grain)
    if sharpen_amount > 0.02:
        blurred = cv2.GaussianBlur(hr_f, (0, 0), sigmaX=sharpen_sigma, sigmaY=sharpen_sigma)
        detail = hr_f - blurred
        del blurred
        edge_mask = np.clip((np.abs(detail) - edge_threshold) / 9.0, 0.0, 1.0)
        hr_f += detail * (sharpen_amount * edge_mask)
        del detail, edge_mask

    # 3. Strict local min/max anti-ringing clamp against smooth LINEAR neighborhood
    base = cv2.resize(lr_y_u8, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    kernel = np.ones((3, 3), np.uint8)
    lo = cv2.erode(base, kernel).astype(np.float32) - clamp_margin
    hi = cv2.dilate(base, kernel).astype(np.float32) + clamp_margin
    del base
    np.clip(hr_f, np.maximum(0.0, lo), np.minimum(255.0, hi), out=hr_f)
    del lo, hi
    return (hr_f + 0.5).astype(np.uint8)


def _upscale_tile_lanczos_ibp(
    tile_u8: np.ndarray,
    scale: int,
    iterations: int = 2,
    gain: float = 0.35,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Lightweight high-quality tile upscaler:
      - RGB tiles: YCrCb chroma-safe Lanczos4 + mild bilateral denoise +
        luminance-only IBP + edge-gated halo-free sharpening (preserves original colors).
      - Grayscale tiles: direct single-channel Lanczos4 + mild denoise + IBP + sharpening.
    """
    eff_params = dict(params) if params is not None else {
        "denoiseStrength": 0.0,
        "ibpIterations": iterations,
        "ibpGain": gain,
        "sharpenAmount": 0.30,
        "sharpenSigma": 0.85 if scale == 2 else 1.05,
        "edgeThreshold": 3.0,
        "clampMargin": 3.5 if scale == 2 else 4.0,
    }
    denoise_strength = float(eff_params.get("denoiseStrength", 0.0))

    if tile_u8.ndim == 2:
        y_src, _, _ = _apply_mild_denoise_y_and_chroma(tile_u8, None, None, denoise_strength)
        return _enhance_luma_plane_u8(y_src, scale, eff_params)

    h, w = tile_u8.shape[:2]
    target_w = w * scale
    target_h = h * scale

    ycrcb = cv2.cvtColor(tile_u8, cv2.COLOR_RGB2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    del ycrcb

    y_clean, cr_clean, cb_clean = _apply_mild_denoise_y_and_chroma(
        y_ch, cr_ch, cb_ch, denoise_strength
    )
    del y_ch, cr_ch, cb_ch

    y_hr = _enhance_luma_plane_u8(y_clean, scale, eff_params)
    del y_clean

    cr_hr = cv2.resize(cr_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    cb_hr = cv2.resize(cb_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    del cr_clean, cb_clean

    out_ycrcb = cv2.merge((y_hr, cr_hr, cb_hr))
    del y_hr, cr_hr, cb_hr
    out_rgb = cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB)
    del out_ycrcb
    return out_rgb


class LightweightUpscalerManager:
    """
    Zero-PyTorch, low-RAM CPU-only image upscaler.
    Maintains the same public API surface as the previous RealESRGANManager.
    """

    def __init__(self, config: UpscalerConfig | None = None):
        self.config = config or UpscalerConfig.from_env()
        self.device = "cpu"
        self.use_half = False
        self._infer_lock = threading.Lock()
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        cleanup_stale_temp_files(self.config.temp_dir, self.config.temp_max_age_sec)

    def _upscale_array_tiled(
        self,
        arr_u8: np.ndarray,
        scale: int,
        iterations: int,
        deadline: float,
        params: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, int]:
        h, w = arr_u8.shape[:2]
        out_h = h * scale
        out_w = w * scale
        tile_size = self.config.tile_size
        tile_pad = self.config.tile_pad

        # Direct single-pass for small/medium images (saves overlap work and copy overhead)
        if h <= tile_size and w <= tile_size:
            if time.monotonic() > deadline:
                raise UpscalerError(
                    "PROCESSING_TIMEOUT",
                    "Image upscaling exceeded the maximum processing timeout.",
                    status_code=504,
                    retryable=True,
                )
            return _upscale_tile_lanczos_ibp(arr_u8, scale, iterations=iterations, params=params), 1

        # Preallocate uint8 output directly (4x smaller than float32 accumulator!)
        out_shape = (out_h, out_w, arr_u8.shape[2]) if arr_u8.ndim == 3 else (out_h, out_w)
        out = np.empty(out_shape, dtype=np.uint8)

        step = max(64, tile_size)
        tile_count = 0
        for y0 in range(0, h, step):
            y1 = min(h, y0 + step)
            pad_top = min(tile_pad, y0)
            pad_bottom = min(tile_pad, h - y1)
            in_y0 = y0 - pad_top
            in_y1 = y1 + pad_bottom

            for x0 in range(0, w, step):
                if time.monotonic() > deadline:
                    del out
                    raise UpscalerError(
                        "PROCESSING_TIMEOUT",
                        "Image upscaling exceeded the maximum processing timeout.",
                        status_code=504,
                        retryable=True,
                    )
                x1 = min(w, x0 + step)
                pad_left = min(tile_pad, x0)
                pad_right = min(tile_pad, w - x1)
                in_x0 = x0 - pad_left
                in_x1 = x1 + pad_right

                tile = arr_u8[in_y0:in_y1, in_x0:in_x1]
                tile_out = _upscale_tile_lanczos_ibp(tile, scale, iterations=iterations, params=params)
                tile_count += 1

                crop_top = pad_top * scale
                crop_left = pad_left * scale
                crop_h = (y1 - y0) * scale
                crop_w = (x1 - x0) * scale
                out[y0 * scale : y1 * scale, x0 * scale : x1 * scale] = tile_out[
                    crop_top : crop_top + crop_h,
                    crop_left : crop_left + crop_w,
                ]
                del tile_out

        return out, tile_count

    def upscale_image(
        self,
        img: Image.Image,
        scale: int,
        timeout_sec: int | None = None,
        source_format: str | None = None,
    ) -> dict[str, Any]:
        if scale not in (2, 4):
            raise UpscalerError(
                "INVALID_UPSCALE_FACTOR",
                "Upscale factor must be 2 or 4.",
                status_code=400,
                retryable=False,
            )

        t0 = time.perf_counter()
        rss_before = get_process_rss_mb()
        icc_profile = img.info.get("icc_profile")
        orig_mode = img.mode
        detected_fmt = (source_format or img.format or "PNG").upper()
        if detected_fmt == "JPG":
            detected_fmt = "JPEG"

        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size

        if orig_w < 1 or orig_h < 1:
            raise UpscalerError("INVALID_IMAGE", "Image dimensions are invalid.", status_code=400)

        if orig_w > self.config.max_input_dim or orig_h > self.config.max_input_dim:
            raise UpscalerError(
                "IMAGE_TOO_LARGE",
                f"Input image ({orig_w}x{orig_h}) exceeds maximum allowed dimension ({self.config.max_input_dim}px).",
                status_code=400,
            )

        target_w = orig_w * scale
        target_h = orig_h * scale
        if target_w > self.config.max_output_dim or target_h > self.config.max_output_dim:
            hint = " Please try 2x upscale instead." if scale == 4 else " Please upload a smaller image."
            raise UpscalerError(
                "OUTPUT_TOO_LARGE",
                f"Requested {scale}x output ({target_w}x{target_h}) exceeds maximum allowed output dimension ({self.config.max_output_dim}px).{hint}",
                status_code=400,
            )

        resources = get_system_resources()
        if (
            self.config.min_available_ram_mb > 0
            and 0 < resources["availableRamMb"] < self.config.min_available_ram_mb
        ):
            raise UpscalerError(
                "INSUFFICIENT_MEMORY",
                "The server is temporarily low on memory. Please try again in a moment or upload a smaller image.",
                status_code=503,
                retryable=True,
            )

        is_grayscale = orig_mode in ("L", "LA", "I", "I;16", "1")
        has_alpha = orig_mode in ("RGBA", "LA", "PA") or (
            orig_mode == "P" and "transparency" in img.info
        )

        t_analysis = time.perf_counter()
        analysis = analyze_image(img, source_format=detected_fmt, has_alpha=has_alpha, is_grayscale=is_grayscale)
        analysis_ms = round((time.perf_counter() - t_analysis) * 1000, 1)

        # Adapt IBP iterations conservatively for very large outputs to keep CPU fast and RAM flat
        iterations = self.config.ibp_iterations
        if target_w * target_h > 20_000_000:
            iterations = min(iterations, 1)

        enhance_params = _plan_upscale_enhancement(
            analysis=analysis,
            scale=scale,
            base_ibp_iterations=iterations,
            is_grayscale=is_grayscale,
            auto_deblock_jpeg=self.config.auto_deblock_jpeg,
            detected_fmt=detected_fmt,
        )
        deblock_applied = enhance_params["deblockApplied"]

        alpha_np: np.ndarray | None = None
        if has_alpha:
            if is_grayscale:
                la_np = np.array(img if img.mode == "LA" else img.convert("LA"))
                work_np = la_np[:, :, 0].copy()
                alpha_np = la_np[:, :, 1].copy()
                del la_np
            else:
                rgba_np = np.array(img if img.mode == "RGBA" else img.convert("RGBA"))
                work_np = rgba_np[:, :, :3].copy()
                alpha_np = rgba_np[:, :, 3].copy()
                del rgba_np
        elif is_grayscale:
            work_np = np.array(img if img.mode == "L" else img.convert("L"))
        else:
            work_np = np.array(img if img.mode == "RGB" else img.convert("RGB"))

        effective_timeout = timeout_sec or self.config.timeout_sec
        deadline = time.monotonic() + effective_timeout

        with self._infer_lock:
            t_infer = time.perf_counter()
            try:
                out_np, tile_count = self._upscale_array_tiled(
                    work_np,
                    scale=scale,
                    iterations=iterations,
                    deadline=deadline,
                    params=enhance_params,
                )
            except MemoryError as exc:
                gc.collect()
                raise UpscalerError(
                    "INSUFFICIENT_MEMORY",
                    "Insufficient server memory to upscale this image. Please try 2x scale or a smaller image.",
                    status_code=503,
                    retryable=False,
                ) from exc
            finally:
                del work_np
            inference_ms = round((time.perf_counter() - t_infer) * 1000, 1)

        t_post = time.perf_counter()
        if out_np.shape[1] != target_w or out_np.shape[0] != target_h:
            out_np = cv2.resize(out_np, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        if has_alpha and alpha_np is not None:
            out_alpha = np.clip(
                cv2.resize(alpha_np, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4),
                0,
                255,
            ).astype(np.uint8)
            del alpha_np
            if is_grayscale:
                out_img = Image.fromarray(np.dstack((out_np, out_alpha)), mode="LA")
            else:
                out_img = Image.fromarray(np.dstack((out_np, out_alpha)), mode="RGBA")
            del out_alpha
        elif is_grayscale:
            out_img = Image.fromarray(out_np, mode="L")
        else:
            out_img = Image.fromarray(out_np, mode="RGB")
        del out_np
        postprocess_ms = round((time.perf_counter() - t_post) * 1000, 1)

        gc.collect()
        rss_after = get_process_rss_mb()
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "image": out_img,
            "iccProfile": icc_profile,
            "hasAlpha": has_alpha,
            "isGrayscale": is_grayscale,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": target_w, "height": target_h},
            "upscaleFactor": scale,
            "modelName": f"lanczos4-ibp-{scale}x",
            "engine": ENGINE_ID,
            "engineLabel": ENGINE_LABEL,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "fallbackReason": FALLBACK_REASON,
            "device": "cpu",
            "half": False,
            "tileSize": self.config.tile_size,
            "tilePad": self.config.tile_pad,
            "tileCount": tile_count,
            "ibpIterations": iterations,
            "deblockApplied": deblock_applied,
            "noiseReductionApplied": enhance_params["noiseReductionApplied"],
            "edgeSharpenApplied": enhance_params["edgeSharpenApplied"],
            "upscaleParams": enhance_params,
            "analysis": analysis,
            "resources": {
                **get_system_resources(),
                "rssBeforeMb": rss_before,
                "rssAfterMb": rss_after,
            },
            "timings": {
                "analysisMs": analysis_ms,
                "modelLoadMs": 0.0,
                "inferenceMs": inference_ms,
                "postprocessMs": postprocess_ms,
                "totalMs": duration_ms,
            },
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        resources = get_system_resources()
        low_ram = (
            self.config.min_available_ram_mb > 0
            and 0 < resources["availableRamMb"] < self.config.min_available_ram_mb
        )
        memory_warning = (
            f"Low available RAM: {resources['availableRamMb']} MB free (min {self.config.min_available_ram_mb} MB)."
            if low_ram
            else None
        )
        return {
            "ready": not low_ram,
            "engine": ENGINE_ID,
            "engineLabel": ENGINE_LABEL,
            "processingMethod": PROCESSING_METHOD,
            "isAIEnhanced": False,
            "fallbackReason": FALLBACK_REASON,
            "requiresExternalWeights": False,
            "device": "cpu",
            "runtime": "cpu-only",
            "cudaAvailable": False,
            "halfPrecision": False,
            "tileSize": self.config.tile_size,
            "tilePad": self.config.tile_pad,
            "ibpIterations": self.config.ibp_iterations,
            "maxInputDim": self.config.max_input_dim,
            "maxOutputDim": self.config.max_output_dim,
            "timeoutSec": self.config.timeout_sec,
            "loadedModels": [],
            "minAvailableRamMb": self.config.min_available_ram_mb,
            "memoryWarning": memory_warning,
            "resources": resources,
        }


# Backward-compatible class alias
RealESRGANManager = LightweightUpscalerManager
