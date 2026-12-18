"""
Official Real-ESRGAN (RRDBNet) inference engine for RePixel.

Implements the exact RRDBNet architecture matching xinntao/Real-ESRGAN checkpoints:
  - RealESRGAN_x2plus.pth (native 2x, includes pixel_unshuffle(2))
  - RealESRGAN_x4plus.pth (native 4x)

Avoids dependency on unmaintained basicsr/facexlib packages so it runs cleanly
on Python 3.10–3.13 with modern PyTorch & torchvision.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

logger = logging.getLogger("repixel.upscaler")

BASE_DIR = Path(__file__).resolve().parent

OFFICIAL_MODEL_URLS = {
    2: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    4: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}

OFFICIAL_MODEL_FILENAMES = {
    2: "RealESRGAN_x2plus.pth",
    4: "RealESRGAN_x4plus.pth",
}

OFFICIAL_MODEL_NAMES = {
    2: "RealESRGAN_x2plus",
    4: "RealESRGAN_x4plus",
}


class UpscalerError(Exception):
    """Structured error carrying an HTTP-safe code and message without internal paths."""

    def __init__(self, code: str, message: str, status_code: int = 500, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


def _pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    b, c, hh, hw = x.size()
    out_channel = c * (scale**2)
    if hh % scale != 0 or hw % scale != 0:
        raise ValueError(f"Input spatial dims ({hh}, {hw}) must be divisible by {scale}")
    h = hh // scale
    w = hw // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, out_channel, h, w)


class ResidualDenseBlock(nn.Module):
    """Official Real-ESRGAN / basicsr Residual Dense Block (RDB)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Exact RRDBNet matching xinntao/Real-ESRGAN x2plus and x4plus weights."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = _pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = _pixel_unshuffle(x, scale=4)
        else:
            feat = x

        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


@dataclass(frozen=True)
class UpscalerConfig:
    model_dir: Path
    x2_model_path: Path
    x4_model_path: Path
    device_pref: str
    tile_size_override: int | None
    tile_size: int
    tile_pad: int
    max_input_dim: int
    max_output_dim: int
    timeout_sec: int
    use_half_pref: str
    temp_dir: Path
    temp_max_age_sec: int
    max_loaded_models: int
    auto_deblock_jpeg: bool
    min_available_ram_mb: int

    @classmethod
    def from_env(cls) -> "UpscalerConfig":
        model_dir = Path(os.environ.get("REPIXEL_MODEL_DIR", str(BASE_DIR / "models"))).resolve()
        x2_path = Path(
            os.environ.get("REALESRGAN_X2_MODEL_PATH", str(model_dir / OFFICIAL_MODEL_FILENAMES[2]))
        ).resolve()
        x4_path = Path(
            os.environ.get("REALESRGAN_X4_MODEL_PATH", str(model_dir / OFFICIAL_MODEL_FILENAMES[4]))
        ).resolve()

        device_pref = os.environ.get("REPIXEL_DEVICE", "auto").strip().lower()
        if device_pref not in ("auto", "cuda", "cpu"):
            device_pref = "auto"

        raw_tile = os.environ.get("REPIXEL_TILE_SIZE", "").strip()
        tile_size_override = int(raw_tile) if raw_tile.isdigit() and int(raw_tile) >= 0 else None
        if tile_size_override is not None:
            tile_size = tile_size_override
        else:
            tile_size = 256 if torch.cuda.is_available() else 384

        tile_pad = max(0, min(64, int(os.environ.get("REPIXEL_TILE_PAD", "16"))))
        max_input_dim = max(64, int(os.environ.get("REPIXEL_MAX_INPUT_DIM", "4096")))
        max_output_dim = max(256, int(os.environ.get("REPIXEL_MAX_OUTPUT_DIM", "12000")))
        timeout_sec = max(10, int(os.environ.get("REPIXEL_PROCESSING_TIMEOUT_SEC", "300")))

        use_half_pref = os.environ.get("REPIXEL_USE_HALF", "auto").strip().lower()
        if use_half_pref not in ("auto", "true", "false"):
            use_half_pref = "auto"

        temp_dir = Path(os.environ.get("REPIXEL_TEMP_DIR", str(BASE_DIR / "tmp"))).resolve()
        temp_max_age_sec = max(60, int(os.environ.get("REPIXEL_TEMP_MAX_AGE_SEC", "1800")))

        raw_max_models = os.environ.get("REPIXEL_MAX_LOADED_MODELS", "auto").strip().lower()
        if raw_max_models.isdigit() and int(raw_max_models) in (1, 2):
            max_loaded_models = int(raw_max_models)
        else:
            res = get_system_resources()
            # On constrained CPU hosts (e.g., Render <= 2.5GB RAM), keep only 1 model resident
            if not res["cudaAvailable"] and 0 < res["totalRamMb"] < 2560:
                max_loaded_models = 1
            else:
                max_loaded_models = 2

        auto_deblock_jpeg = os.environ.get("REPIXEL_AUTO_DEBLOCK_JPEG", "true").strip().lower() != "false"
        min_available_ram_mb = max(0, int(os.environ.get("REPIXEL_MIN_AVAILABLE_RAM_MB", "350")))

        return cls(
            model_dir=model_dir,
            x2_model_path=x2_path,
            x4_model_path=x4_path,
            device_pref=device_pref,
            tile_size_override=tile_size_override,
            tile_size=tile_size,
            tile_pad=tile_pad,
            max_input_dim=max_input_dim,
            max_output_dim=max_output_dim,
            timeout_sec=timeout_sec,
            use_half_pref=use_half_pref,
            temp_dir=temp_dir,
            temp_max_age_sec=temp_max_age_sec,
            max_loaded_models=max_loaded_models,
            auto_deblock_jpeg=auto_deblock_jpeg,
            min_available_ram_mb=min_available_ram_mb,
        )

    def model_path_for(self, scale: int) -> Path:
        return self.x2_model_path if scale == 2 else self.x4_model_path


def get_system_resources() -> dict[str, Any]:
    """Stdlib-only CPU, RAM (cgroup-aware on Linux/Render), and CUDA VRAM detector."""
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

            # Respect container cgroup v2 memory limits (e.g., Render / Docker)
            cg_max = Path("/sys/fs/cgroup/memory.max")
            cg_cur = Path("/sys/fs/cgroup/memory.current")
            if cg_max.exists() and cg_cur.exists():
                raw_max = cg_max.read_text(encoding="utf-8").strip()
                if raw_max.isdigit():
                    limit_mb = int(raw_max) // (1024 * 1024)
                    used_mb = int(cg_cur.read_text(encoding="utf-8").strip()) // (1024 * 1024)
                    if 0 < limit_mb < (total_ram_mb or limit_mb + 1):
                        total_ram_mb = limit_mb
                        available_ram_mb = max(0, limit_mb - used_mb)
    except Exception:
        pass

    cuda_available = False
    gpu_total_mb = 0
    gpu_free_mb = 0
    gpu_name = None
    try:
        if torch.cuda.is_available():
            cuda_available = True
            free_b, total_b = torch.cuda.mem_get_info()
            # Include PyTorch's idle cached blocks so the caching allocator doesn't look "used"
            reclaimable_b = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
            gpu_free_mb = int(min(total_b, free_b + reclaimable_b) // (1024 * 1024))
            gpu_total_mb = int(total_b // (1024 * 1024))
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "cpuCount": cpu_count,
        "totalRamMb": total_ram_mb,
        "availableRamMb": available_ram_mb,
        "cudaAvailable": cuda_available,
        "gpuName": gpu_name,
        "gpuTotalVramMb": gpu_total_mb,
        "gpuFreeVramMb": gpu_free_mb,
        "maxConcurrentInferences": 1,
    }


def analyze_image(
    img: Image.Image,
    source_format: str = "PNG",
    has_alpha: bool = False,
    is_grayscale: bool = False,
) -> dict[str, Any]:
    """
    Lightweight pre-inference analysis (<2ms) on a <=256px proxy.
    Never invokes expensive AI models and never alters user scale choice.
    """
    orig_w, orig_h = img.size
    aspect_ratio = round(orig_w / max(1, orig_h), 3)
    megapixels = round((orig_w * orig_h) / 1_000_000.0, 3)

    # Downsample cheaply to <=256px max side for fast analysis
    max_side = max(orig_w, orig_h)
    if max_side > 256:
        scale_down = 256.0 / max_side
        pw = max(16, int(round(orig_w * scale_down)))
        ph = max(16, int(round(orig_h * scale_down)))
        proxy = img.convert("RGB").resize((pw, ph), Image.Resampling.BILINEAR)
    else:
        proxy = img.convert("RGB") if img.mode != "RGB" else img

    rgb = np.array(proxy, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Shannon entropy (visual complexity)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(1.0, float(hist.sum()))
    nonzero = prob[prob > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))

    # Sharpness via Laplacian variance
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(lap.var())

    # Noise estimate (robust median absolute deviation of Laplacian)
    noise_sigma = float(np.median(np.abs(lap)) * 0.6745)

    # Edge density (fraction of strong Sobel pixels)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    edge_density = float(np.mean(grad_mag > 65.0))

    # JPEG 8x8 blockiness estimate (ratio of 8px-grid diff vs interior diff)
    blockiness = 1.0
    h_g, w_g = gray.shape
    if h_g >= 24 and w_g >= 24:
        gf = gray.astype(np.float32)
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
        "entropy": round(entropy, 2),
        "sharpness": round(sharpness, 1),
        "noiseSigma": round(noise_sigma, 2),
        "edgeDensity": round(edge_density, 3),
        "blockinessScore": round(blockiness, 3),
    }


def select_adaptive_params(
    analysis: dict[str, Any],
    scale: int,
    resources: dict[str, Any],
    config: UpscalerConfig,
    device_type: str,
) -> dict[str, Any]:
    """
    Chooses safe adaptive tile size, overlap padding, and gentle JPEG deblock strength
    from live VRAM/RAM headroom and lightweight image analysis. Never alters scale.
    """
    if config.tile_size_override is not None:
        tile_size = config.tile_size_override
    elif device_type == "cuda":
        free_mb = int(resources.get("gpuFreeVramMb") or 0)
        total_mb = int(resources.get("gpuTotalVramMb") or 0)
        if scale == 2:
            if free_mb >= 2600:
                tile_size = 512
            elif free_mb >= 1600:
                tile_size = 384
            elif free_mb >= 900:
                tile_size = 256
            else:
                tile_size = 192
        else:
            # 4x RRDBNet activations are ~4x larger; keep 256 on <=6GB GPUs to avoid WDDM/VRAM thrashing
            if total_mb >= 7500 and free_mb >= 4500:
                tile_size = 384
            elif free_mb >= 1200:
                tile_size = 256
            else:
                tile_size = 192
    else:
        # Measured CPU activation footprint: 384x384 uses ~570 MB transient RAM per tile,
        # while 192x192 uses ~90 MB. Keep CPU tiles conservative to avoid container OOM kills.
        avail_mb = int(resources.get("availableRamMb") or 0)
        if avail_mb >= 4096:
            tile_size = 256
        elif avail_mb >= 2048:
            tile_size = 192
        else:
            tile_size = 128

    # Slightly increase overlap pad on high-edge-density / text images ONLY for large multi-tile runs
    w = int(analysis.get("width") or 0)
    h = int(analysis.get("height") or 0)
    tile_pad = config.tile_pad
    if tile_size >= 384 and max(w, h) > tile_size and analysis.get("edgeDensity", 0.0) >= 0.14:
        tile_pad = min(24, max(tile_pad, 20))

    # Very mild JPEG chroma/luma deblocking ONLY when actual 8x8 blocking artifacts are high
    # and image is not fine typography/graphics. Preserves clean photos untouched.
    deblock_strength = 0.0
    if (
        config.auto_deblock_jpeg
        and str(analysis.get("format", "")).upper() in ("JPEG", "JPG")
        and analysis.get("blockinessScore", 1.0) >= 1.18
        and analysis.get("edgeDensity", 0.0) < 0.22
    ):
        deblock_strength = min(0.28, (analysis["blockinessScore"] - 1.10) * 0.65)

    return {
        "tileSize": int(tile_size),
        "tilePad": int(tile_pad),
        "deblockStrength": round(float(deblock_strength), 3),
    }


def apply_gentle_jpeg_deblock(rgb_u8: np.ndarray, strength: float) -> np.ndarray:
    """Gentle chroma + mild luma bilateral pass only for blocky JPEG sources."""
    if strength <= 0.02:
        return rgb_u8
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    sigma_c = 10 + strength * 24
    cr_ch = cv2.bilateralFilter(cr_ch, 5, sigma_c, sigma_c)
    cb_ch = cv2.bilateralFilter(cb_ch, 5, sigma_c, sigma_c)
    sigma_y = 6 + strength * 14
    y_soft = cv2.bilateralFilter(y_ch, 5, sigma_y, sigma_y)
    y_out = cv2.addWeighted(y_soft, min(0.45, strength * 1.4), y_ch, 1.0 - min(0.45, strength * 1.4), 0)
    return cv2.cvtColor(cv2.merge((y_out, cr_ch, cb_ch)), cv2.COLOR_YCrCb2RGB)


def _resolve_device(pref: str) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise UpscalerError(
            "CUDA_UNAVAILABLE",
            "GPU acceleration (CUDA) was requested but is unavailable.",
            status_code=503,
            retryable=False,
        )
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_half(pref: str, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if pref == "false":
        return False
    return True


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


def _build_blend_window(h: int, w: int, pad: int) -> np.ndarray:
    """C1-smooth raised-cosine feather mask for seamless overlap blending across tiles."""
    if pad <= 0 or h <= 2 * pad or w <= 2 * pad:
        return np.ones((h, w, 1), dtype=np.float32)

    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    t = np.linspace(0.0, 1.0, pad, dtype=np.float32)
    ramp = 0.05 + 0.95 * 0.5 * (1.0 - np.cos(np.pi * t))
    wy[:pad] = ramp
    wy[-pad:] = ramp[::-1]
    wx[:pad] = ramp
    wx[-pad:] = ramp[::-1]
    return (wy[:, None] * wx[None, :])[:, :, None]


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        if "params_ema" in checkpoint and isinstance(checkpoint["params_ema"], dict):
            return checkpoint["params_ema"]
        if "params" in checkpoint and isinstance(checkpoint["params"], dict):
            return checkpoint["params"]
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
    return checkpoint


class RealESRGANManager:
    """
    Process-wide singleton manager for RealESRGAN_x2plus and RealESRGAN_x4plus.
    Loads each model weight file once and reuses the initialized network across jobs.
    """

    def __init__(self, config: UpscalerConfig | None = None):
        self.config = config or UpscalerConfig.from_env()
        self.device = _resolve_device(self.config.device_pref)
        self.use_half = _resolve_half(self.config.use_half_pref, self.device)
        self._models: OrderedDict[int, RRDBNet] = OrderedDict()
        self._blend_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        cleanup_stale_temp_files(self.config.temp_dir, self.config.temp_max_age_sec)

        # Tune CPU thread count cleanly to avoid oversubscription on small container hosts
        if self.device.type == "cpu":
            raw_threads = os.environ.get("REPIXEL_CPU_THREADS", "").strip()
            if raw_threads.isdigit() and int(raw_threads) >= 1:
                torch.set_num_threads(int(raw_threads))

    def _get_blend_window(self, h: int, w: int, pad: int) -> np.ndarray:
        key = (h, w, pad)
        cached = self._blend_cache.get(key)
        if cached is not None:
            return cached
        win = _build_blend_window(h, w, pad)
        if len(self._blend_cache) >= 16:
            self._blend_cache.clear()
        self._blend_cache[key] = win
        return win

    def _load_model_unlocked(self, scale: int) -> RRDBNet:
        if scale in self._models:
            self._models.move_to_end(scale)
            return self._models[scale]

        # On low-RAM CPU hosts, evict LRU model before loading the other scale
        while len(self._models) >= self.config.max_loaded_models:
            evicted_scale, evicted_model = self._models.popitem(last=False)
            del evicted_model
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.info("Evicted cached Real-ESRGAN model for memory headroom", extra={"scale": evicted_scale})

        weights_path = self.config.model_path_for(scale)
        if not weights_path.is_file():
            raise UpscalerError(
                "MODEL_WEIGHTS_MISSING",
                f"Upscaler model weights for {scale}x ({OFFICIAL_MODEL_NAMES[scale]}) are not installed on the AI service.",
                status_code=503,
                retryable=False,
            )

        t0 = time.perf_counter()
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=scale,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
        )

        try:
            checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(str(weights_path), map_location="cpu")

        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict, strict=True)
        del checkpoint, state_dict
        gc.collect()
        model.eval()
        model = model.to(self.device)
        if self.use_half:
            model = model.half()

        self._models[scale] = model
        load_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(
            "Loaded Real-ESRGAN model",
            extra={
                "model": OFFICIAL_MODEL_NAMES[scale],
                "scale": scale,
                "device": str(self.device),
                "half": self.use_half,
                "loadMs": load_ms,
                "loadedModels": list(self._models.keys()),
            },
        )
        return model

    def get_model(self, scale: int) -> RRDBNet:
        if scale not in (2, 4):
            raise UpscalerError(
                "INVALID_UPSCALE_FACTOR",
                "Upscale factor must be 2 or 4.",
                status_code=400,
                retryable=False,
            )
        if scale in self._models:
            return self._models[scale]
        with self._load_lock:
            return self._load_model_unlocked(scale)

    def _run_model_tensor(self, model: RRDBNet, rgb_u8: np.ndarray, scale: int) -> np.ndarray:
        """Runs a single RGB tile (H, W, 3) uint8 through RRDBNet with divisible-by-2 padding for x2."""
        h, w = rgb_u8.shape[:2]
        pad_h = 0
        pad_w = 0
        if scale == 2:
            # pixel_unshuffle(2) requires even spatial dims
            pad_h = h % 2
            pad_w = w % 2

        img_f = rgb_u8.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
        if pad_h or pad_w:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

        tensor = tensor.to(self.device, dtype=torch.float16 if self.use_half else torch.float32)

        with torch.inference_mode():
            out = model(tensor)
            out = out.squeeze(0).float().clamp(0.0, 1.0).cpu()

        if pad_h or pad_w:
            out = out[:, : h * scale, : w * scale]

        out_np = out.permute(1, 2, 0).numpy()
        del tensor, out
        return (out_np * 255.0 + 0.5).astype(np.uint8)

    def _infer_tiled(
        self,
        model: RRDBNet,
        rgb_u8: np.ndarray,
        scale: int,
        tile_size: int,
        tile_pad: int,
        deadline: float,
    ) -> tuple[np.ndarray, int]:
        h, w = rgb_u8.shape[:2]
        out_h = h * scale
        out_w = w * scale

        # Single-pass when tiling disabled or image fits within a single tile (zero accumulator RAM)
        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            if time.monotonic() > deadline:
                raise UpscalerError(
                    "PROCESSING_TIMEOUT",
                    "Image upscaling exceeded the maximum processing timeout.",
                    status_code=504,
                    retryable=True,
                )
            return self._run_model_tensor(model, rgb_u8, scale), 1

        output_acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

        step = max(32, tile_size - 2 * tile_pad if tile_pad > 0 else tile_size)
        ys = list(range(0, h, step))
        xs = list(range(0, w, step))

        # Ensure last tile hugs image edge cleanly without redundant tiny slivers
        if len(ys) > 1 and ys[-1] + tile_size > h:
            ys[-1] = max(0, h - tile_size)
        if len(xs) > 1 and xs[-1] + tile_size > w:
            xs[-1] = max(0, w - tile_size)

        seen_coords: set[tuple[int, int]] = set()
        tile_count = 0

        for y0 in ys:
            for x0 in xs:
                if (y0, x0) in seen_coords:
                    continue
                seen_coords.add((y0, x0))

                if time.monotonic() > deadline:
                    raise UpscalerError(
                        "PROCESSING_TIMEOUT",
                        "Image upscaling exceeded the maximum processing timeout.",
                        status_code=504,
                        retryable=True,
                    )

                y1 = min(h, y0 + tile_size)
                x1 = min(w, x0 + tile_size)

                pad_top = min(tile_pad, y0)
                pad_left = min(tile_pad, x0)
                pad_bottom = min(tile_pad, h - y1)
                pad_right = min(tile_pad, w - x1)

                in_y0 = y0 - pad_top
                in_x0 = x0 - pad_left
                in_y1 = y1 + pad_bottom
                in_x1 = x1 + pad_right

                tile = rgb_u8[in_y0:in_y1, in_x0:in_x1]
                tile_out = self._run_model_tensor(model, tile, scale)
                tile_count += 1

                crop_top = pad_top * scale
                crop_left = pad_left * scale
                crop_h = (y1 - y0) * scale
                crop_w = (x1 - x0) * scale
                valid = tile_out[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]

                feather = min(tile_pad * scale, crop_h // 4, crop_w // 4, 32)
                blend = self._get_blend_window(crop_h, crop_w, feather)
                oy0, ox0 = y0 * scale, x0 * scale
                output_acc[oy0 : oy0 + crop_h, ox0 : ox0 + crop_w] += valid.astype(np.float32) * blend
                weight_acc[oy0 : oy0 + crop_h, ox0 : ox0 + crop_w] += blend

        output_acc /= np.maximum(weight_acc, 1e-6)
        del weight_acc
        return np.clip(output_acc + 0.5, 0, 255).astype(np.uint8), tile_count

    def _infer_with_oom_recovery(
        self,
        model: RRDBNet,
        rgb_u8: np.ndarray,
        scale: int,
        timeout_sec: int,
        initial_tile_size: int | None = None,
        initial_tile_pad: int | None = None,
    ) -> tuple[np.ndarray, int, int]:
        tile_size = self.config.tile_size if initial_tile_size is None else initial_tile_size
        tile_pad = self.config.tile_pad if initial_tile_pad is None else initial_tile_pad
        deadline = time.monotonic() + timeout_sec

        while True:
            try:
                out, tile_count = self._infer_tiled(model, rgb_u8, scale, tile_size, tile_pad, deadline)
                return out, tile_size, tile_count
            except (RuntimeError, MemoryError) as exc:
                msg = str(exc).lower()
                is_oom = isinstance(exc, MemoryError) or "out of memory" in msg or ("cuda" in msg and "memory" in msg) or "not enough memory" in msg
                if not is_oom:
                    raise
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

                next_tile = 256 if tile_size <= 0 else tile_size // 2
                if next_tile < 64:
                    raise UpscalerError(
                        "CUDA_OUT_OF_MEMORY",
                        "Insufficient memory to upscale this image. Please try a smaller image or 2x scale.",
                        status_code=503,
                        retryable=True,
                    ) from exc

                logger.warning(
                    "Memory pressure during tiled inference; retrying with smaller tile size",
                    extra={"previousTileSize": tile_size, "nextTileSize": next_tile, "scale": scale},
                )
                tile_size = next_tile
                tile_pad = min(tile_pad, max(4, tile_size // 16))

    def _upscale_alpha(self, alpha_u8: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """
        Preserves crisp transparency edges while matching exact (target_w, target_h) dimensions.
        Uses Lanczos4 interpolation clamped cleanly to [0, 255] with no fringe halo.
        """
        return np.clip(
            cv2.resize(alpha_u8, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4),
            0,
            255,
        ).astype(np.uint8)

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
        icc_profile = img.info.get("icc_profile")
        orig_mode = img.mode
        detected_fmt = (source_format or img.format or "PNG").upper()
        if detected_fmt == "JPG":
            detected_fmt = "JPEG"

        # 1. Correct EXIF orientation so output matches true visual orientation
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
            raise UpscalerError(
                "OUTPUT_TOO_LARGE",
                f"Requested {scale}x output ({target_w}x{target_h}) exceeds maximum allowed output dimension ({self.config.max_output_dim}px).",
                status_code=400,
            )

        # 2. Separate alpha / grayscale modes cleanly without redundant conversions
        is_grayscale = orig_mode in ("L", "LA", "I", "I;16", "1")
        has_alpha = orig_mode in ("RGBA", "LA", "PA") or (
            orig_mode == "P" and "transparency" in img.info
        )

        # Lightweight smart image analysis + live resource detection
        t_analysis = time.perf_counter()
        analysis = analyze_image(img, source_format=detected_fmt, has_alpha=has_alpha, is_grayscale=is_grayscale)
        resources = get_system_resources()
        adaptive = select_adaptive_params(analysis, scale, resources, self.config, self.device.type)
        analysis_ms = round((time.perf_counter() - t_analysis) * 1000, 1)

        # Fail cleanly with HTTP 503 instead of triggering a Linux OOM SIGKILL / HTTP 502 restart
        if (
            self.device.type == "cpu"
            and self.config.min_available_ram_mb > 0
            and 0 < resources["availableRamMb"] < self.config.min_available_ram_mb
            and scale not in self._models
        ):
            logger.error(
                "Insufficient available RAM to load Real-ESRGAN model safely on CPU",
                extra={
                    "scale": scale,
                    "availableRamMb": resources["availableRamMb"],
                    "totalRamMb": resources["totalRamMb"],
                    "requiredMb": self.config.min_available_ram_mb,
                },
            )
            raise UpscalerError(
                "INSUFFICIENT_MEMORY",
                "The AI server does not have enough available RAM to run Real-ESRGAN safely on CPU. Upgrade the AI service instance to at least 2 GB RAM.",
                status_code=503,
                retryable=False,
            )

        alpha_np: np.ndarray | None = None
        if has_alpha:
            if is_grayscale:
                la = img if img.mode == "LA" else img.convert("LA")
                la_np = np.array(la)
                l_np = la_np[:, :, 0]
                alpha_np = la_np[:, :, 1]
                rgb_np = np.stack([l_np, l_np, l_np], axis=2)
            else:
                rgba = img if img.mode == "RGBA" else img.convert("RGBA")
                rgba_np = np.array(rgba)
                rgb_np = rgba_np[:, :, :3].copy()
                alpha_np = rgba_np[:, :, 3].copy()
                del rgba_np
        elif is_grayscale:
            l_np = np.array(img if img.mode == "L" else img.convert("L"))
            rgb_np = np.stack([l_np, l_np, l_np], axis=2)
        else:
            rgb_np = np.array(img if img.mode == "RGB" else img.convert("RGB"))

        if adaptive["deblockStrength"] > 0.02:
            rgb_np = apply_gentle_jpeg_deblock(rgb_np, adaptive["deblockStrength"])

        # 3. Acquire cached model once and run inference under worker lock
        effective_timeout = timeout_sec or self.config.timeout_sec
        model_load_ms = 0.0
        tile_count = 1
        with self._infer_lock:
            t_load = time.perf_counter()
            was_loaded = scale in self._models
            model = self.get_model(scale)
            if not was_loaded:
                model_load_ms = round((time.perf_counter() - t_load) * 1000, 1)

            t_infer = time.perf_counter()
            try:
                out_rgb, used_tile_size, tile_count = self._infer_with_oom_recovery(
                    model,
                    rgb_np,
                    scale,
                    effective_timeout,
                    initial_tile_size=adaptive["tileSize"],
                    initial_tile_pad=adaptive["tilePad"],
                )
            finally:
                del rgb_np
                # Run full GC only when memory pressure warrants it (large or multi-tile jobs)
                if tile_count > 1 or analysis["megapixels"] >= 1.0:
                    gc.collect()
                if self.device.type == "cuda":
                    try:
                        free_b, _ = torch.cuda.mem_get_info()
                        reclaimable_b = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
                        if (free_b + reclaimable_b) < 768 * 1024 * 1024:
                            torch.cuda.empty_cache()
                    except Exception:
                        torch.cuda.empty_cache()
            inference_ms = round((time.perf_counter() - t_infer) * 1000, 1)

        # 4. Reassemble original mode cleanly (exact dimensions, zero artificial color shift)
        t_post = time.perf_counter()
        if out_rgb.shape[1] != target_w or out_rgb.shape[0] != target_h:
            out_rgb = cv2.resize(out_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        if has_alpha and alpha_np is not None:
            out_alpha = self._upscale_alpha(alpha_np, target_w, target_h)
            if is_grayscale:
                gray = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY)
                out_img = Image.fromarray(np.dstack((gray, out_alpha)), mode="LA")
            else:
                out_img = Image.fromarray(np.dstack((out_rgb, out_alpha)), mode="RGBA")
        elif is_grayscale:
            # Average RGB channels symmetrically to stay true neutral grayscale
            gray = np.clip(np.mean(out_rgb.astype(np.float32), axis=2) + 0.5, 0, 255).astype(np.uint8)
            out_img = Image.fromarray(gray, mode="L")
        else:
            out_img = Image.fromarray(out_rgb, mode="RGB")
        postprocess_ms = round((time.perf_counter() - t_post) * 1000, 1)
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "image": out_img,
            "iccProfile": icc_profile,
            "hasAlpha": has_alpha,
            "isGrayscale": is_grayscale,
            "originalDimensions": {"width": orig_w, "height": orig_h},
            "enhancedDimensions": {"width": target_w, "height": target_h},
            "upscaleFactor": scale,
            "modelName": OFFICIAL_MODEL_NAMES[scale],
            "device": str(self.device),
            "half": self.use_half,
            "tileSize": used_tile_size,
            "tilePad": adaptive["tilePad"],
            "tileCount": tile_count,
            "deblockApplied": adaptive["deblockStrength"] > 0.02,
            "analysis": analysis,
            "resources": {
                "cpuCount": resources["cpuCount"],
                "availableRamMb": resources["availableRamMb"],
                "gpuFreeVramMb": resources["gpuFreeVramMb"],
                "gpuTotalVramMb": resources["gpuTotalVramMb"],
            },
            "timings": {
                "analysisMs": analysis_ms,
                "modelLoadMs": model_load_ms,
                "inferenceMs": inference_ms,
                "postprocessMs": postprocess_ms,
                "totalMs": duration_ms,
            },
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        resources = get_system_resources()
        x2_avail = self.config.x2_model_path.is_file()
        x4_avail = self.config.x4_model_path.is_file()
        low_ram = (
            self.device.type == "cpu"
            and 0 < resources["totalRamMb"] < 1536
        )
        memory_warning = (
            f"Host reports {resources['totalRamMb']} MB total RAM ({resources['availableRamMb']} MB free). Real-ESRGAN CPU inference requires at least 2 GB RAM to prevent OOM restarts (HTTP 502)."
            if low_ram
            else None
        )
        return {
            "ready": x2_avail and x4_avail and not (
                self.device.type == "cpu"
                and self.config.min_available_ram_mb > 0
                and 0 < resources["availableRamMb"] < self.config.min_available_ram_mb
                and len(self._models) == 0
            ),
            "device": str(self.device),
            "devicePreference": self.config.device_pref,
            "cudaAvailable": torch.cuda.is_available(),
            "halfPrecision": self.use_half,
            "tileSize": self.config.tile_size,
            "tileSizeMode": "fixed" if self.config.tile_size_override is not None else "adaptive",
            "tilePad": self.config.tile_pad,
            "maxInputDim": self.config.max_input_dim,
            "maxOutputDim": self.config.max_output_dim,
            "timeoutSec": self.config.timeout_sec,
            "maxLoadedModels": self.config.max_loaded_models,
            "loadedModels": list(self._models.keys()),
            "minAvailableRamMb": self.config.min_available_ram_mb,
            "memoryWarning": memory_warning,
            "resources": resources,
            "models": {
                "x2": {
                    "name": OFFICIAL_MODEL_NAMES[2],
                    "available": x2_avail,
                    "loaded": 2 in self._models,
                },
                "x4": {
                    "name": OFFICIAL_MODEL_NAMES[4],
                    "available": x4_avail,
                    "loaded": 4 in self._models,
                },
            },
        }
