"""
Official Real-ESRGAN (RRDBNet) inference engine for RePixel.

Implements the exact RRDBNet architecture matching xinntao/Real-ESRGAN checkpoints:
  - RealESRGAN_x2plus.pth (native 2x, includes pixel_unshuffle(2))
  - RealESRGAN_x4plus.pth (native 4x)

Avoids dependency on unmaintained basicsr/facexlib packages so it runs cleanly
on Python 3.10–3.13 with modern PyTorch & torchvision.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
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
    tile_size: int
    tile_pad: int
    max_input_dim: int
    max_output_dim: int
    timeout_sec: int
    use_half_pref: str
    temp_dir: Path
    temp_max_age_sec: int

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
        if raw_tile.isdigit():
            tile_size = int(raw_tile)
        else:
            # Smart default: 256 on <=5GB VRAM GPUs, 384 on CPU to minimize redundant overlap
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

        return cls(
            model_dir=model_dir,
            x2_model_path=x2_path,
            x4_model_path=x4_path,
            device_pref=device_pref,
            tile_size=tile_size,
            tile_pad=tile_pad,
            max_input_dim=max_input_dim,
            max_output_dim=max_output_dim,
            timeout_sec=timeout_sec,
            use_half_pref=use_half_pref,
            temp_dir=temp_dir,
            temp_max_age_sec=temp_max_age_sec,
        )

    def model_path_for(self, scale: int) -> Path:
        return self.x2_model_path if scale == 2 else self.x4_model_path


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
    """Raised cosine/linear feather mask for seamless overlap blending across tiles."""
    if pad <= 0 or h <= 2 * pad or w <= 2 * pad:
        return np.ones((h, w, 1), dtype=np.float32)

    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, pad, dtype=np.float32)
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
        self._models: dict[int, RRDBNet] = {}
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        cleanup_stale_temp_files(self.config.temp_dir, self.config.temp_max_age_sec)

    def _load_model_unlocked(self, scale: int) -> RRDBNet:
        if scale in self._models:
            return self._models[scale]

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
    ) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        out_h = h * scale
        out_w = w * scale

        # Single-pass when tiling disabled or image fits within a single tile
        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            if time.monotonic() > deadline:
                raise UpscalerError(
                    "PROCESSING_TIMEOUT",
                    "Image upscaling exceeded the maximum processing timeout.",
                    status_code=504,
                    retryable=True,
                )
            return self._run_model_tensor(model, rgb_u8, scale)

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

                crop_top = pad_top * scale
                crop_left = pad_left * scale
                crop_h = (y1 - y0) * scale
                crop_w = (x1 - x0) * scale
                valid = tile_out[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]

                blend = _build_blend_window(crop_h, crop_w, min(tile_pad * scale, 16))
                oy0, ox0 = y0 * scale, x0 * scale
                output_acc[oy0 : oy0 + crop_h, ox0 : ox0 + crop_w] += valid.astype(np.float32) * blend
                weight_acc[oy0 : oy0 + crop_h, ox0 : ox0 + crop_w] += blend

        result = output_acc / np.maximum(weight_acc, 1e-6)
        return np.clip(result + 0.5, 0, 255).astype(np.uint8)

    def _infer_with_oom_recovery(
        self,
        model: RRDBNet,
        rgb_u8: np.ndarray,
        scale: int,
        timeout_sec: int,
    ) -> tuple[np.ndarray, int]:
        tile_size = self.config.tile_size
        tile_pad = self.config.tile_pad
        deadline = time.monotonic() + timeout_sec

        while True:
            try:
                out = self._infer_tiled(model, rgb_u8, scale, tile_size, tile_pad, deadline)
                return out, tile_size
            except RuntimeError as exc:
                msg = str(exc).lower()
                is_oom = "out of memory" in msg or "cuda" in msg and "memory" in msg
                if not is_oom:
                    raise
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

                next_tile = 256 if tile_size <= 0 else tile_size // 2
                if next_tile < 64:
                    raise UpscalerError(
                        "CUDA_OUT_OF_MEMORY",
                        "Insufficient GPU memory to upscale this image. Please try a smaller image or 2x scale.",
                        status_code=503,
                        retryable=True,
                    ) from exc

                logger.warning(
                    "OOM during tiled inference; retrying with smaller tile size",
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

        # 2. Separate alpha / grayscale modes cleanly without color shift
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
                rgba = img.convert("RGBA")
                rgba_np = np.array(rgba)
                rgb_np = rgba_np[:, :, :3]
                alpha_np = rgba_np[:, :, 3]
        elif is_grayscale:
            l_np = np.array(img.convert("L"))
            rgb_np = np.stack([l_np, l_np, l_np], axis=2)
        else:
            rgb_np = np.array(img.convert("RGB"))

        # 3. Acquire cached model once and run inference under worker lock to prevent GPU contention
        effective_timeout = timeout_sec or self.config.timeout_sec
        with self._infer_lock:
            model = self.get_model(scale)
            try:
                out_rgb, used_tile_size = self._infer_with_oom_recovery(
                    model, rgb_np, scale, effective_timeout
                )
            finally:
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        # Verify exact output dimensions
        if out_rgb.shape[1] != target_w or out_rgb.shape[0] != target_h:
            out_rgb = cv2.resize(out_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        # 4. Reassemble original mode cleanly (zero artificial color shift or sharpening)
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
            "processingDurationMs": duration_ms,
        }

    def health_status(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "devicePreference": self.config.device_pref,
            "cudaAvailable": torch.cuda.is_available(),
            "halfPrecision": self.use_half,
            "tileSize": self.config.tile_size,
            "tilePad": self.config.tile_pad,
            "maxInputDim": self.config.max_input_dim,
            "maxOutputDim": self.config.max_output_dim,
            "timeoutSec": self.config.timeout_sec,
            "models": {
                "x2": {
                    "name": OFFICIAL_MODEL_NAMES[2],
                    "available": self.config.x2_model_path.is_file(),
                    "loaded": 2 in self._models,
                },
                "x4": {
                    "name": OFFICIAL_MODEL_NAMES[4],
                    "available": self.config.x4_model_path.is_file(),
                    "loaded": 4 in self._models,
                },
            },
        }
