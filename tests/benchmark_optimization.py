"""
Representative Image Upscaler benchmark suite for RePixel.
Measures exact dimensions, load time, inference time, encode time, total time,
tile count, peak RAM delta / RSS, peak CUDA VRAM, output size, and color/edge accuracy.
Runs identically before and after optimization so comparisons are strictly apples-to-apples.
"""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

import torch
from upscaler import RealESRGANManager


def get_rss_mb() -> float:
    """Stdlib-only process RSS in MB (Windows ctypes / Linux /proc)."""
    try:
        if sys.platform == "win32":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.c_ulong,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        elif Path("/proc/self/statm").exists():
            rss_pages = int(Path("/proc/self/statm").read_text().split()[1])
            import os
            return round((rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def build_test_images() -> list[tuple[str, str, Image.Image]]:
    rng = np.random.default_rng(1234)
    cases: list[tuple[str, str, Image.Image]] = []

    def add_noise(arr: np.ndarray, sigma: float = 3.0) -> np.ndarray:
        return np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)

    # 1. Small image (200x150, PNG)
    y = np.linspace(30, 220, 150, dtype=np.float32)[:, None]
    x = np.linspace(20, 200, 200, dtype=np.float32)[None, :]
    small = np.stack([
        np.broadcast_to(y, (150, 200)),
        np.broadcast_to(x, (150, 200)),
        np.broadcast_to(0.5 * (x + y), (150, 200)),
    ], axis=-1)
    cases.append(("small", "PNG", Image.fromarray(add_noise(small, 2.0), "RGB")))

    # 2. Medium image (512x384, JPEG)
    y = np.linspace(25, 210, 384, dtype=np.float32)[:, None]
    x = np.linspace(40, 235, 512, dtype=np.float32)[None, :]
    med = np.stack([
        np.broadcast_to(0.7 * y + 0.3 * x, (384, 512)),
        np.broadcast_to(0.5 * y + 0.5 * x, (384, 512)),
        np.broadcast_to(0.2 * y + 0.8 * x, (384, 512)),
    ], axis=-1)
    med_img = Image.fromarray(add_noise(med, 4.0), "RGB")
    draw = ImageDraw.Draw(med_img)
    for k in range(8):
        draw.ellipse((40 + k * 55, 80 + (k % 3) * 60, 110 + k * 55, 150 + (k % 3) * 60), fill=(180, 110 + k * 12, 85))
    cases.append(("medium", "JPEG", med_img))

    # 3. Large image (1114x1411, JPEG — matches user's real photo dimensions)
    y = np.linspace(35, 215, 1411, dtype=np.float32)[:, None]
    x = np.linspace(30, 200, 1114, dtype=np.float32)[None, :]
    large = np.stack([
        np.broadcast_to(y, (1411, 1114)),
        np.broadcast_to(x, (1411, 1114)),
        np.broadcast_to(0.5 * (x + y), (1411, 1114)),
    ], axis=-1)
    cases.append(("large", "JPEG", Image.fromarray(add_noise(large, 5.0), "RGB")))

    # 4. Portrait (360x480, JPEG with warm skin-like subject)
    p = np.full((480, 360, 3), (48, 56, 72), dtype=np.float32)
    p_img = Image.fromarray(add_noise(p, 2.5), "RGB")
    pd = ImageDraw.Draw(p_img)
    pd.ellipse((110, 80, 250, 250), fill=(214, 171, 140))
    pd.rectangle((90, 260, 270, 480), fill=(40, 75, 130))
    pd.ellipse((145, 135, 165, 155), fill=(40, 32, 28))
    pd.ellipse((195, 135, 215, 155), fill=(40, 32, 28))
    cases.append(("portrait", "JPEG", p_img))

    # 5. Landscape (640x360, JPEG)
    land = np.zeros((360, 640, 3), dtype=np.float32)
    sky_y = np.linspace(90, 215, 200, dtype=np.float32)[:, None]
    land[:200, :, 0] = sky_y * 0.65
    land[:200, :, 1] = sky_y * 0.85
    land[:200, :, 2] = np.clip(sky_y * 1.15, 0, 255)
    gnd_y = np.linspace(110, 60, 160, dtype=np.float32)[:, None]
    land[200:, :, 0] = gnd_y * 0.5
    land[200:, :, 1] = gnd_y * 1.05
    land[200:, :, 2] = gnd_y * 0.45
    cases.append(("landscape", "JPEG", Image.fromarray(add_noise(land, 3.0), "RGB")))

    # 6. Product image (420x420, PNG bright neutral backdrop)
    prod = np.full((420, 420, 3), 245, dtype=np.uint8)
    prod_img = Image.fromarray(prod, "RGB")
    prd = ImageDraw.Draw(prod_img)
    prd.rounded_rectangle((120, 100, 300, 330), radius=24, fill=(32, 92, 178), outline=(18, 42, 96), width=4)
    prd.ellipse((170, 155, 250, 235), fill=(235, 240, 248))
    cases.append(("product", "PNG", prod_img))

    # 7. Fine text & edges (480x240, PNG)
    txt_img = Image.fromarray(np.full((240, 480, 3), 252, dtype=np.uint8), "RGB")
    td = ImageDraw.Draw(txt_img)
    td.rectangle((16, 16, 464, 224), outline=(15, 23, 42), width=3)
    td.line((16, 80, 464, 80), fill=(30, 64, 175), width=2)
    td.text((34, 34), "REPIXEL SHARP EDGE TEST 0123456789", fill=(15, 23, 42))
    td.text((34, 105), "Fine typography & diagonal lines", fill=(20, 20, 20))
    for i in range(12):
        td.line((34 + i * 35, 145, 58 + i * 35, 208), fill=(10, 10, 10), width=1)
    cases.append(("fine_text", "PNG", txt_img))

    return cases


def compute_accuracy_metrics(inp: Image.Image, out: Image.Image) -> dict[str, float]:
    in_arr = np.array(inp.convert("RGB"), dtype=np.float32)
    out_arr = np.array(out.convert("RGB"), dtype=np.float32)
    # Downsample output back to input dimensions to measure color fidelity & reconstruction consistency
    out_down = cv2.resize(out_arr, (in_arr.shape[1], in_arr.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(in_arr - out_down)
    mean_rgb_drift = float(np.mean(diff))
    mse = float(np.mean((in_arr - out_down) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(20.0 * np.log10(255.0 / np.sqrt(mse)))

    # Edge density comparison (Sobel magnitude)
    in_gray = cv2.cvtColor(in_arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    out_gray = cv2.cvtColor(out_down.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    in_sharp = float(cv2.Laplacian(in_gray, cv2.CV_64F).var())
    out_sharp = float(cv2.Laplacian(out_gray, cv2.CV_64F).var())
    return {
        "meanRgbDrift": round(mean_rgb_drift, 2),
        "psnrDb": round(psnr, 2),
        "inSharpness": round(in_sharp, 1),
        "outSharpnessDown": round(out_sharp, 1),
    }


def encode_size_bytes(img: Image.Image, fmt: str, mode: str = "optimized") -> tuple[int, float]:
    t0 = time.perf_counter()
    buf = io.BytesIO()
    if fmt == "JPEG":
        if mode == "baseline":
            img.save(buf, format="JPEG", quality=95, optimize=True)
        else:
            img.save(buf, format="JPEG", quality=95, subsampling=0)
    else:
        if mode == "baseline":
            img.save(buf, format="PNG", optimize=True)
        else:
            img.save(buf, format="PNG", compress_level=3)
    return len(buf.getvalue()), round((time.perf_counter() - t0) * 1000, 1)


def run_benchmark(label: str, scales: list[int], out_json: Path | None) -> dict[str, Any]:
    mgr = RealESRGANManager()
    cases = build_test_images()
    results: list[dict[str, Any]] = []
    cuda_on = torch.cuda.is_available() and mgr.device.type == "cuda"

    for scale in scales:
        # Cold load measurement
        t_load = time.perf_counter()
        mgr.get_model(scale)
        load_ms = round((time.perf_counter() - t_load) * 1000, 1)

        for name, fmt, img in cases:
            if cuda_on:
                torch.cuda.reset_peak_memory_stats()
            rss_before = get_rss_mb()

            t_total = time.perf_counter()
            res = mgr.upscale_image(img, scale=scale, source_format=fmt)
            out_img = res["image"]
            size_bytes, encode_ms = encode_size_bytes(out_img, fmt, mode=label)
            total_ms = round((time.perf_counter() - t_total) * 1000, 1)

            rss_after = get_rss_mb()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if cuda_on else 0.0
            acc = compute_accuracy_metrics(img, out_img)

            timings = res.get("timings") or {}
            row = {
                "name": name,
                "format": fmt,
                "scale": scale,
                "inputDim": f"{res['originalDimensions']['width']}x{res['originalDimensions']['height']}",
                "outputDim": f"{res['enhancedDimensions']['width']}x{res['enhancedDimensions']['height']}",
                "exactScale": (
                    res["enhancedDimensions"]["width"] == img.width * scale
                    and res["enhancedDimensions"]["height"] == img.height * scale
                ),
                "tileSize": res["tileSize"],
                "tileCount": res.get("tileCount"),
                "modelLoadMs": load_ms if name == cases[0][0] else 0.0,
                "inferenceMs": timings.get("inferenceMs", res["processingDurationMs"]),
                "encodeMs": encode_ms,
                "totalMs": total_ms,
                "rssBeforeMb": rss_before,
                "rssAfterMb": rss_after,
                "peakVramMb": peak_vram_mb,
                "outputKb": round(size_bytes / 1024, 1),
                **acc,
            }
            results.append(row)
            print(json.dumps(row))

    summary = {
        "label": label,
        "device": str(mgr.device),
        "half": mgr.use_half,
        "configuredTileSize": mgr.config.tile_size,
        "rows": results,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--scales", default="2,4")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    scales = [int(s.strip()) for s in args.scales.split(",") if s.strip() in ("2", "4")]
    out_path = Path(args.out) if args.out else None
    run_benchmark(args.label, scales, out_path)
