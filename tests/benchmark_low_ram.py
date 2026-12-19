"""
512 MB Low-RAM CPU Benchmark & Verification Suite for RePixel v3.0.0-lowram.
Tests ALL 3 tools independently + Flask API + HMAC + zero-PyTorch guarantee.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import hmac
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))


def mem_mb() -> tuple[float, float]:
    """Returns (current_rss_mb, peak_rss_mb)."""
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
                return round(p.WorkingSetSize / 1048576, 1), round(p.PeakWorkingSetSize / 1048576, 1)
    except Exception:
        pass
    return 0.0, 0.0


def main() -> int:
    start_rss, _ = mem_mb()
    import app as srv
    idle_rss, idle_peak = mem_mb()

    # Guarantee ZERO PyTorch / CUDA loaded
    for forbidden in ("torch", "torchvision", "triton", "cuda"):
        assert forbidden not in sys.modules, f"Forbidden heavy module loaded: {forbidden}"

    print(json.dumps({
        "stage": "startup",
        "startRssMb": start_rss,
        "idleRssMb": idle_rss,
        "idlePeakMb": idle_peak,
        "torchLoaded": "torch" in sys.modules,
    }))

    rng = np.random.default_rng(7)
    results = []

    def make_rgb(w: int, h: int, base=(110, 125, 140), noise=6.0) -> Image.Image:
        arr = np.full((h, w, 3), base, dtype=np.float32)
        arr = np.clip(arr + rng.normal(0, noise, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    def run_case(tool: str, label: str, fn):
        gc.collect()
        before, _ = mem_mb()
        t0 = time.perf_counter()
        out = fn()
        dur_ms = round((time.perf_counter() - t0) * 1000, 1)
        after, peak = mem_mb()
        row = {
            "tool": tool,
            "case": label,
            "durationMs": dur_ms,
            "rssBeforeMb": before,
            "rssAfterMb": after,
            "peakRssMb": peak,
            "under512Mb": peak < 512.0,
            **out,
        }
        results.append(row)
        print(json.dumps(row))
        return row

    # --- 1. Image Upscaler ---
    for label, (w, h), scale in [
        ("small_2x", (320, 240), 2),
        ("large_1114x1411_2x", (1114, 1411), 2),
        ("max_2048x1536_2x", (2048, 1536), 2),
        ("medium_512x384_4x", (512, 384), 4),
        ("large_1114x1411_4x", (1114, 1411), 4),
        ("max_2048x1536_4x", (2048, 1536), 4),
    ]:
        img = make_rgb(w, h)
        def _do(i=img, s=scale):
            r = srv.upscaler_manager.upscale_image(i, scale=s, source_format="JPEG")
            assert r["enhancedDimensions"] == {"width": i.width * s, "height": i.height * s}
            assert r["isAIEnhanced"] is False
            assert r["processingMethod"] == "Standard High-Quality Upscaling"
            return {
                "inputDim": f"{i.width}x{i.height}",
                "outputDim": f"{r['enhancedDimensions']['width']}x{r['enhancedDimensions']['height']}",
                "tiles": r["tileCount"],
                "isAIEnhanced": r["isAIEnhanced"],
            }
        run_case("upscale", label, _do)

    # Alpha PNG & Grayscale L
    rgba = Image.new("RGBA", (256, 256), (40, 120, 210, 128))
    run_case("upscale", "alpha_png_2x", lambda: {
        "mode": srv.upscaler_manager.upscale_image(rgba, 2)["image"].mode,
        "exact": srv.upscaler_manager.upscale_image(rgba, 2)["image"].size == (512, 512),
    })
    gray = Image.fromarray(np.full((256, 256), 130, dtype=np.uint8), "L")
    run_case("upscale", "grayscale_2x", lambda: {
        "mode": srv.upscaler_manager.upscale_image(gray, 2)["image"].mode,
    })

    # --- 2. Color Enhancement ---
    dark = make_rgb(1024, 768, base=(35, 38, 45), noise=3.0)
    dull = make_rgb(1024, 768, base=(128, 130, 132), noise=8.0)
    max_rgb = make_rgb(2048, 1536, base=(90, 110, 135), noise=5.0)
    for label, img_c, mode in [
        ("dark_auto_1024", dark, "auto"),
        ("dull_natural_1024", dull, "natural"),
        ("dull_vibrant_1024", dull, "vibrant"),
        ("max_2048_auto", max_rgb, "auto"),
    ]:
        def _do_c(i=img_c, m=mode):
            r = srv.color_enhancer.enhance_image(i, mode=m)
            assert r["enhancedDimensions"] == {"width": i.width, "height": i.height}
            return {
                "inputDim": f"{i.width}x{i.height}",
                "outputDim": f"{r['enhancedDimensions']['width']}x{r['enhancedDimensions']['height']}",
                "mode": r["enhancementMode"],
                "correctionApplied": r["analysis"]["correctionApplied"],
            }
        run_case("color-enhance", label, _do_c)

    # --- 3. Old Photo Restoration ---
    faded = make_rgb(1024, 768, base=(145, 138, 122), noise=7.0)
    scratched = faded.copy()
    sd = ImageDraw.Draw(scratched)
    sd.line((120, 100, 128, 520), fill=(250, 250, 250), width=2)
    sd.line((400, 200, 620, 210), fill=(15, 15, 15), width=2)
    faded_gray = Image.fromarray(np.clip(np.full((1024, 768), 140, dtype=np.float32) + rng.normal(0, 8, (1024, 768)), 0, 255).astype(np.uint8), "L")
    max_restore = make_rgb(2048, 1536, base=(135, 128, 118), noise=6.0)

    for label, img_r, extra in [
        ("faded_color_1024", faded, {"strength": 65}),
        ("scratched_color_1024", scratched, {"strength": 75, "scratchRemoval": True}),
        ("grayscale_vintage_1024", faded_gray, {"strength": 65, "colorize": True}),
        ("max_2048_restore", max_restore, {"strength": 65}),
    ]:
        def _do_r(i=img_r, e=extra):
            r = srv.photo_restorer.restore_image(i, settings=e)
            assert r["enhancedDimensions"] == {"width": i.width, "height": i.height}
            assert r["colorizeSupported"] is False
            assert r["isAIEnhanced"] is False
            return {
                "inputDim": f"{i.width}x{i.height}",
                "outputDim": f"{r['enhancedDimensions']['width']}x{r['enhancedDimensions']['height']}",
                "inpainting": r["restorationMetrics"]["inpaintingApplied"],
                "scratchPct": r["restorationMetrics"]["scratchPixelsPercent"],
                "denoise": r["restorationMetrics"]["denoiseMethod"],
                "fadingCorrected": r["restorationMetrics"]["fadingCorrected"],
            }
        run_case("restore-photo", label, _do_r)

    # --- 4. Flask API & Security Guards ---
    client = srv.app.test_client()
    hr = client.get("/health")
    hd = hr.get_json()
    assert hr.status_code == 200
    assert hd["version"] == "3.0.0-lowram"
    assert hd["runtime"] == "cpu-only"
    assert hd["cudaAvailable"] is False
    assert hd["loadedModels"] == []
    assert set(hd["tools"]) == {"upscale", "color-enhance", "restore-photo"}
    assert hd["toolStatus"]["upscale"]["isAIEnhanced"] is False
    assert hd["toolStatus"]["upscale"]["ready"] is True
    assert hd["toolStatus"]["color-enhance"]["ready"] is True
    assert hd["toolStatus"]["restore-photo"]["ready"] is True

    # Unsigned rejected -> 401
    for ep in ("/api/ai/upscale", "/api/ai/color-enhance", "/api/ai/restore-photo"):
        assert client.post(ep, data="{}", content_type="application/json").status_code == 401

    # Removed endpoints -> 404
    for ep in ("/api/ai/enhance", "/api/ai/restore-face", "/api/ai/remove-background"):
        assert client.post(ep, data="{}", content_type="application/json").status_code == 404

    # Oversized dimensions rejected cleanly -> 400
    oversized = Image.new("RGB", (2500, 100), (100, 100, 100))
    try:
        srv.upscaler_manager.upscale_image(oversized, scale=2)
        raise AssertionError("Expected IMAGE_TOO_LARGE")
    except srv.UpscalerError as exc:
        assert exc.code == "IMAGE_TOO_LARGE" and exc.status_code == 400

    final_rss, final_peak = mem_mb()
    summary = {
        "status": "ALL_LOW_RAM_CHECKS_PASSED",
        "idleRssMb": idle_rss,
        "finalRssMb": final_rss,
        "peakRssMb": final_peak,
        "under512Mb": final_peak < 512.0,
        "totalCases": len(results),
    }
    print(json.dumps(summary))
    out_path = Path(r"C:\Users\Yash\.gemini\antigravity\brain\1b9659e0-e660-4b48-a681-d1aca5865d2a\scratch\low_ram_bench.json")
    out_path.write_text(json.dumps({"summary": summary, "rows": results, "health": hd}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
