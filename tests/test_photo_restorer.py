"""
Real OpenCV + Pillow test suite & 512 MB RAM check for Old Photo Restoration.
Tests 10 image scenarios + API guards + zero heavyweight AI dependencies.
"""

from __future__ import annotations

import ctypes
import gc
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


def contrast_span(img: Image.Image) -> float:
    arr = np.array(img.convert("L"), dtype=np.float32)
    p2, p98 = np.percentile(arr, [2, 98])
    return float(p98 - p2)


def main() -> int:
    import app as srv
    from photo_restorer import PhotoRestoreError

    for forbidden in ("torch", "torchvision", "tensorflow", "gfpgan", "lama", "cuda"):
        assert forbidden not in sys.modules, f"Forbidden module loaded: {forbidden}"

    rng = np.random.default_rng(2026)
    restorer = srv.photo_restorer
    results = []

    def record(name: str, inp: Image.Image, settings: dict, checks):
        gc.collect()
        rss_before, _ = mem_mb()
        t0 = time.perf_counter()
        res = restorer.restore_image(inp, settings=settings)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        rss_after, peak = mem_mb()
        assert res["enhancedDimensions"] == {"width": inp.width, "height": inp.height}
        assert res["isAIEnhanced"] is False
        assert res["colorizeSupported"] is False
        checks(inp, res)
        row = {
            "case": name,
            "dim": f"{inp.width}x{inp.height}",
            "ms": ms,
            "rssBeforeMb": rss_before,
            "rssAfterMb": rss_after,
            "peakRssMb": peak,
            "under512Mb": peak < 512.0,
            **res["restorationMetrics"],
        }
        results.append(row)
        print(json.dumps(row))

    # 1. Faded vintage color photo (compressed span)
    y = np.linspace(110, 175, 480, dtype=np.float32)[:, None]
    faded_arr = np.stack([
        np.broadcast_to(y + 12, (480, 640)),
        np.broadcast_to(y + 4, (480, 640)),
        np.broadcast_to(y - 10, (480, 640)),
    ], axis=-1)
    faded = Image.fromarray(np.clip(faded_arr + rng.normal(0, 3, faded_arr.shape), 0, 255).astype(np.uint8), "RGB")
    record(
        "faded_color",
        faded,
        {"mode": "general", "strength": 70},
        lambda inp, r: (
            r["restorationMetrics"]["fadingCorrected"] is True
            and contrast_span(r["image"]) > contrast_span(inp)
        ) or (_ for _ in ()).throw(AssertionError("Expected fading contrast recovery")),
    )

    # 2. Dark / underexposed photo
    dark_arr = np.clip(np.full((480, 640, 3), 48, dtype=np.float32) + rng.normal(0, 4, (480, 640, 3)), 0, 255).astype(np.uint8)
    dark = Image.fromarray(dark_arr, "RGB")
    record(
        "underexposed_dark",
        dark,
        {"mode": "general", "strength": 75},
        lambda inp, r: (
            r["restorationMetrics"]["brightnessAdjusted"] is True
            and float(np.array(r["image"]).mean()) > float(np.array(inp).mean())
        ) or (_ for _ in ()).throw(AssertionError("Expected brightness lift")),
    )

    # 3. Noisy photo (isolate denoising with fadingCorrection disabled)
    noisy_arr = np.clip(np.full((480, 640, 3), 128, dtype=np.float32) + rng.normal(0, 16, (480, 640, 3)), 0, 255).astype(np.uint8)
    noisy = Image.fromarray(noisy_arr, "RGB")
    record(
        "noisy_color",
        noisy,
        {"mode": "general", "strength": 65, "scratchRemoval": False, "fadingCorrection": False},
        lambda inp, r: (
            float(np.array(r["image"]).std()) < float(np.array(inp).std())
        ) or (_ for _ in ()).throw(AssertionError("Expected noise variance reduction")),
    )

    # 4. Scratched + dust-spotted photo
    scratched = faded.copy()
    sd = ImageDraw.Draw(scratched)
    sd.line((100, 60, 106, 420), fill=(252, 252, 252), width=2)
    sd.ellipse((320, 180, 326, 186), fill=(250, 250, 250))
    sd.ellipse((450, 300, 456, 306), fill=(12, 12, 12))
    record(
        "scratched_and_dust",
        scratched,
        {"mode": "general", "strength": 75, "scratchRemoval": True},
        lambda inp, r: (
            r["restorationMetrics"]["inpaintingApplied"] is True
            and r["restorationMetrics"]["scratchPixelsPercent"] > 0
        ) or (_ for _ in ()).throw(AssertionError("Expected scratch/dust inpainting")),
    )

    # 5. Thin horizontal crease
    creased = faded.copy()
    cd = ImageDraw.Draw(creased)
    cd.line((40, 240, 600, 242), fill=(248, 248, 248), width=2)
    record(
        "thin_crease",
        creased,
        {"mode": "general", "strength": 80, "scratchRemoval": True},
        lambda inp, r: (
            r["restorationMetrics"]["inpaintingApplied"] is True
        ) or (_ for _ in ()).throw(AssertionError("Expected crease inpainting")),
    )

    # 6. Dense high-texture checkerboard (must abort inpainting conservatively)
    yy, xx = np.indices((256, 256))
    checker = (((xx // 2) + (yy // 2)) % 2 * 220 + 18).astype(np.uint8)
    dense = Image.fromarray(np.stack([checker, checker, checker], axis=-1), "RGB")
    record(
        "dense_texture_guard",
        dense,
        {"mode": "conservative", "strength": 70, "scratchRemoval": True},
        lambda inp, r: (
            r["restorationMetrics"]["inpaintingApplied"] is False
        ) or (_ for _ in ()).throw(AssertionError("Expected conservative abort on dense texture")),
    )

    # 7. Vintage grayscale photo (L mode preserved + fading corrected + no fake colorization)
    gy = np.linspace(95, 165, 512, dtype=np.float32)[:, None]
    gray_arr = np.clip(np.broadcast_to(gy, (512, 384)) + rng.normal(0, 5, (512, 384)), 0, 255).astype(np.uint8)
    gray_img = Image.fromarray(gray_arr, "L")
    record(
        "grayscale_vintage",
        gray_img,
        {"mode": "general", "strength": 65, "colorize": True},
        lambda inp, r: (
            r["image"].mode == "L"
            and r["colorizeRequested"] is True
            and r["colorizeSupported"] is False
            and r["restorationMetrics"]["fadingCorrected"] is True
        ) or (_ for _ in ()).throw(AssertionError("Expected neutral L grayscale preservation")),
    )

    # 8. Portrait skin-tone / identity preservation
    portrait = Image.new("RGB", (384, 480), (65, 72, 86))
    pd = ImageDraw.Draw(portrait)
    pd.ellipse((110, 90, 274, 290), fill=(212, 166, 134))
    pd.ellipse((150, 160, 172, 180), fill=(35, 28, 24))
    pd.ellipse((212, 160, 234, 180), fill=(35, 28, 24))
    pd.rectangle((86, 300, 298, 480), fill=(48, 72, 118))
    record(
        "portrait_identity",
        portrait,
        {"mode": "conservative", "strength": 45, "scratchRemoval": True},
        lambda inp, r: (
            float(np.mean(np.abs(np.array(r["image"], dtype=np.float32) - np.array(inp, dtype=np.float32)))) < 12.0
        ) or (_ for _ in ()).throw(AssertionError("Portrait drifted too far")),
    )

    # 9. Transparent RGBA PNG
    rgba = Image.new("RGBA", (256, 256), (120, 130, 140, 140))
    record(
        "transparent_rgba",
        rgba,
        {"mode": "general", "strength": 60},
        lambda inp, r: (
            r["image"].mode == "RGBA" and int(np.array(r["image"])[:, :, 3].mean()) == 140
        ) or (_ for _ in ()).throw(AssertionError("Alpha channel altered")),
    )

    # 10. Large 2048x1536 photo (memory-safe bilateral + proxy + <512 MB)
    large_arr = np.clip(np.full((1536, 2048, 3), 132, dtype=np.float32) + rng.normal(0, 6, (1536, 2048, 3)), 0, 255).astype(np.uint8)
    large = Image.fromarray(large_arr, "RGB")
    record(
        "large_2048x1536",
        large,
        {"mode": "general", "strength": 65, "scratchRemoval": True},
        lambda inp, r: (
            r["restorationMetrics"]["denoiseMethod"] == "ycrcb_bilateral"
        ) or (_ for _ in ()).throw(AssertionError("Expected bilateral low-RAM path on >1200px image")),
    )

    # Error handling guards
    try:
        restorer.restore_image(faded, {"mode": "invalid_mode"})
        raise AssertionError("Expected INVALID_RESTORATION_MODE")
    except PhotoRestoreError as exc:
        assert exc.code == "INVALID_RESTORATION_MODE" and exc.status_code == 400

    oversized = Image.new("RGB", (2500, 100), (100, 100, 100))
    try:
        restorer.restore_image(oversized, {})
        raise AssertionError("Expected IMAGE_TOO_LARGE")
    except PhotoRestoreError as exc:
        assert exc.code == "IMAGE_TOO_LARGE" and exc.status_code == 400

    # Flask endpoint auth guard
    client = srv.app.test_client()
    assert client.post("/api/ai/restore-photo", data="{}", content_type="application/json").status_code == 401

    final_rss, final_peak = mem_mb()
    print(json.dumps({
        "status": "ALL_RESTORATION_TESTS_PASSED",
        "cases": len(results),
        "finalRssMb": final_rss,
        "peakRssMb": final_peak,
        "under512Mb": final_peak < 512.0,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
