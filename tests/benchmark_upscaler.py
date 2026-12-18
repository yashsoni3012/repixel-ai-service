"""
Real inference test & benchmark suite for RePixel's official Real-ESRGAN upscaler.

Generates 24 representative images spanning all required categories:
  - Portraits (3)
  - Landscapes (3)
  - Product photos (3)
  - Low-resolution photographs (3)
  - Blurry images (3)
  - Images with text (3)
  - Grayscale images (3)
  - Transparent PNG images (3)
Plus EXIF-orientation verification and WebP/JPEG/PNG round-trip integrity checks.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVICE_DIR))

from upscaler import RealESRGANManager  # noqa: E402


def _make_portrait(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), (38 + seed % 20, 46 + seed % 15, 62))
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, int(h * 0.44)
    # Shoulders
    draw.ellipse((cx - int(w * 0.42), int(h * 0.65), cx + int(w * 0.42), int(h * 1.15)), fill=(55, 78, 112))
    # Face oval
    skin = (212 - seed % 25, 168 - seed % 18, 138 - seed % 15)
    draw.ellipse((cx - int(w * 0.2), cy - int(h * 0.22), cx + int(w * 0.2), cy + int(h * 0.22)), fill=skin)
    # Hair & eyes
    draw.pieslice((cx - int(w * 0.21), cy - int(h * 0.24), cx + int(w * 0.21), cy + int(h * 0.05)), 180, 360, fill=(42, 30, 24))
    draw.ellipse((cx - int(w * 0.09), cy - int(h * 0.04), cx - int(w * 0.03), cy + int(h * 0.02)), fill=(35, 30, 28))
    draw.ellipse((cx + int(w * 0.03), cy - int(h * 0.04), cx + int(w * 0.09), cy + int(h * 0.02)), fill=(35, 30, 28))
    draw.arc((cx - int(w * 0.07), cy + int(h * 0.06), cx + int(w * 0.07), cy + int(h * 0.14)), 10, 170, fill=(140, 68, 65), width=2)
    arr = np.clip(np.array(img, dtype=np.float32) + rng.normal(0, 2.5, (h, w, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_landscape(w: int, h: int, seed: int) -> Image.Image:
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    r = np.clip(90 + 130 * y + 20 * np.sin(x * 6 + seed), 0, 255)
    g = np.clip(140 + 70 * y + 15 * np.cos(x * 4 + seed), 0, 255)
    b = np.broadcast_to(np.clip(220 - 60 * y, 0, 255), (h, w))
    rgb = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Mountains
    pts = [(0, h), (0, int(h * 0.62)), (int(w * 0.25), int(h * 0.38)), (int(w * 0.52), int(h * 0.56)), (int(w * 0.78), int(h * 0.32)), (w, int(h * 0.58)), (w, h)]
    draw.polygon(pts, fill=(45 + seed % 20, 68, 52))
    draw.rectangle((0, int(h * 0.76), w, h), fill=(36, 98, 128))
    return img


def _make_product(w: int, h: int, seed: int) -> Image.Image:
    img = Image.new("RGB", (w, h), (235, 238, 242))
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, h // 2
    color = [(32, 118, 210), (205, 72, 44), (36, 148, 96)][seed % 3]
    draw.rounded_rectangle((cx - w // 5, cy - h // 4, cx + w // 5, cy + h // 3), radius=10, fill=color, outline=(25, 28, 34), width=2)
    draw.rectangle((cx - w // 10, cy - int(h * 0.34), cx + w // 10, cy - h // 4), fill=(195, 200, 208))
    draw.rectangle((cx - w // 6, cy - h // 10, cx + w // 6, cy + h // 8), fill=(248, 248, 248))
    return img


def _make_text_image(w: int, h: int, label: str) -> Image.Image:
    img = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.rectangle((4, 4, w - 5, h - 5), outline=(40, 45, 58), width=2)
    draw.text((12, h // 4), label, fill=(20, 24, 30), font=font)
    draw.text((12, h // 2), "2x / 4x Real-ESRGAN", fill=(28, 88, 188), font=font)
    return img


def _make_transparent(w: int, h: int, seed: int) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = [(56, 189, 248, 255), (255, 122, 24, 255), (34, 197, 94, 255)][seed % 3]
    draw.ellipse((w // 6, h // 6, w - w // 6, h - h // 6), fill=color)
    draw.ellipse((w // 3, h // 3, w - w // 3, h - h // 3), fill=(255, 255, 255, 160))
    return img


def build_test_dataset() -> list[tuple[str, str, Image.Image, str]]:
    """Returns 24 tuples of (id, category, pil_image, output_format)."""
    cases: list[tuple[str, str, Image.Image, str]] = []
    # Portraits (3)
    for i, (w, h) in enumerate([(80, 96), (96, 96), (112, 84)]):
        cases.append((f"portrait_{i+1}", "portrait", _make_portrait(w, h, i), "PNG"))
    # Landscapes (3)
    for i, (w, h) in enumerate([(120, 72), (96, 64), (110, 80)]):
        cases.append((f"landscape_{i+1}", "landscape", _make_landscape(w, h, i), "JPEG"))
    # Product photos (3)
    for i, (w, h) in enumerate([(88, 88), (96, 112), (104, 80)]):
        cases.append((f"product_{i+1}", "product", _make_product(w, h, i), "WEBP"))
    # Low-resolution photographs (3)
    for i, (w, h) in enumerate([(48, 36), (55, 41), (64, 48)]):
        cases.append((f"lowres_{i+1}", "low_resolution", _make_landscape(w, h, i + 10), "PNG"))
    # Blurry images (3)
    for i, (w, h) in enumerate([(84, 64), (96, 72), (80, 80)]):
        blur = _make_portrait(w, h, i + 20).filter(ImageFilter.GaussianBlur(radius=1.5))
        cases.append((f"blurry_{i+1}", "blurry", blur, "JPEG"))
    # Images with text (3)
    for i, label in enumerate(["RePixel HD", "INVOICE #42", "SPEC 2026"]):
        cases.append((f"text_{i+1}", "text", _make_text_image(128, 64, label), "PNG"))
    # Grayscale images (3)
    for i, (w, h) in enumerate([(80, 60), (96, 72), (75, 75)]):
        gray = _make_landscape(w, h, i + 30).convert("L")
        cases.append((f"gray_{i+1}", "grayscale", gray, "PNG"))
    # Transparent PNG images (3)
    for i, (w, h) in enumerate([(72, 72), (90, 60), (64, 88)]):
        cases.append((f"alpha_{i+1}", "transparent_png", _make_transparent(w, h, i), "PNG"))
    return cases


def main() -> int:
    # Check backend app import works too
    os.environ.setdefault("AI_SERVICE_SECRET", "benchmark-local-secret")
    manager = RealESRGANManager()
    print(json.dumps({"health": manager.health_status()}, indent=2))

    dataset = build_test_dataset()
    print(f"\nRunning real inference on {len(dataset)} images...")

    results = []
    # Run 2x on all 24 images, and 4x on 1 representative image per category (8 images)
    # so CPU benchmark finishes promptly while exercising real native x2plus and x4plus across all categories.
    x4_ids = {
        "portrait_1",
        "landscape_1",
        "product_1",
        "lowres_1",
        "blurry_1",
        "text_1",
        "gray_1",
        "alpha_1",
    }

    failures = []
    for case_id, category, img, fmt in dataset:
        scales = [2, 4] if case_id in x4_ids else [2]
        for scale in scales:
            in_w, in_h = img.size
            in_arr = np.array(img.convert("RGB"), dtype=np.float32)

            res = manager.upscale_image(img, scale=scale)
            out_img: Image.Image = res["image"]
            out_w, out_h = out_img.size

            exp_w, exp_h = in_w * scale, in_h * scale
            dim_ok = (out_w == exp_w) and (out_h == exp_h)
            ratio_err = abs((out_w / out_h) - (in_w / in_h))

            alpha_ok = True
            if category == "transparent_png":
                alpha_ok = out_img.mode == "RGBA" and int(np.array(out_img)[:, :, 3].min()) == 0

            gray_ok = True
            if category == "grayscale":
                gray_ok = out_img.mode == "L"

            # Check mean color drift across RGB channels
            out_rgb = np.array(out_img.convert("RGB"), dtype=np.float32)
            color_drift = float(np.max(np.abs(out_rgb.mean(axis=(0, 1)) - in_arr.mean(axis=(0, 1)))))

            # Encode & decode round-trip check
            buf = io.BytesIO()
            save_fmt = "PNG" if out_img.mode in ("RGBA", "LA") else fmt
            save_kwargs = {"quality": 95} if save_fmt in ("JPEG", "WEBP") else {}
            out_img.save(buf, format=save_fmt, **save_kwargs)
            buf.seek(0)
            reopened = Image.open(buf)
            reopened.load()
            integrity_ok = reopened.size == (exp_w, exp_h)

            passed = dim_ok and ratio_err < 1e-6 and alpha_ok and gray_ok and integrity_ok and color_drift < 12.0
            row = {
                "id": case_id,
                "category": category,
                "scale": scale,
                "model": res["modelName"],
                "inSize": f"{in_w}x{in_h}",
                "outSize": f"{out_w}x{out_h}",
                "mode": out_img.mode,
                "format": save_fmt,
                "colorDrift": round(color_drift, 2),
                "ms": res["processingDurationMs"],
                "passed": passed,
            }
            results.append(row)
            if not passed:
                failures.append(row)
            print(
                f"[{'PASS' if passed else 'FAIL'}] {case_id:12s} {scale}x "
                f"{in_w}x{in_h}->{out_w}x{out_h} mode={out_img.mode:4s} "
                f"drift={color_drift:4.2f} time={res['processingDurationMs']:7.1f}ms"
            )

    # EXIF orientation verification (Orientation=6 -> 90deg clockwise rotation)
    exif_img = Image.new("RGB", (64, 48), (10, 20, 30))
    exif = exif_img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW -> transposed size should be 48x64 -> 2x = 96x128
    exif_buf = io.BytesIO()
    exif_img.save(exif_buf, format="JPEG", exif=exif.tobytes())
    exif_buf.seek(0)
    exif_loaded = Image.open(exif_buf)
    exif_res = manager.upscale_image(exif_loaded, scale=2)
    exif_ok = exif_res["enhancedDimensions"] == {"width": 96, "height": 128}
    print(f"[{'PASS' if exif_ok else 'FAIL'}] exif_orient  2x 64x48(rot90)->{exif_res['enhancedDimensions']}")

    # Model reuse check (verify models remain loaded in memory)
    health_after = manager.health_status()
    reuse_ok = health_after["models"]["x2"]["loaded"] and health_after["models"]["x4"]["loaded"]
    print(f"[{'PASS' if reuse_ok else 'FAIL'}] model_reuse  x2_loaded={health_after['models']['x2']['loaded']} x4_loaded={health_after['models']['x4']['loaded']}")

    # Summary stats
    x2_times = [r["ms"] for r in results if r["scale"] == 2]
    x4_times = [r["ms"] for r in results if r["scale"] == 4]
    print("\n=== SUMMARY ===")
    print(f"Total inference runs : {len(results)} ({len(dataset)} images; {len(x2_times)} x2, {len(x4_times)} x4)")
    print(f"Passed / Failed      : {len(results) - len(failures)} / {len(failures)}")
    print(f"Device               : {manager.device}")
    print(f"Avg x2 duration (ms) : {sum(x2_times) / len(x2_times):.1f}")
    print(f"Avg x4 duration (ms) : {sum(x4_times) / len(x4_times):.1f}")
    print(f"Max color drift      : {max(r['colorDrift'] for r in results):.2f}")

    if failures or not exif_ok or not reuse_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
