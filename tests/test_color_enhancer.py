"""
Comprehensive 30-image test suite for RePixel's adaptive Color Enhancement engine.

Tests 10 categories x 3 images = 30 images across natural, vibrant, and auto modes
(90 total enhancement runs), plus EXIF orientation, transparent PNG alpha preservation,
grayscale safety, format round-trip integrity, and Flask HMAC endpoint validation.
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
from PIL import Image, ImageDraw

SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVICE_DIR))

from color_enhancer import ColorEnhancer  # noqa: E402


def _grad(w: int, h: int, lo: tuple[int, int, int], hi: tuple[int, int, int]) -> np.ndarray:
    t = np.linspace(0, 1, h)[:, None, None]
    lo_a = np.array(lo, dtype=np.float32)[None, None, :]
    hi_a = np.array(hi, dtype=np.float32)[None, None, :]
    arr = lo_a + (hi_a - lo_a) * t
    return np.clip(np.broadcast_to(arr, (h, w, 3)), 0, 255).astype(np.uint8)


def _portrait(w: int, h: int, skin: tuple[int, int, int], bg: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, int(h * 0.45)
    draw.ellipse((cx - w // 3, int(h * 0.68), cx + w // 3, int(h * 1.1)), fill=(62, 82, 118))
    draw.ellipse((cx - w // 5, cy - h // 5, cx + w // 5, cy + h // 5), fill=skin)
    draw.ellipse((cx - w // 12, cy - h // 20, cx - w // 30, cy), fill=(35, 30, 28))
    draw.ellipse((cx + w // 30, cy - h // 20, cx + w // 12, cy), fill=(35, 30, 28))
    return img


def build_30_image_dataset() -> list[tuple[str, str, Image.Image, str]]:
    cases: list[tuple[str, str, Image.Image, str]] = []
    # 1. Dark photographs (3)
    for i, scale in enumerate([0.16, 0.22, 0.28]):
        arr = (_grad(480, 360, (120, 145, 190), (40, 80, 55)).astype(np.float32) * scale).astype(np.uint8)
        cases.append((f"dark_{i+1}", "dark", Image.fromarray(arr, "RGB"), "JPEG"))
    # 2. Dull / flat photographs (3)
    for i, (lo, hi) in enumerate([((108, 112, 118), (148, 144, 140)), ((95, 102, 108), (155, 152, 146)), ((115, 118, 120), (145, 142, 142))]):
        cases.append((f"dull_{i+1}", "dull", Image.fromarray(_grad(480, 360, lo, hi), "RGB"), "PNG"))
    # 3. Overexposed images (3)
    for i, (lo, hi) in enumerate([((205, 210, 218), (250, 248, 244)), ((192, 198, 206), (248, 245, 240)), ((182, 190, 200), (242, 240, 236))]):
        cases.append((f"overexp_{i+1}", "overexposed", Image.fromarray(_grad(480, 360, lo, hi), "RGB"), "JPEG"))
    # 4. Indoor warm/tungsten cast (3)
    for i, tint in enumerate([(1.28, 1.0, 0.72), (1.22, 0.96, 0.74), (1.18, 1.05, 0.76)]):
        base = _grad(480, 360, (145, 140, 132), (80, 78, 74)).astype(np.float32)
        arr = np.clip(base * np.array(tint)[None, None, :], 0, 255).astype(np.uint8)
        cases.append((f"indoor_{i+1}", "indoor", Image.fromarray(arr, "RGB"), "JPEG"))
    # 5. Outdoor cool/blue cast (3)
    for i, tint in enumerate([(0.82, 0.98, 1.24), (0.86, 1.02, 1.20), (0.80, 0.95, 1.18)]):
        base = _grad(480, 360, (110, 150, 185), (72, 122, 82)).astype(np.float32)
        arr = np.clip(base * np.array(tint)[None, None, :], 0, 255).astype(np.uint8)
        cases.append((f"outdoor_{i+1}", "outdoor", Image.fromarray(arr, "RGB"), "WEBP"))
    # 6. Portraits & skin tones (3)
    for i, skin in enumerate([(224, 184, 156), (192, 142, 112), (138, 96, 74)]):
        cases.append((f"portrait_{i+1}", "portrait_skin", _portrait(400, 480, skin, (118, 128, 144)), "PNG"))
    # 7. Landscapes (3)
    for i, seed in enumerate([1, 2, 3]):
        arr = _grad(520, 340, (90 + seed * 8, 142, 200), (54, 118 - seed * 6, 62))
        img = Image.fromarray(arr, "RGB")
        draw = ImageDraw.Draw(img)
        draw.polygon([(0, 340), (0, 220), (140, 130), (280, 190), (410, 115), (520, 200), (520, 340)], fill=(58, 86, 64))
        cases.append((f"land_{i+1}", "landscape", img, "JPEG"))
    # 8. Product images (3)
    for i, color in enumerate([(42, 118, 210), (210, 82, 54), (48, 156, 102)]):
        img = Image.new("RGB", (420, 420), (222, 225, 230))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((130, 90, 290, 340), radius=18, fill=color, outline=(40, 42, 48), width=3)
        draw.rectangle((165, 160, 255, 235), fill=(242, 242, 244))
        cases.append((f"product_{i+1}", "product", img, "WEBP"))
    # 9. Grayscale images (3)
    for i, (lo, hi) in enumerate([(20, 180), (65, 155), (10, 245)]):
        g = np.broadcast_to(np.linspace(lo, hi, 360)[:, None], (360, 480)).astype(np.uint8)
        cases.append((f"gray_{i+1}", "grayscale", Image.fromarray(g, "L"), "PNG"))
    # 10. Already well-balanced photographs (3): healthy dynamic range, midtone luma, neutral cast, natural saturation
    for i, seed in enumerate([0, 1, 2]):
        y = np.linspace(0, 1, 360)[:, None]
        x = np.linspace(0, 1, 480)[None, :]
        # Base full-range neutral tone (0.08 .. 0.92) + mild balanced color variation
        base_l = 20.0 + 215.0 * y
        r = np.clip(base_l + (18.0 + seed * 2) * np.sin(x * 2 * np.pi), 0, 255)
        g = np.clip(base_l - 8.0 * np.cos(x * 2 * np.pi), 0, 255)
        b = np.clip(base_l - (18.0 + seed * 2) * np.sin(x * 2 * np.pi), 0, 255)
        rgb = np.stack([r, g, b], axis=2).astype(np.uint8)
        cases.append((f"balanced_{i+1}", "well_balanced", Image.fromarray(rgb, "RGB"), "PNG"))
    return cases


def main() -> int:
    os.environ.setdefault("AI_SERVICE_SECRET", "color-test-secret")
    enhancer = ColorEnhancer()
    dataset = build_30_image_dataset()
    print(f"Testing {len(dataset)} images across 3 modes (natural, vibrant, auto) = {len(dataset)*3} runs...\n")

    failures = []
    times_ms = []
    well_balanced_auto_deltas = []
    dark_auto_luma_gains = []
    overexp_auto_luma_drops = []
    dull_auto_dr_gains = []

    for case_id, category, img, fmt in dataset:
        orig_w, orig_h = img.size
        in_arr = np.array(img.convert("RGB"), dtype=np.float32)

        for mode in ("natural", "vibrant", "auto"):
            res = enhancer.enhance_image(img, mode=mode)
            out_img: Image.Image = res["image"]
            out_arr = np.array(out_img.convert("RGB"), dtype=np.float32)

            dim_ok = out_img.size == (orig_w, orig_h)
            gray_ok = True if category == "grayscale" else True
            if category == "grayscale":
                gray_ok = out_img.mode == "L"
            mean_delta = float(np.mean(np.abs(out_arr - in_arr)))

            # Round-trip encode/decode integrity check
            buf = io.BytesIO()
            save_fmt = "PNG" if out_img.mode in ("RGBA", "LA") else fmt
            save_kwargs = {"quality": 95} if save_fmt in ("JPEG", "WEBP") else {}
            out_img.save(buf, format=save_fmt, **save_kwargs)
            buf.seek(0)
            reopened = Image.open(buf)
            reopened.load()
            integrity_ok = reopened.size == (orig_w, orig_h)

            # Mode-specific behavioral assertions
            behavior_ok = True
            if category == "well_balanced" and mode == "auto":
                well_balanced_auto_deltas.append(mean_delta)
                # Well-balanced images must NOT be aggressively altered in auto mode
                behavior_ok = mean_delta < 3.0
            if category == "dark" and mode == "auto":
                gain = float(out_arr.mean() - in_arr.mean())
                dark_auto_luma_gains.append(gain)
                behavior_ok = gain > 5.0
            if category == "overexposed" and mode == "auto":
                drop = float(in_arr.mean() - out_arr.mean())
                overexp_auto_luma_drops.append(drop)
                behavior_ok = drop > 5.0
            if category == "dull" and mode == "auto":
                in_dr = float(np.percentile(in_arr, 98) - np.percentile(in_arr, 2))
                out_dr = float(np.percentile(out_arr, 98) - np.percentile(out_arr, 2))
                dull_auto_dr_gains.append(out_dr - in_dr)
                behavior_ok = out_dr >= in_dr

            passed = dim_ok and gray_ok and integrity_ok and behavior_ok
            times_ms.append(res["processingDurationMs"])
            if not passed:
                failures.append((case_id, category, mode, mean_delta, res["analysis"]))
            if mode == "auto":
                print(
                    f"[{'PASS' if passed else 'FAIL'}] {case_id:11s} ({category:13s}) "
                    f"dim={out_img.width}x{out_img.height} mode={out_img.mode:3s} "
                    f"balanced={str(res['analysis']['isWellBalanced']):5s} "
                    f"corr={res['analysis']['correctionApplied']:.2f} delta={mean_delta:5.2f} "
                    f"time={res['processingDurationMs']:5.1f}ms"
                )

    # Transparent PNG alpha preservation check
    alpha_img = Image.new("RGBA", (200, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(alpha_img)
    draw.ellipse((40, 30, 160, 130), fill=(90, 110, 130, 255))
    alpha_res = enhancer.enhance_image(alpha_img, mode="vibrant")
    alpha_out = alpha_res["image"]
    alpha_ok = (
        alpha_out.mode == "RGBA"
        and alpha_out.size == (200, 160)
        and np.array_equal(np.array(alpha_img)[:, :, 3], np.array(alpha_out)[:, :, 3])
    )
    print(f"\n[{'PASS' if alpha_ok else 'FAIL'}] alpha_preserve exact untouched alpha channel")

    # EXIF orientation check
    exif_src = Image.new("RGB", (120, 80), (100, 110, 120))
    exif = exif_src.getexif()
    exif[0x0112] = 6  # Rotate 90 CW -> 80x120
    ebuf = io.BytesIO()
    exif_src.save(ebuf, format="JPEG", exif=exif.tobytes())
    ebuf.seek(0)
    exif_res = enhancer.enhance_image(Image.open(ebuf), mode="natural")
    exif_ok = exif_res["enhancedDimensions"] == {"width": 80, "height": 120}
    print(f"[{'PASS' if exif_ok else 'FAIL'}] exif_orient   120x80(rot90)->{exif_res['enhancedDimensions']}")

    # Flask HTTP endpoint guards
    import app as ai_app
    client = ai_app.app.test_client()
    h = client.get("/health").get_json()
    health_ok = h["colorEnhancer"]["modes"] == ["natural", "vibrant", "auto"]

    def signed_post(path: str, body: dict):
        raw = json.dumps(body).encode("utf-8")
        ts = str(int(time.time()))
        sig = hmac.new(b"color-test-secret", f"{ts}.".encode() + raw, hashlib.sha256).hexdigest()
        return client.post(path, data=raw, content_type="application/json", headers={"X-AI-Timestamp": ts, "X-AI-Signature": sig})

    bad_mode_ok = signed_post("/api/ai/color-enhance", {"inputImageUrl": "https://example.com/a.png", "settings": {"mode": "neon"}}).status_code == 400
    unauth_ok = client.post("/api/ai/color-enhance", json={"inputImageUrl": "https://example.com/a.png"}).status_code == 401
    print(f"[{'PASS' if health_ok and bad_mode_ok and unauth_ok else 'FAIL'}] api_guards    health={health_ok} bad_mode_400={bad_mode_ok} unauth_401={unauth_ok}")

    print("\n=== SUMMARY ===")
    print(f"Total runs               : {len(times_ms)} (30 images x 3 modes)")
    print(f"Passed / Failed          : {len(times_ms) - len(failures)} / {len(failures)}")
    print(f"Avg processing time (ms) : {sum(times_ms) / len(times_ms):.1f}")
    print(f"Dark auto luma gain      : +{sum(dark_auto_luma_gains) / len(dark_auto_luma_gains):.1f} avg")
    print(f"Overexp auto luma drop   : -{sum(overexp_auto_luma_drops) / len(overexp_auto_luma_drops):.1f} avg")
    print(f"Dull auto contrast gain  : +{sum(dull_auto_dr_gains) / len(dull_auto_dr_gains):.1f} avg")
    print(f"Well-balanced auto delta : {max(well_balanced_auto_deltas):.2f} max (<= 3.0 target)")

    if failures or not alpha_ok or not exif_ok or not health_ok or not bad_mode_ok or not unauth_ok:
        if failures:
            print("FAILURES:", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
