"""Download official Real-ESRGAN x2plus and x4plus checkpoints for RePixel."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

from upscaler import OFFICIAL_MODEL_FILENAMES, OFFICIAL_MODEL_URLS, UpscalerConfig


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    print(f"Downloading {dest.name} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "RePixel-Model-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_dest.open("wb") as fh:
        total = int(resp.headers.get("Content-Length", "0"))
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded * 100.0 / total
                print(f"\r  {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)", end="")
        print()

    if tmp_dest.stat().st_size < 10_000_000:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} is unexpectedly small; aborting.")

    tmp_dest.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def main() -> int:
    cfg = UpscalerConfig.from_env()
    targets = [2, 4]
    if len(sys.argv) > 1:
        parsed = []
        for arg in sys.argv[1:]:
            if arg in ("2", "2x", "x2"):
                parsed.append(2)
            elif arg in ("4", "4x", "x4"):
                parsed.append(4)
            else:
                print(f"Unknown scale argument: {arg}. Use 2 or 4.", file=sys.stderr)
                return 1
        targets = sorted(set(parsed))

    for scale in targets:
        dest = cfg.model_path_for(scale)
        if dest.is_file() and dest.stat().st_size > 10_000_000:
            print(f"Already present: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            continue
        download_file(OFFICIAL_MODEL_URLS[scale], dest)

    print("Real-ESRGAN model setup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
