"""Resize USB-captured real gate frames to the deployment resolution (640x480 4:3).

The 579 frames in data/calibration/USBCamera are 1920x1080 (16:9) analog-VTX
captures carrying the C03 fisheye + Betaflight OSD. The deployment camera
calibration config/camera_c03.yaml is 640x480 (4:3), so annotations made on
resized frames land directly in the K/D coordinate space with zero rescaling.

IMPORTANT — aspect ratio:
  1920x1080 (16:9) -> 640x480 (4:3) is NOT an isotropic resize. Choose the mode
  that matches how the USB capture produced the 16:9 frames:
    - stretch (default): if the capture stretched the native 4:3 VTX picture to
      16:9, stretching back to 4:3 restores true geometry. Check OSD characters
      and the blue/white floor tiles: they should look square, not wide.
    - crop: if the capture is a genuine 16:9 sensor crop, center-crop to 4:3
      (preserves aspect, discards left/right edges where fisheye corners live).
    - fit: letterbox/pillarbox to 640x480 (preserves all content but adds bars;
      bars are outside the calibrated fisheye FOV, generally not recommended).

Usage:
  python tools/prepare_gate_real.py
  python tools/prepare_gate_real.py --mode crop
  python tools/prepare_gate_real.py --src data/calibration/USBCamera --dst data/gate_real
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np


def resize_frame(img: np.ndarray, out_wh: tuple[int, int], mode: str) -> np.ndarray:
    W, H = out_wh
    h, w = img.shape[:2]
    if (w, h) == (W, H):
        return img.copy()
    if mode == "stretch":
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if mode in ("crop", "fit"):
        src_ar, dst_ar = w / h, W / H
        if src_ar > dst_ar:
            # source wider -> crop width (crop) or scale to width + pad height (fit)
            if mode == "crop":
                nw = int(round(h * dst_ar))
                x0 = (w - nw) // 2
                return cv2.resize(img[:, x0:x0 + nw], (W, H), interpolation=cv2.INTER_AREA)
            nh = int(round(W / src_ar))  # fit inside W×H: scale by width
            scaled = cv2.resize(img, (W, nh), interpolation=cv2.INTER_AREA)
            y0 = (H - nh) // 2
            out = np.zeros((H, W, 3), dtype=np.uint8)
            out[y0:y0 + nh] = scaled
            return out
        else:
            if mode == "crop":
                nh = int(round(w / dst_ar))
                y0 = (h - nh) // 2
                return cv2.resize(img[y0:y0 + nh, :], (W, H), interpolation=cv2.INTER_AREA)
            nw = int(round(H * src_ar))  # fit inside W×H: scale by height
            scaled = cv2.resize(img, (nw, H), interpolation=cv2.INTER_AREA)
            x0 = (W - nw) // 2
            out = np.zeros((H, W, 3), dtype=np.uint8)
            out[:, x0:x0 + nw] = scaled
            return out
    raise ValueError(f"unknown mode: {mode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/calibration/USBCamera")
    ap.add_argument("--dst", default="data/gate_real")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--mode", choices=["stretch", "crop", "fit"], default="stretch")
    ap.add_argument("--ext", default="jpg")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(str(src / f"*.{args.ext}")))
    if not paths:
        raise SystemExit(f"no *.{args.ext} found in {src}")

    # Preserve original filename so annotations map 1:1 to frames.
    sizes = set()
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[warn] cannot read {p}, skip")
            continue
        sizes.add((img.shape[1], img.shape[0]))
        out = resize_frame(img, (args.width, args.height), args.mode)
        cv2.imwrite(str(dst / Path(p).name), out,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    print(f"converted {len(paths)} frames  src_sizes={sorted(sizes)} "
          f"-> {args.width}x{args.height} ({args.mode})  dst={dst}")
    print("VERIFY: inspect a few frames — OSD text and floor tiles should look "
          "square (stretch), or edges intact (crop). Then annotate into "
          f"{dst / 'annotations.jsonl'} with corners in [TL,TR,BR,BL] order.")


if __name__ == "__main__":
    main()
