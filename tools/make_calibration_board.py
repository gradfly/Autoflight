"""Generate a print-ready chessboard calibration target for the C03 (160 deg) camera.

Matches tools/calibrate_camera.py defaults: --board 9x6 --square 0.025
(9x6 INNER corners => 10x7 checker squares, 25 mm per square).

The image uses an exact integer pixel/mm mapping (default 254 DPI = 10 px/mm)
so that printing at 100% / actual size yields the exact square size. A white
margin surrounds the pattern so `cv2.findChessboardCorners` can lock onto the
outer corners even under strong fisheye distortion.

Usage:
    python tools/make_calibration_board.py
    python tools/make_calibration_board.py --cols 9 --rows 6 --square 0.025 \
        --margin 0.012 --dpi 254 --out data/calibration/chessboard_9x6_25mm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def make_board(cols: int, rows: int, square_m: float, margin_m: float,
               dpi: float) -> np.ndarray:
    """Return a crisp 8-bit grayscale chessboard (white=255, black=0)."""
    px_per_m = dpi / 0.0254
    sq = int(round(square_m * px_per_m))
    margin = int(round(margin_m * px_per_m))
    bw, bh = (cols + 1) * sq, (rows + 1) * sq
    w, h = bw + 2 * margin, bh + 2 * margin

    img = np.full((h, w), 255, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (c + r) % 2 == 0:  # top-left square is black
                y0, y1 = margin + r * sq, margin + (r + 1) * sq
                x0, x1 = margin + c * sq, margin + (c + 1) * sq
                img[y0:y1, x0:x1] = 0
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="inner corner columns")
    ap.add_argument("--rows", type=int, default=6, help="inner corner rows")
    ap.add_argument("--square", type=float, default=0.025, help="square size in meters")
    ap.add_argument("--margin", type=float, default=0.012, help="white border in meters")
    ap.add_argument("--dpi", type=float, default=254.0, help="print DPI (254 => 10 px/mm)")
    ap.add_argument("--out", default="data/calibration/chessboard_9x6_25mm",
                    help="output base path without extension")
    args = ap.parse_args()

    img = make_board(args.cols, args.rows, args.square, args.margin, args.dpi)
    base = Path(args.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = base.with_suffix(".png"), base.with_suffix(".pdf")

    pil = Image.fromarray(img, mode="L")
    pil.save(png, dpi=(args.dpi, args.dpi))
    pil.save(pdf, "PDF", resolution=args.dpi)

    # Self-check: confirm OpenCV detects the intended inner-corner grid.
    found, corners = cv2.findChessboardCorners(
        img, (args.cols, args.rows),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    h, w = img.shape
    print(f"image: {w}x{h}px @ {args.dpi:g} DPI => "
          f"{w / args.dpi * 25.4:.1f}x{h / args.dpi * 25.4:.1f} mm")
    print(f"pattern: {args.cols}x{args.rows} inner corners, "
          f"{(args.cols + 1)}x{(args.rows + 1)} squares, {args.square * 1000:g} mm/square")
    if found:
        corners = corners.reshape(-1, 2)
        dx = corners[1, 0] - corners[0, 0]              # 1 square right
        dy = corners[args.cols, 1] - corners[0, 1]      # 1 square down
        print(f"self-check: findChessboardCorners OK, "
              f"square_px≈{abs(dx):.1f}x{abs(dy):.1f}")
    else:
        print("[warn] findChessboardCorners FAILED on generated target")
    print(f"saved -> {png}\n         -> {pdf}")


if __name__ == "__main__":
    main()
