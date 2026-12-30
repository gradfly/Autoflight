"""Fisheye camera calibration for BetaFPV C03 (160 deg FOV).

Usage:
    python tools/calibrate_camera.py --images data/calibration/*.png \
        --board 9x6 --square 0.025 --out config/camera_c03.yaml

Capture 15-25 chessboard views at varied angles/distances covering the whole
frame. Accepts images from the real analog VTX capture card (best) or from
synthetic renders that use the same distortion model.

Outputs a YAML with K, D, image_size and the mean reprojection error.
Target: reprojection error < 1.0 px.

Design note (from plan §3): the gate-corner detector is trained directly on
distorted images; only the 4 detected corners are undistorted before PnP.
So K and D here are used for (a) corner undistortion and (b) matching the
simulation renderer's camera model.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import yaml


def _detect_corners(gray: np.ndarray, cols: int, rows: int):
    """Subpixel chessboard detection (SB), with CLAHE fallback for low contrast."""
    sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), None, sb_flags)
    if not found:
        clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        found, corners = cv2.findChessboardCornersSB(clahe, (cols, rows), None, sb_flags)
    return found, corners  # corners is Nx1x2 float32, already subpixel


def calibrate(image_paths: list[str], board_cols: int, board_rows: int,
              square_m: float, show: bool = False) -> dict:
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-7)
    objp = np.zeros((board_rows * board_cols, 3), np.float64)
    objp[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2) * square_m

    # OpenCV 5.x expects per-view object points (N,1,3) and image points (1,N,2);
    # OpenCV 4.x expects (N,1,3) and (N,1,2). Use version-appropriate layout.
    cv_major = int(cv2.__version__.split(".")[0])
    obj_view = objp.reshape(-1, 1, 3).copy()

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    vis_corners: list[np.ndarray] = []
    used_paths: list[str] = []
    image_size = None

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"[warn] cannot read {path}, skip")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        image_size = (w, h)
        found, corners = _detect_corners(gray, board_cols, board_rows)
        if not found:
            print(f"[warn] no chessboard in {path}, skip")
            continue
        pts = corners.reshape(-1, 2).astype(np.float64)
        ip_view = pts.reshape(1, -1, 2) if cv_major >= 5 else pts.reshape(-1, 1, 2)
        objpoints.append(obj_view.copy())
        imgpoints.append(ip_view)
        vis_corners.append(corners.reshape(-1, 1, 2).astype(np.float32))
        used_paths.append(path)
        if show:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, (board_cols, board_rows), vis_corners[-1], found)
            cv2.imshow("calib", vis)
            cv2.waitKey(200)

    if len(objpoints) < 5:
        raise RuntimeError(f"need >= 5 valid views, got {len(objpoints)}")

    # OpenCV 5.0 moved fisheye calibration flags from cv2.fisheye.* to cv2.*.
    _ns = cv2 if cv_major >= 5 else cv2.fisheye
    flags = (_ns.CALIB_RECOMPUTE_EXTRINSIC | _ns.CALIB_CHECK_COND |
             _ns.CALIB_FIX_SKEW)

    K = np.zeros((3, 3), np.float64)
    D = np.zeros((4, 1), np.float64)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints, imgpoints, image_size, K, D,
        None, None, flags, criteria,
    )
    if show:
        cv2.destroyAllWindows()

    # Per-view reprojection error (px)
    errs = []
    for op, ip, r, t in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.fisheye.projectPoints(op, r, t, K, D)
        errs.append(float(np.linalg.norm(proj.reshape(-1, 2) - ip.reshape(-1, 2), axis=1).mean()))

    print(f"used {len(used_paths)}/{len(image_paths)} views; "
          f"per-view err min={min(errs):.2f} max={max(errs):.2f} px")

    return {
        "camera_model": "fisheye",
        "image_size": list(image_size),
        "K": K.tolist(),
        "D": D.reshape(-1).tolist(),
        "rms_error_px": float(rms),
        "mean_view_error_px": float(np.mean(errs)),
        "max_view_error_px": float(np.max(errs)),
        "board": [board_cols, board_rows],
        "square_m": square_m,
        "num_views": len(objpoints),
        "notes": "C03 160deg; detector trained on distorted frames, undistort 4 corners only",
    }


def undistort_corners(corners: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Undistort Nx1x2 or Nx2 corner points -> pinhole-normalized (X/Z, Y/Z).

    NOTE: cv2.fisheye.undistortPoints with P=None returns normalized image
    coordinates (bearing / z), NOT pixels. Using P=K would re-apply a gnomonic
    projection and is NOT the identity even for D=0 (equidistant vs pinhole).
    Feed these normalized coords to solvePnP with cameraMatrix=I, or multiply
    by a chosen pinhole K before IPPE_SQUARE (both give identical poses).
    """
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.fisheye.undistortPoints(pts, K, D, P=None)
    return out.reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="calibration image files or glob")
    ap.add_argument("--board", default="9x6", help="inner corners WxH")
    ap.add_argument("--square", type=float, default=0.025, help="square size in meters")
    ap.add_argument("--out", default="config/camera_c03.yaml")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    paths = []
    for item in args.images:
        paths.extend(glob.glob(item))
    paths = sorted(set(paths))
    cols, rows = map(int, args.board.lower().split("x"))

    result = calibrate(paths, cols, rows, args.square, args.show)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")
    print(f"views={result['num_views']} rms={result['rms_error_px']:.3f}px "
          f"mean={result['mean_view_error_px']:.3f}px max={result['max_view_error_px']:.3f}px")
    print(f"saved -> {out}")
    if result["rms_error_px"] >= 1.0:
        print("[warn] reprojection error >= 1.0px; recapture more varied views")


if __name__ == "__main__":
    main()
