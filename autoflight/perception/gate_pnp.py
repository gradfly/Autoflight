"""Gate pose from 4 inner corners via IPPE_SQUARE + geometric gating.

Input: 4 detected inner corners in *normalized pinhole coordinates* (X/Z, Y/Z),
produced by undistort_corners() from distorted C03 pixels. Because normalized
coords correspond to a virtual pinhole camera with K = identity, solvePnP is
called with cameraMatrix = I and the object corners are scaled to unit-square
relative geometry (or actual meters — with K=I, distances are in the same units
as object points).

Corner order must match Gate.corners_world(): [TL, TR, BR, BL] viewed along -n.
If your detector outputs a different order, reorder before calling.

Output: gate center & normal in camera frame, plus reprojection error and
diagnostics for EKF chi-square gating.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class GatePose:
    ok: bool
    center_cam: np.ndarray | None = None  # 3-vector, meters, camera frame
    normal_cam: np.ndarray | None = None  # unit vector, camera frame
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    reproj_err_px: float = float("inf")  # in normalized units (multiply by fx for px)
    reason: str = ""


def _square_object_points(side_m: float) -> np.ndarray:
    """4 corners in gate-local frame, order [TL, TR, BR, BL].

    Gate-local: x=right, y=up, z = -normal (so viewed along -normal the square
    is front-facing; camera looks along +z_cam). Here we define the square in
    the XY plane with normal +Z for IPPE; the resulting plane normal in camera
    frame is obtained from the rotation matrix's third column.
    """
    h = side_m / 2.0
    return np.array([
        [-h, +h, 0.0],  # TL
        [+h, +h, 0.0],  # TR
        [+h, -h, 0.0],  # BR
        [-h, -h, 0.0],  # BL
    ], dtype=np.float64)


def solve_gate_pose(corners_norm: np.ndarray, side_m: float = 0.6096,
                    max_reproj_norm: float = 0.02,
                    min_dist_m: float = 0.25, max_dist_m: float = 12.0) -> GatePose:
    """Solve gate pose from 4 normalized corners with gating.

    ``max_reproj_norm`` is in normalized image units; at fx~600 px this is
    ~12px. Tune against real detector noise (plan §3: <3-5px).
    """
    pts = np.asarray(corners_norm, dtype=np.float64).reshape(4, 2)
    obj = _square_object_points(side_m)
    K = np.eye(3, dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj, pts.reshape(4, 1, 2), K, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return GatePose(ok=False, reason="solvePnP failed")
    # IPPE is an approximate closed-form solution; refine with iterative LM
    ok, rvec, tvec = cv2.solvePnP(obj, pts.reshape(4, 1, 2), K, None,
                                  rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return GatePose(ok=False, reason="solvePnP refine failed")

    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = float(np.linalg.norm(proj.reshape(4, 2) - pts, axis=1).mean())
    if err > max_reproj_norm:
        return GatePose(ok=False, reason=f"reproj error {err:.4f} > {max_reproj_norm}",
                        reproj_err_px=err)

    R, _ = cv2.Rodrigues(rvec)
    center = tvec.reshape(3)
    dist = float(np.linalg.norm(center))
    if not (min_dist_m <= dist <= max_dist_m):
        return GatePose(ok=False, reason=f"distance {dist:.2f}m out of range",
                        reproj_err_px=err)

    normal = R[:, 2]  # gate-local +Z normal in camera frame
    return GatePose(ok=True, center_cam=center, normal_cam=normal,
                    rvec=rvec, tvec=tvec, reproj_err_px=err)


def gate_pose_from_world_center(center_world: np.ndarray, normal_world: np.ndarray,
                                R_cam_from_world: np.ndarray,
                                t_cam_from_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform a known gate center/normal into camera frame (for comparison/validation)."""
    c_cam = R_cam_from_world @ np.asarray(center_world) + np.asarray(t_cam_from_world)
    n_cam = R_cam_from_world @ np.asarray(normal_world)
    n_cam = n_cam / (np.linalg.norm(n_cam) + 1e-12)
    return c_cam, n_cam
