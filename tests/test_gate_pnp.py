"""Test IPPE_SQUARE gate pose recovery from synthetic normalized corners."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from autoflight.track import Gate
from autoflight.perception import solve_gate_pose
from autoflight.perception.gate_pnp import _square_object_points


def test_pnp_recovers_known_pose():
    side = 0.6096
    obj = _square_object_points(side)  # [TL, TR, BR, BL], gate-local XY plane

    # Known camera pose: rotate 180 deg about x (proper rotation), translate to 3m
    rvec_true = np.array([np.pi, 0.0, 0.0])
    tvec_true = np.array([0.05, -0.10, 3.0])
    proj, _ = cv2.projectPoints(obj.reshape(4, 1, 3), rvec_true, tvec_true,
                                np.eye(3), None)
    corners_norm = proj.reshape(4, 2)

    pose = solve_gate_pose(corners_norm, side_m=side)
    assert pose.ok, pose.reason
    assert np.linalg.norm(pose.center_cam - tvec_true) < 0.01
    assert pose.reproj_err_px < 1e-3
    # normal should be gate-local +Z rotated into camera frame = (0,0,-1)
    assert np.linalg.norm(pose.normal_cam - np.array([0.0, 0.0, -1.0])) < 0.1


def test_pnp_rejects_bad_correspondence():
    corners = np.array([[-0.1, 0.1], [0.1, 0.1], [0.1, -0.1], [0.2, -0.1]])
    pose = solve_gate_pose(corners)
    assert not pose.ok  # non-square -> high reprojection error


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL PASSED")
