"""Offline tests for track geometry and camera corner undistortion (no mocap needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autoflight.track import Gate, Track, validate_track
from tools.calibrate_camera import undistort_corners


def test_gate_corners_geometry():
    g = Gate(index=0, center=(0.0, 2.0, 0.5), normal=(0.0, 1.0, 0.0), side_m=0.6096)
    c = g.corners_world()
    assert c.shape == (4, 3)
    # center of corners equals gate center
    assert np.allclose(c.mean(axis=0), g.center)
    # edges equal side length
    assert np.allclose(np.linalg.norm(c[1] - c[0]), 0.6096)
    assert np.allclose(np.linalg.norm(c[2] - c[1]), 0.6096)
    # plane normal aligned with gate normal
    e1 = c[1] - c[0]
    e2 = c[3] - c[0]
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n)
    assert np.allclose(abs(np.dot(n, g.normal)), 1.0)


def test_track_yaml_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path

    gates = [
        Gate(0, (0, 0, 0.5), (1, 0, 0)),
        Gate(1, (2, 0, 0.5), (0, 1, 0)),
    ]
    tr = Track(name="test", gates=gates)
    assert validate_track(tr) == []
    p = Path(tempfile.gettempdir()) / "track_roundtrip_test.yaml"
    tr.to_yaml(p)
    tr2 = Track.from_yaml(p)
    assert len(tr2.gates) == 2 and tr2.gates[1].index == 1
    assert np.allclose(tr2.gates[0].center, gates[0].center)


def test_track_validation_catches_bad_spacing():
    tr = Track(name="bad", gates=[
        Gate(0, (0, 0, 0.5), (1, 0, 0)),
        Gate(1, (0.2, 0, 0.5), (1, 0, 0)),
    ])
    issues = validate_track(tr)
    assert any("spacing" in i for i in issues)


def test_undistort_corners_roundtrip_pinhole_ray():
    import cv2

    K = np.array([[600.0, 0.0, 320.0],
                  [0.0, 600.0, 240.0],
                  [0.0, 0.0, 1.0]])
    D = np.zeros(4)
    # project a known 3D ray, then undistort -> should recover X/Z, Y/Z
    P3 = np.array([[[0.4, 0.2, 1.0]]], dtype=np.float64)
    proj, _ = cv2.fisheye.projectPoints(P3, np.zeros(3), np.zeros(3), K, D)
    out = undistort_corners(proj.reshape(-1, 2), K, D)
    assert out.shape == (1, 2)
    assert np.allclose(out, [[0.4, 0.2]], atol=1e-6)


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL PASSED")
