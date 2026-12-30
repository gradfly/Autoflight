"""Offline self-tests for the P2 gate-corner detection pipeline (no hardware)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from autoflight.perception import (
    CameraModel, RandomizeConfig, generate_sample, sample_to_record,
    GateCornerNet, GateCornerDetector, Detection, decode_output, detector_loss,
    load_records, encode_target, GateCornerDataset, solve_gate_pose, GatePose,
)
from tools.calibrate_camera import undistort_corners


def test_synthetic_geometry_matches_pnp():
    """True corners -> undistort -> IPPE_SQUARE recovers exact center & normal."""
    cam, cfg = CameraModel(), RandomizeConfig()
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = generate_sample(cam, cfg, rng)
        norm = undistort_corners(s.corners_px, cam.K, cam.D)
        pose = solve_gate_pose(norm, side_m=cfg.side_m)
        assert pose.ok, pose.reason
        assert np.linalg.norm(pose.center_cam - s.center_cam) < 1e-3
        assert np.degrees(np.arccos(np.clip(
            abs(np.dot(pose.normal_cam, s.normal_cam)), -1, 1))) < 0.5


def test_corner_order_and_visibility_gt():
    """GT corners ordered [TL,TR,BR,BL]: TL.x<TR.x, TL.y<BL.y; occlusion flips flags."""
    cam, cfg = CameraModel(), RandomizeConfig(dist_range_m=(1.5, 4.0),
                                              bearing_deg_range=(-8, 8),
                                              occlusion_prob=0.0)
    s = generate_sample(cam, cfg, np.random.default_rng(1))
    c = s.corners_px
    assert c[0, 0] < c[1, 0] and c[3, 0] < c[2, 0]   # TL<TR, BL<BR in x
    assert c[0, 1] < c[3, 1] and c[1, 1] < c[2, 1]   # TL<BL, TR<BR in y
    assert bool(np.all(s.visible))


def test_record_and_dataset_roundtrip(tmp_dir=None):
    """annotations.jsonl -> load_records -> encode_target layout is consistent."""
    import json
    import tempfile

    cam, cfg = CameraModel(), RandomizeConfig()
    s = generate_sample(cam, cfg, np.random.default_rng(2))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        cv2.imwrite(str(p / "g.png"), s.image)
        rec = sample_to_record(s, "g.png")
        (p / "annotations.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        records = load_records(p / "annotations.jsonl")
        assert len(records) == 1
        y = encode_target(records[0])
        assert y.shape == (17,)
        ds = GateCornerDataset(records, input_size=(320, 180))
        x, y2 = ds[0]
        assert x.shape == (3, 180, 320)
        assert np.allclose(y, y2.numpy() if isinstance(y2, torch.Tensor) else y2)


def test_model_forward_and_loss_shapes():
    """Network outputs heat(4,h,w)+offset(8,h,w); loss finite & differentiable."""
    m = GateCornerNet()
    x = torch.rand(2, 3, 180, 320)
    y = torch.zeros(2, 17)
    y[:, 0:8] = 0.5
    y[:, 8:12] = 1.0
    y[:, 16] = 1.0
    out = m(x)
    assert out["heat"].shape == (2, 4, 45, 80)
    assert out["offset"].shape == (2, 8, 45, 80)
    loss, part = detector_loss(out, y)
    assert torch.isfinite(loss)
    assert set(part.keys()) == {"heat", "offset", "obj"}
    loss.backward()
    assert any(p.grad is not None for p in m.parameters())


def test_decode_output_order_and_scale():
    """Perfect heat/offset decode recovers expected normalized corners."""
    h, w = 45, 80
    heat = np.full((4, h, w), -8.0, dtype=np.float32)
    offset = np.zeros((4, 2, h, w), dtype=np.float32)
    expected = np.array([[0.2, 0.3], [0.8, 0.3], [0.8, 0.7], [0.2, 0.7]])
    for k, (u, v) in enumerate(expected):
        cx, cy = int(u * w - 0.5), int(v * h - 0.5)
        heat[k, cy, cx] = 5.0
    det = decode_output(heat, offset, 640, 360)
    assert det.gate_present and bool(np.all(det.visible))
    got = det.corners_px / np.array([640, 360])
    assert np.allclose(got, expected, atol=0.03)


def test_detector_detect_and_solve_contract():
    """Untrained detector returns valid Detection + GatePose objects (no crash)."""
    cam = CameraModel(width=320, height=180, fx=130, fy=130, cx=160, cy=90)
    s = generate_sample(cam, RandomizeConfig(), np.random.default_rng(3))
    det = GateCornerDetector(input_size=(320, 180))
    d, pose = det.detect_and_solve(s.image, cam.K, cam.D)
    assert isinstance(d, Detection) and d.corners_px.shape == (4, 2)
    assert isinstance(pose, GatePose)


def test_convert_tii_labels():
    """TII TXT (normalized, visibility 0/2) -> unified [TL,TR,BR,BL] px."""
    import tempfile
    from tools.convert_gate_dataset import convert_tii_labels

    with tempfile.TemporaryDirectory() as d:
        lbl, img = Path(d) / "labels", Path(d) / "imgs"
        lbl.mkdir(); img.mkdir()
        # cx=.5 cy=.5 w=.5 h=.5 ; corners TL,TR,BR,BL normalized
        line = "0 0.5 0.5 0.5 0.5  0.25 0.25 2  0.75 0.25 2  0.75 0.75 0  0.25 0.75 2"
        (lbl / "frame_000.txt").write_text(line, encoding="utf-8")
        np.zeros((480, 640, 3), np.uint8)
        cv2.imwrite(str(img / "frame_000.jpg"), np.zeros((480, 640, 3), np.uint8))
        out = Path(d) / "annotations.jsonl"
        n = convert_tii_labels(lbl, img, out, size=(640, 480))
        assert n == 1
        import json
        r = json.loads(out.read_text(encoding="utf-8").strip())
        assert r["visible"] == [1, 1, 0, 1]
        assert np.allclose(r["corners"], [[160, 120], [480, 120], [480, 360], [160, 360]])
        assert np.allclose(r["bbox"], [160, 120, 480, 360])


def test_convert_monoracegate_corners():
    """MonoRaceGate corner.csv (px, no header, TL,TR,BR,BL) -> unified JSONL."""
    import tempfile
    import json
    from tools.convert_gate_dataset import convert_monoracegate_corners

    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "imgs"
        img.mkdir()
        cv2.imwrite(str(img / "img_1.png"), np.zeros((480, 640, 3), np.uint8))
        csv = Path(d) / "corners.csv"
        csv.write_text("img_1.png,100,80,540,85,550,400,90,395\n", encoding="utf-8")
        out = Path(d) / "annotations.jsonl"
        n = convert_monoracegate_corners(csv, img, out)
        assert n == 1
        r = json.loads(out.read_text(encoding="utf-8").strip())
        assert r["visible"] == [1, 1, 1, 1]
        assert np.allclose(r["corners"], [[100, 80], [540, 85], [550, 400], [90, 395]])


def test_labeler_logic():
    """Corner ordering, bbox, atomic annotation roundtrip, resize modes."""
    import tempfile
    import json
    from tools.label_gate_corners import (
        order_corners, bbox_from_corners, make_record,
        load_annotations, save_annotations,
    )
    from tools.prepare_gate_real import resize_frame

    raw = np.array([[420, 330], [220, 150], [420, 150], [220, 330]], np.float32)
    o = order_corners(raw)
    assert np.allclose(o, [[220, 150], [420, 150], [420, 330], [220, 330]])
    assert bbox_from_corners(o) == [220.0, 150.0, 420.0, 330.0]
    r = make_record("a.jpg", 640, 480, o, [1, 1, 1, 1])
    assert r["source"] == "real" and r["width"] == 640
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "annotations.jsonl"
        save_annotations(p, {"a.jpg": r, "b.jpg": make_record("b.jpg", 640, 480, o, [1, 0, 1, 1])})
        got = load_annotations(p)
        assert set(got) == {"a.jpg", "b.jpg"}
        assert got["b.jpg"]["visible"] == [1, 0, 1, 1]
    im = np.zeros((1080, 1920, 3), np.uint8)
    assert resize_frame(im, (640, 480), "stretch").shape == (480, 640, 3)
    assert resize_frame(im, (640, 480), "crop").shape == (480, 640, 3)
    assert resize_frame(im, (640, 480), "fit").shape == (480, 640, 3)


if __name__ == "__main__":
    names = [n for n in dir() if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print("PASS", n)
    print("ALL", len(names), "PASSED")
