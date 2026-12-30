"""Train the 4-corner gate detector (plan §3: synthetic pretrain -> real fine-tune).

Examples:
  # 1) generate synthetic data using the calibrated C03 camera (default config/camera_c03.yaml)
  python tools/train_detector.py --gen-synth 800 --synth-dir data/gate_synth \
      --camera config/camera_c03.yaml

  # 2) pretrain on synthetic (use 4:3 input matching the 640x480 C03 frame;
  #    CPU smoke: few epochs / small --gen-synth; on RTX use --epochs 60 and thousands of frames)
  python tools/train_detector.py --train data/gate_synth/annotations.jsonl \
      --width 480 --height 360 --epochs 5 --batch 16 --out data/logs/detector/synth

  # 3) fine-tune on real venue frames (P0, after calibration + 200-500 labeled frames)
  python tools/train_detector.py --train data/gate_real/annotations.jsonl \
      --init data/logs/detector/synth/last.pt --epochs 30 --out data/logs/detector/real

  # 4) evaluate corner px error + PnP pose error + detection rate
  python tools/train_detector.py --eval data/gate_synth/annotations.jsonl \
      --weights data/logs/detector/synth/last.pt

  # 5) export ONNX for ground-station deployment
  python tools/train_detector.py --export data/logs/detector/synth/last.pt \
      --onnx-out data/logs/detector/gate_detector.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from autoflight.perception import (
    CameraModel, RandomizeConfig, generate_dataset,
    GateCornerDetector, GateCornerNet, detector_loss,
)
from autoflight.perception.detector_data import (
    GateCornerDataset, load_records,
)
from autoflight.perception.gate_pnp import solve_gate_pose
from tools.calibrate_camera import undistort_corners


def _model_from_args(args) -> GateCornerNet:
    ch = tuple(int(x) for x in args.channels.split(","))
    return GateCornerNet(channels=ch, blocks=args.blocks)


def _camera_from_args(args) -> CameraModel:
    """Load calibrated camera (K/D + image_size) or fall back to placeholder."""
    if args.camera:
        cam = CameraModel.from_calibration_yaml(args.camera)
        print(f"camera: loaded calibrated intrinsics from {args.camera} "
              f"({cam.width}x{cam.height}, fx={cam.fx:.1f}, fy={cam.fy:.1f}, "
              f"D=[{cam.k1:.3f},{cam.k2:.3f},{cam.k3:.3f},{cam.k4:.3f}])")
        return cam
    print("camera: no --camera given, using placeholder CameraModel()")
    return CameraModel()


def cmd_gen_synth(args) -> None:
    cam = _camera_from_args(args)
    preset = {
        "focus": RandomizeConfig(dist_range_m=(1.2, 4.0),
                                 bearing_deg_range=(-15, 15),
                                 tilt_deg_range=(-15, 15),
                                 occlusion_prob=0.05, clutter_prob=0.5),
        "full": RandomizeConfig(),
    }[args.synth_preset]
    path = generate_dataset(args.gen_synth, args.synth_dir, seed=args.seed,
                            cam=cam, cfg=preset)
    print(f"generated {args.gen_synth} synthetic frames ({args.synth_preset}) -> {path}")


def cmd_train(args) -> None:
    records = load_records(args.train, args.image_dir)
    if len(records) < 4:
        raise RuntimeError(f"need >=4 annotated frames, got {len(records)}")
    size = (args.width, args.height)
    ds = GateCornerDataset(records, input_size=size, augment=True)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                        num_workers=0, drop_last=False)
    model = _model_from_args(args)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    for ep in range(1, args.epochs + 1):
        model.train()
        tot, parts = 0.0, {"heat": 0.0, "offset": 0.0, "obj": 0.0}
        for x, y in loader:
            net_out = model(x)
            loss, part = detector_loss(net_out, y, pos_weight=args.pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(x)
            for k in parts:
                parts[k] += part[k] * len(x)
        n = len(ds)
        rec = {"epoch": ep, "loss": tot / n, **{k: v / n for k, v in parts.items()}}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if ep % args.log_every == 0 or ep == args.epochs:
            print(f"[ep {ep:3d}/{args.epochs}] loss={rec['loss']:.4f} "
                  f"heat={rec['heat']:.4f} off={rec['offset']:.4f} "
                  f"obj={rec['obj']:.4f}", flush=True)

    torch.save({"model": model.state_dict(), "input_size": size,
                "channels": args.channels, "blocks": args.blocks,
                "epochs": args.epochs}, out_dir / "last.pt")
    print(f"saved -> {out_dir / 'last.pt'}")


def cmd_eval(args) -> None:
    records = load_records(args.eval, args.image_dir)
    det = GateCornerDetector(weights=args.weights,
                             input_size=(args.width, args.height),
                             device="cpu",
                             channels=tuple(int(x) for x in args.channels.split(",")),
                             blocks=args.blocks)
    cam = _camera_from_args(args)
    corner_errs, vis_tp, vis_n = [], 0, 0
    pose_center_errs, pose_normal_errs, pnp_ok = [], [], 0
    det_ok = 0
    for r in records:
        img = __import__("cv2").imread(r["_path"])
        if img is None:
            continue
        out = det.predict(img)
        gt = np.asarray(r["corners"], dtype=np.float32).reshape(4, 2)
        gt_vis = np.asarray(r["visible"], dtype=bool).reshape(4)
        err = np.linalg.norm(out.corners_px - gt, axis=1)
        corner_errs.extend(err[gt_vis].tolist())
        vis_tp += int(np.sum(out.visible[gt_vis]))
        vis_n += int(gt_vis.sum())
        det_ok += int(out.gate_present and np.all(out.visible))
        if args.pnp and np.all(gt_vis) and out.gate_present and np.all(out.visible):
            norm = undistort_corners(out.corners_px, cam.K, cam.D)
            pose = solve_gate_pose(norm, side_m=args.side_m)
            if pose.ok and "center_cam" in r:
                pnp_ok += 1
                pose_center_errs.append(float(np.linalg.norm(
                    pose.center_cam - np.asarray(r["center_cam"]))))
                n_gt = np.asarray(r["normal_cam"], dtype=float)
                n_gt /= np.linalg.norm(n_gt)
                pose_normal_errs.append(float(np.degrees(np.arccos(
                    np.clip(abs(np.dot(pose.normal_cam, n_gt)), -1, 1)))))

    ce = np.asarray(corner_errs)
    print(f"frames={len(records)}  corner_err_px mean={ce.mean():.2f} "
          f"p95={np.percentile(ce,95):.2f}  vis_recall={vis_tp/max(vis_n,1):.3f} "
          f"gate_det_rate={det_ok/max(len(records),1):.3f}")
    if args.pnp and pnp_ok:
        print(f"pnp solved={pnp_ok}  center_err_m mean={np.mean(pose_center_errs):.3f} "
              f"max={np.max(pose_center_errs):.3f}  "
              f"normal_err_deg mean={np.mean(pose_normal_errs):.2f} "
              f"max={np.max(pose_normal_errs):.2f}")


def cmd_export(args) -> None:
    model = _model_from_args(args)
    ckpt = torch.load(args.export, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.eval()
    W, H = args.width, args.height
    dummy = torch.zeros(1, 3, H, W)
    out = Path(args.onnx_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(model, dummy, str(out),
                          input_names=["image"], output_names=["heat", "offset"],
                          opset_version=12,
                          dynamic_axes={"image": {0: "batch"}})
    except (ModuleNotFoundError, ImportError) as e:
        raise RuntimeError(
            "ONNX export requires: pip install onnx onnxscript  "
            "(torch 2.9+ uses the new ONNX exporter)"
        ) from e
    print(f"exported ONNX -> {out} (input 1x3x{H}x{W}, outputs heat/offset)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-synth", type=int, default=0)
    ap.add_argument("--synth-dir", default="data/gate_synth")
    ap.add_argument("--synth-preset", choices=["focus", "full"], default="focus")
    ap.add_argument("--train", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--export", default=None)
    ap.add_argument("--onnx-out", default="data/logs/detector/gate_detector.onnx")
    ap.add_argument("--image-dir", default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="data/logs/detector/synth")
    ap.add_argument("--camera", default="config/camera_c03.yaml",
                    help="calibrated camera YAML used for synthetic generation and PnP eval")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--channels", default="24,40,64")
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--pos-weight", type=float, default=12.0,
                    help="heatmap positive weight (too high causes saturated false peaks)")
    ap.add_argument("--pnp", action="store_true", help="also evaluate PnP pose error")
    ap.add_argument("--side-m", type=float, default=0.6096)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.gen_synth:
        cmd_gen_synth(args)
    if args.train:
        cmd_train(args)
    if args.eval:
        cmd_eval(args)
    if args.export:
        cmd_export(args)
    if not any([args.gen_synth, args.train, args.eval, args.export]):
        ap.print_help()


if __name__ == "__main__":
    main()
