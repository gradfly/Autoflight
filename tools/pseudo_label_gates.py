"""Batch-generate initial 4-corner pseudo-labels using a fine-tuned detector.

Part of the semi-automatic loop:
  1. Manually label ~60-100 diverse frames with tools/label_gate_corners.py ->
     data/gate_real/annotations.jsonl (seed set)
  2. Fine-tune pretrain_c03 on that seed set ->
     python tools/train_detector.py --train data/gate_real/annotations.jsonl \
         --init data/logs/detector/pretrain_c03/last.pt --epochs 30 \
         --width 480 --height 360 --out data/logs/detector/real_seed
  3. Batch-infer ALL 579 frames ->
     python tools/pseudo_label_gates.py --weights data/logs/detector/real_seed/last.pt
  4. Refine: python tools/label_gate_corners.py --dir data/gate_real \
         --seed data/gate_real/pseudo_labels.jsonl
     The labeler starts each frame from the pseudo-label; you only drag the
     corners that are wrong, then press Space. Low-confidence frames are listed
     first so you can prioritise them.
  5. Train the final detector on the verified annotations.jsonl.

Only frames with all 4 corners confidently visible are emitted as seeds; others
are left for frame-to-frame propagation / manual labeling in the GUI.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoflight.perception import GateCornerDetector
from tools.label_gate_corners import make_record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/gate_real")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None, help="default <dir>/pseudo_labels.jsonl")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--ext", default="jpg")
    args = ap.parse_args()

    d = Path(args.dir)
    paths = sorted(glob.glob(str(d / f"*.{args.ext}")))
    out = Path(args.out) if args.out else d / "pseudo_labels.jsonl"
    det = GateCornerDetector(weights=args.weights,
                             input_size=(args.width, args.height), device="cpu")

    rows = []
    for p in paths:
        name = Path(p).name
        img = cv2.imread(p)
        if img is None:
            continue
        out_det = det.predict(img)
        conf = float(out_det.vis_conf.min())
        if not (out_det.gate_present and np.all(out_det.visible)
                and conf >= args.min_conf):
            continue
        r = make_record(name, img.shape[1], img.shape[0],
                        out_det.corners_px, [1, 1, 1, 1])
        r["pseudo_conf"] = round(conf, 3)
        rows.append((conf, r))

    # Lowest-confidence seeds first so the human corrects the riskiest frames early.
    rows.sort(key=lambda t: t[0])
    with out.open("w", encoding="utf-8") as f:
        for _, r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    confs = np.array([c for c, _ in rows]) if rows else np.array([0.0])
    print(f"pseudo-labeled {len(rows)}/{len(paths)} frames -> {out} "
          f"(min-conf={args.min_conf}, conf p10={np.percentile(confs,10):.2f} "
          f"median={np.median(confs):.2f})")
    print("NEXT: python tools/label_gate_corners.py --dir data/gate_real "
          f"--seed {out}  (drag to fix, Space to accept)")


if __name__ == "__main__":
    main()
