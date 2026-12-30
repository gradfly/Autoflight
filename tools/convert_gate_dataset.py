"""Convert public / real gate-corner annotations into the unified JSONL format.

Unified format (consumed by GateCornerDataset & tools/train_detector.py):
  {"image": "<rel filename>", "width": W, "height": H,
   "corners": [[x,y] x4],   # distorted pixels, order [TL,TR,BR,BL]
   "visible": [0/1 x4],
   "bbox": [x1,y1,x2,y2],
   "source": "tii"|"monoracegate"|"real"}

Supported inputs:
  - csv: generic wide CSV with columns
      image,width,height, x0,y0,x1,y1,x2,y2,x3,y3, v0,v1,v2,v3
    (optional bbox_x1,bbox_y1,bbox_x2,bbox_y2; derived from corners if absent)
  - tii / monoracegate: maps the public dataset's corner fields into the same
    schema. Column names differ by dataset release; pass --map to override, and
    VERIFY corner ordering [TL,TR,BR,BL] against your actual download (the
    biggest silent failure mode is TL/TR/BR/BL permutation -> PnP garbage).

Usage:
  python tools/convert_gate_dataset.py --in raw.csv --out data/gate_tii/annotations.jsonl \
      --source tii --image-root data/gate_tii
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# Default column-name guesses for public datasets (verify against actual files!)
SCHEMAS = {
    "csv": {
        "image": "image", "width": "width", "height": "height",
        "corners": ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"],
        "visible": ["v0", "v1", "v2", "v3"],
    },
    # TII drone-racing-dataset: 4 corners + visibility + bbox
    "tii": {
        "image": "image", "width": "width", "height": "height",
        "corners": ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"],
        "visible": ["vis1", "vis2", "vis3", "vis4"],
    },
    # MonoRaceGate: precise 4 inner corners (corner.csv)
    "monoracegate": {
        "image": "image", "width": "width", "height": "height",
        "corners": ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"],
        "visible": None,  # all visible unless a visibility column is mapped
    },
}


def convert_csv(in_path: str | Path, out_path: str | Path, source: str,
                schema: dict | None = None,
                default_size: tuple[int, int] | None = None) -> int:
    schema = schema or SCHEMAS[source]
    rows = []
    with open(in_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for r in reader:
            ckeys = schema["corners"]
            if not all(k in fields for k in ckeys):
                raise ValueError(f"missing corner columns {ckeys}; available {fields}")
            corners = [[float(r[ckeys[2 * k]]), float(r[ckeys[2 * k + 1]])]
                       for k in range(4)]
            vkeys = schema.get("visible")
            if vkeys and all(k in fields for k in vkeys):
                visible = [int(float(r[k]) > 0.5) for k in vkeys]
            else:
                visible = [1, 1, 1, 1]
            all_pts = [corners[k] for k in range(4) if visible[k]]
            if not all_pts:
                continue
            if all(k in fields for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")):
                bbox = [float(r["bbox_x1"]), float(r["bbox_y1"]),
                        float(r["bbox_x2"]), float(r["bbox_y2"])]
            else:
                bbox = [min(p[0] for p in all_pts), min(p[1] for p in all_pts),
                        max(p[0] for p in all_pts), max(p[1] for p in all_pts)]
            w = float(r[schema["width"]]) if schema["width"] in fields else (
                default_size[0] if default_size else None)
            h = float(r[schema["height"]]) if schema["height"] in fields else (
                default_size[1] if default_size else None)
            if w is None or h is None:
                raise ValueError("width/height missing: pass --default-size WxH")
            rows.append({
                "image": r[schema["image"]],
                "width": w, "height": h,
                "corners": corners, "visible": visible, "bbox": bbox,
                "source": source,
            })
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def convert_tii_labels(label_root: str | Path, image_root: str | Path,
                       out_path: str | Path,
                       size: tuple[int, int] = (640, 480)) -> int:
    """Convert TII drone-racing-dataset labels_flight-*/*.txt into unified JSONL.

    Each line: "0 cx cy w h tlx tly tlv trx try trv brx bry brv blx bly blv"
    All coords normalized [0,1], corner order [TL,TR,BR,BL], visibility 0=outside
    image bounds, 2=inside. One TXT per image (TXT stem == image stem, .jpg).
    Returns number of emitted records (one per image containing >=1 gate).
    """
    label_root, image_root = Path(label_root), Path(image_root)
    W, H = float(size[0]), float(size[1])
    rows = []
    for txt in sorted(label_root.glob("*.txt")):
        img = image_root / (txt.stem + ".jpg")
        if not img.exists():
            img = image_root / (txt.stem + ".png")
        if not img.exists():
            continue
        gates = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 17:
                continue
            vals = [float(x) for x in p[:17]]
            # vals[0] is class 0; bbox cx,cy,w,h in [1:5]; 4x (x,y,v) in [5:17]
            corners = [[vals[5 + 3 * k] * W, vals[6 + 3 * k] * H] for k in range(4)]
            vis = [int(vals[7 + 3 * k] >= 1.5) for k in range(4)]
            cx, cy, bw, bh = vals[1] * W, vals[2] * H, vals[3] * W, vals[4] * H
            bbox = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            gates.append((corners, vis, bbox))
        if not gates:
            continue
        # If multiple gates appear, keep the one with the most visible corners
        # (largest on-screen area as tiebreak), since our contract is 4 corners
        # of a single gate per record.
        corners, vis, bbox = max(
            gates, key=lambda g: (sum(g[1]),
                                  (g[2][2] - g[2][0]) * (g[2][3] - g[2][1])))
        rows.append({
            "image": img.name, "width": W, "height": H,
            "corners": corners, "visible": vis, "bbox": bbox,
            "source": "tii",
        })
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def convert_monoracegate_corners(corners_csv: str | Path, image_root: str | Path,
                                 out_path: str | Path,
                                 size: tuple[int, int] | None = None) -> int:
    """Convert MonoRaceGate corner.csv into unified JSONL.

    No header; each line: "img.png, TLx,TLy, TRx,TRy, BRx,BRy, BLx,BLy" in pixels,
    corner order [TL,TR,BR,BL] (verified against tudelft/MonoRaceGate README).
    If size is None, read (W,H) from each image via cv2.
    """
    import cv2

    corners_csv, image_root = Path(corners_csv), Path(image_root)
    rows = []
    for line in corners_csv.read_text(encoding="utf-8").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9:
            continue
        img = image_root / p[0]
        if not img.exists():
            continue
        if size is None:
            im = cv2.imread(str(img))
            if im is None:
                continue
            h, w = im.shape[:2]
        else:
            w, h = size
        v = [float(x) for x in p[1:9]]
        corners = [[v[2 * k], v[2 * k + 1]] for k in range(4)]
        vis = [int(0 <= c[0] < w and 0 <= c[1] < h) for c in corners]
        pts = [corners[k] for k in range(4) if vis[k]]
        bbox = [min(q[0] for q in pts), min(q[1] for q in pts),
                max(q[0] for q in pts), max(q[1] for q in pts)] if pts else [0, 0, 0, 0]
        rows.append({
            "image": p[0], "width": w, "height": h,
            "corners": corners, "visible": vis, "bbox": bbox,
            "source": "monoracegate",
        })
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=list(SCHEMAS.keys()) +
                    ["tii_txt", "monoracegate_corners"], default="csv")
    ap.add_argument("--default-size", default=None, help="WxH if labels lack size")
    ap.add_argument("--image-root", default=None,
                    help="image directory (annotations store filenames relative to it)")
    ap.add_argument("--label-root", default=None,
                    help="TII labels_flight-* directory (for --source tii_txt)")
    args = ap.parse_args()
    size = tuple(map(int, args.default_size.lower().split("x"))) if args.default_size else None

    if args.source == "tii_txt":
        if not args.label_root or not args.image_root:
            ap.error("--source tii_txt requires --label-root and --image-root")
        n = convert_tii_labels(args.label_root, args.image_root, args.out,
                               size=size or (640, 480))
    elif args.source == "monoracegate_corners":
        if not args.image_root:
            ap.error("--source monoracegate_corners requires --image-root")
        n = convert_monoracegate_corners(args.in_path, args.image_root, args.out, size=size)
    else:
        if not args.in_path:
            ap.error("--in required for this --source")
        n = convert_csv(args.in_path, args.out, args.source, default_size=size)
    print(f"converted {n} rows -> {args.out} (source={args.source})")
    print("VERIFY: corner order [TL,TR,BR,BL] and inner-corner convention "
          "against your dataset before training; a permutation breaks PnP.")


if __name__ == "__main__":
    main()
