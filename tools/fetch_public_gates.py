"""One-shot download + conversion of public gate-corner datasets.

Run this on a machine with fast GitHub access (the CDN is ~30-60 KB/s on some
networks, where a full download is impractical). Uses curl for robust streaming
and Python's zipfile for extraction, then converts to the unified annotations
format consumed by tools/train_detector.py.

Datasets (CC BY 4.0):
  - tudelft/MonoRaceGate  : season1.zip (~212 MB), precise 4 inner corners
                            corner.csv [TL,TR,BR,BL] in pixels.
  - tii-racing/drone-racing-dataset v3.0.0: autonomous_zipchunk0{1,2,3}
                            (~5 GB total), labels_flight-*/*.txt normalized
                            [TL,TR,BR,BL] with visibility 0=out / 2=in.

Usage:
  python tools/fetch_public_gates.py --which monoracegate
  python tools/fetch_public_gates.py --which tii
  python tools/fetch_public_gates.py --which both

After conversion, verify corner order visually on a few samples before training:
  python tools/train_detector.py --eval data/gate_monoracegate/annotations.jsonl \
      --weights <ckpt> --camera config/camera_c03.yaml --pnp
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.convert_gate_dataset import (
    convert_tii_labels, convert_monoracegate_corners,
)

MGR_URL = "https://github.com/tudelft/MonoRaceGate/releases/download/v1.0.0/season1.zip"
TII_URL = "https://github.com/tii-racing/drone-racing-dataset/releases/download/v3.0.0/autonomous_zipchunk{num}"


def _curl_download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[get] {url}\n   -> {dst}", flush=True)
    subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(dst), url],
                   check=True)


def _unzip(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(dst)
    print(f"[unzip] {src} -> {dst}", flush=True)


def fetch_monoracegate(root: Path) -> None:
    raw = root / "raw" / "monoracegate"
    zip_path = raw / "season1.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 200_000_000:
        _curl_download(MGR_URL, zip_path)
    ext = raw / "season1"
    if not ext.exists():
        _unzip(zip_path, ext)
    # season1.zip contains per-sequence folders: data/<seq>/{corners.csv,img_*.png}
    out_dir = root / "gate_monoracegate"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_files = []
    for corners_csv in sorted(ext.rglob("corners.csv")):
        seq = corners_csv.parent.name
        img_root = corners_csv.parent
        out = out_dir / f"{seq}.jsonl"
        n = convert_monoracegate_corners(corners_csv, img_root, out)
        print(f"[convert] MonoRaceGate {seq}: {n} rows -> {out}", flush=True)
        if n:
            ann_files.append(out)
    if ann_files:
        merged = out_dir / "annotations.jsonl"
        with merged.open("w", encoding="utf-8") as f:
            for p in ann_files:
                f.write(p.read_text(encoding="utf-8"))
        print(f"[merged] {len(ann_files)} sequences -> {merged}", flush=True)


def fetch_tii(root: Path) -> None:
    raw = root / "raw" / "tii"
    chunks = []
    for num in ("01", "02", "03"):
        c = raw / f"autonomous_zipchunk{num}"
        if not c.exists() or c.stat().st_size < 900_000_000:
            _curl_download(TII_URL.format(num=num), c)
        chunks.append(c)
    full_zip = raw / "autonomous.zip"
    if not full_zip.exists():
        with full_zip.open("wb") as out:
            for c in chunks:
                with c.open("rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        out.write(block)
        print(f"[cat] -> {full_zip}", flush=True)
    ext = raw / "autonomous"
    if not ext.exists():
        _unzip(full_zip, raw)
    # Each flight folder has camera_flight-*.zip and labels_flight-*.zip
    for flight_zip in sorted(ext.rglob("*.zip")):
        _unzip(flight_zip, flight_zip.parent)
    out_dir = root / "gate_tii"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_files = []
    for labels_dir in sorted(ext.rglob("labels_flight-*")):
        if not labels_dir.is_dir():
            continue
        flight = labels_dir.name.replace("labels_", "")
        cam_dir = labels_dir.parent / f"camera_{flight}"
        if not cam_dir.is_dir():
            continue
        out = out_dir / f"{flight}.jsonl"
        n = convert_tii_labels(labels_dir, cam_dir, out, size=(640, 480))
        print(f"[convert] TII {flight}: {n} rows -> {out}", flush=True)
        if n:
            ann_files.append(out)
    if ann_files:
        merged = out_dir / "annotations.jsonl"
        with merged.open("w", encoding="utf-8") as f:
            for p in ann_files:
                f.write(p.read_text(encoding="utf-8"))
        print(f"[merged] {len(ann_files)} flights -> {merged}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["monoracegate", "tii", "both"], default="both")
    ap.add_argument("--root", default=".", help="project root containing data/")
    args = ap.parse_args()
    root = Path(args.root)
    if args.which in ("monoracegate", "both"):
        fetch_monoracegate(root)
    if args.which in ("tii", "both"):
        fetch_tii(root)
    print("DONE. Verify corner order [TL,TR,BR,BL] on sample frames before training.")


if __name__ == "__main__":
    main()
