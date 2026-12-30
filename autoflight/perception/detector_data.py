"""Dataset and loss for the 4-corner gate detector (plan §3).

Shared annotation format (annotations.jsonl, one JSON per image):
  {"image": "<filename>", "width": W, "height": H,
   "corners": [[x,y] x4],   # distorted pixels, order [TL,TR,BR,BL]
   "visible": [0/1 x4],
   "bbox": [x1,y1,x2,y2],   # distorted pixels
   "source": "synthetic"|"real"|"tii"|"monoracegate", ...}

The same format is emitted by synthetic_gate.generate_dataset() and is the
target format for converting TII / MonoRaceGate public labels and for the
200-500 real venue fine-tune frames. Only cv2/numpy/torch are required.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Loss lives in gate_detector.py alongside the network definition.


def load_records(ann_path: str | Path, image_dir: str | Path | None = None) -> list[dict]:
    """Read annotations.jsonl and resolve absolute image paths."""
    ann = Path(ann_path)
    root = Path(image_dir) if image_dir else ann.parent
    records = []
    with ann.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["_path"] = str(root / r["image"])
            records.append(r)
    return records


def encode_target(record: dict) -> np.ndarray:
    """Build an OUT_DIM float32 training target from a record.

    Layout matches GateCornerNet output:
      [0:8]   corner normalized (x,y) in original frame [0,1]
      [8:12]  visibility 0/1
      [12:16] bbox normalized [x1,y1,x2,y2]
      [16]    objectness 1 if >=1 corner visible else 0
    """
    W, H = float(record["width"]), float(record["height"])
    corners = np.asarray(record["corners"], dtype=np.float32).reshape(4, 2)
    corners_norm = corners / np.array([W, H], dtype=np.float32)
    vis = np.asarray(record["visible"], dtype=np.float32).reshape(4)
    bbox = np.asarray(record["bbox"], dtype=np.float32).reshape(4)
    bbox_norm = bbox / np.array([W, H, W, H], dtype=np.float32)
    obj = 1.0 if vis.sum() >= 1 else 0.0
    return np.concatenate([corners_norm.reshape(-1), vis, bbox_norm, [obj]]).astype(np.float32)


class GateCornerDataset(Dataset):
    def __init__(self, records: list[dict],
                 input_size: tuple[int, int] = (320, 180),
                 augment: bool = False):
        self.records = records
        self.input_size = input_size  # (W, H)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.records[idx]
        img = cv2.imread(r["_path"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(r["_path"])
        W, H = self.input_size
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if self.augment:
            # photometric jitter only (geometry labels stay exact)
            f = img.astype(np.float32)
            f *= float(np.random.uniform(0.75, 1.25))
            f += float(np.random.uniform(-15, 15))
            f += np.random.normal(0, 4.0, size=f.shape).astype(np.float32)
            img = np.clip(f, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb.transpose(2, 0, 1))
        y = torch.from_numpy(encode_target(r))
        return x, y
