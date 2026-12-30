"""Interactive semi-automatic labeler for C03 real gate frames (640x480).

Produces the unified annotations.jsonl consumed by tools/train_detector.py:
  {"image": "<filename>", "width": 640, "height": 480,
   "corners": [[x,y] x4],   # distorted pixels, STRICT order [TL,TR,BR,BL]
   "visible": [0/1 x4],
   "bbox": [x1,y1,x2,y2],
   "source": "real"}

Why semi-automatic (not fully automatic):
  - The synthetic-pretrained detector does NOT transfer to these real frames
    (OSD + fisheye + real clutter), so it cannot be trusted for auto-labels.
  - These frames are a continuous flight recording: the strongest prior is
    FRAME-TO-FRAME PROPAGATION — each new frame starts from the previous
    confirmed 4 corners, and you only drag the points that moved.
  - A yellow-gate segmentation overlay helps locate the inner corners by eye;
    press G to also seed an initial guess from yellow line intersections.

Controls (focus the OpenCV window):
  Left-drag a corner   : move that corner
  1 / 2 / 3 / 4        : select corner TL / TR / BR / BL (highlighted)
  arrow keys           : nudge selected corner by 1px (Shift = 5px)
  Space / Enter        : save current frame and go NEXT
  A / D or , / .       : previous / next frame (saves current first)
  V                    : toggle visibility of selected corner (occluded/out of frame)
  Y                    : toggle yellow-gate overlay
  G                    : reseed corners from yellow segmentation guess
  R                    : reset current frame to propagated initial corners
  Q / Esc              : save current frame and quit

Resume: existing annotations.jsonl is loaded on startup; already-labeled frames
are shown and you can jump straight to the first untouched frame with `N`.

Usage:
  python tools/label_gate_corners.py --dir data/gate_real
  python tools/label_gate_corners.py --dir data/gate_real --scale 2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# corner index / color (BGR): TL, TR, BR, BL
CORNER_NAMES = ["TL", "TR", "BR", "BL"]
CORNER_COLORS = [(0, 0, 255), (0, 200, 255), (255, 0, 0), (255, 0, 255)]


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sort 4 arbitrary points into [TL,TR,BR,BL] using sum/diff ranking."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p[:, 0] + p[:, 1]      # TL smallest, BR largest
    d = p[:, 0] - p[:, 1]      # TR largest (x big, y small), BL smallest
    tl = int(np.argmin(s))
    br = int(np.argmax(s))
    rest = [i for i in range(4) if i not in (tl, br)]
    tr = max(rest, key=lambda i: d[i])
    bl = min(rest, key=lambda i: d[i])
    return p[[tl, tr, br, bl]]


def bbox_from_corners(corners: np.ndarray) -> list[float]:
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    return [float(c[:, 0].min()), float(c[:, 1].min()),
            float(c[:, 0].max()), float(c[:, 1].max())]


def make_record(image: str, width: int, height: int,
                corners: np.ndarray, visible: list[int]) -> dict:
    c = np.clip(np.asarray(corners, dtype=np.float32).reshape(4, 2),
                0.0, [width - 1, height - 1])
    return {
        "image": image,
        "width": int(width),
        "height": int(height),
        "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in c],
        "visible": [int(v) for v in visible],
        "bbox": [round(v, 2) for v in bbox_from_corners(c)],
        "source": "real",
    }


def load_annotations(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["image"]] = r
    return out


def save_annotations(path: Path, records: dict[str, dict]) -> None:
    """Atomic write sorted by image name to avoid corruption on crash."""
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for name in sorted(records):
            f.write(json.dumps(records[name], ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def yellow_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([18, 90, 90]), np.array([40, 255, 255]))


def guess_from_yellow(img: np.ndarray) -> np.ndarray | None:
    """Best-effort initial 4 corners from the largest yellow quadrilateral.

    Only a starting hint — gates are thin rods and multiple gates may appear,
    so ALWAYS inspect and refine manually. Returns [TL,TR,BR,BL] in pixels or
    None if no confident yellow structure exists.
    """
    m = yellow_mask(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 400:
        return None
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    return order_corners(box)


def _overlay(img: np.ndarray, corners: np.ndarray, visible: list[int],
             selected: int, show_yellow: bool) -> np.ndarray:
    vis = img.copy()
    if show_yellow:
        m = yellow_mask(img)
        color = np.zeros_like(vis)
        color[:, :, 1] = m  # green tint on yellow pixels
        vis = cv2.addWeighted(vis, 1.0, color, 0.35, 0)
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    # draw polygon of visible corners
    pts = np.array([c[i] for i in range(4) if visible[i]], dtype=np.int32)
    if len(pts) >= 2:
        cv2.polylines(vis, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
    for i in range(4):
        x, y = int(round(c[i, 0])), int(round(c[i, 1]))
        col = CORNER_COLORS[i] if visible[i] else (90, 90, 90)
        rad = 9 if i == selected else 6
        cv2.circle(vis, (x, y), rad, col, 2 if i == selected else -1, cv2.LINE_AA)
        cv2.putText(vis, f"{i+1}:{CORNER_NAMES[i]}", (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    hud = ("[1-4]select  drag/arrows:move  [V]vis  [Space]save+next  "
           "[A/D]prev/next  [Y]yellow  [G]guess  [R]reset  [N]next-todo  [Q]quit")
    cv2.putText(vis, hud, (4, vis.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.36, (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def run_gui(paths: list[str], ann_path: Path, scale: int = 1,
            seed_path: Path | None = None) -> None:
    records = load_annotations(ann_path)
    seeds = load_annotations(seed_path) if seed_path else {}
    W, H = 640, 480
    # default initial corners: a centered box; gets replaced by propagation/guess
    default_corners = np.array([[220, 150], [420, 150], [420, 330], [220, 330]],
                               dtype=np.float32)

    state = {"idx": 0, "corners": default_corners.copy(),
             "visible": [1, 1, 1, 1], "selected": 0,
             "show_yellow": True, "dragging": -1, "dirty": False}
    win = "Gate Corner Labeler"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def load_frame(idx: int, propagate: bool = True) -> None:
        name = Path(paths[idx]).name
        state["idx"] = idx
        if name in records:
            r = records[name]
            state["corners"] = np.asarray(r["corners"], dtype=np.float32).reshape(4, 2).copy()
            state["visible"] = [int(v) for v in r["visible"]]
        else:
            # frame-to-frame propagation: nearest earlier annotated frame
            prior = None
            for j in range(idx - 1, -1, -1):
                pname = Path(paths[j]).name
                if pname in records and sum(records[pname]["visible"]) == 4:
                    prior = records[pname]
                    break
            seed_name = name  # seeds are keyed either by full name or stem
            seed = seeds.get(seed_name) or seeds.get(Path(seed_name).stem)
            if seed is not None and sum(seed["visible"]) == 4:
                # refined-detector pseudo-label is the strongest initial guess
                state["corners"] = np.asarray(seed["corners"], dtype=np.float32).reshape(4, 2).copy()
                state["visible"] = [1, 1, 1, 1]
            elif prior is not None and propagate:
                state["corners"] = np.asarray(prior["corners"], dtype=np.float32).reshape(4, 2).copy()
                state["visible"] = [1, 1, 1, 1]
            else:
                guess = guess_from_yellow(cv2.imread(paths[idx]))
                state["corners"] = guess.copy() if guess is not None else default_corners.copy()
                state["visible"] = [1, 1, 1, 1]
        state["dirty"] = False

    def save_current() -> None:
        name = Path(paths[state["idx"]]).name
        records[name] = make_record(name, W, H, state["corners"], state["visible"])
        save_annotations(ann_path, records)
        state["dirty"] = False

    def mouse(event, x, y, flags, param) -> None:
        x, y = x / scale, y / scale
        if event == cv2.EVENT_LBUTTONDOWN:
            c = state["corners"]
            d = np.linalg.norm(c - np.array([x, y], dtype=np.float32), axis=1)
            k = int(np.argmin(d))
            if d[k] < 22:
                state["selected"] = k
                state["dragging"] = k
                c[k] = [x, y]
                state["dirty"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"] >= 0:
            state["corners"][state["dragging"]] = [x, y]
            state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = -1

    cv2.setMouseCallback(win, mouse)
    load_frame(0)

    while True:
        idx = state["idx"]
        img = cv2.imread(paths[idx])
        if img is None:
            state["idx"] = min(idx + 1, len(paths) - 1)
            continue
        if img.shape[1] != W or img.shape[0] != H:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        vis = _overlay(img, state["corners"], state["visible"],
                       state["selected"], state["show_yellow"])
        if scale != 1:
            vis = cv2.resize(vis, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
        name = Path(paths[idx]).name
        done = "OK" if name in records else "TODO"
        cv2.setWindowTitle(win, f"[{idx+1}/{len(paths)}] {done} {name}")
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord("q"), 27):  # Q / Esc
            if state["dirty"]:
                save_current()
            break
        elif key in (ord(" "), 13):  # Space / Enter: save + next
            save_current()
            state["idx"] = min(idx + 1, len(paths) - 1)
            load_frame(state["idx"])
        elif key in (ord("d"), ord(".")):  # next (save first)
            if state["dirty"]:
                save_current()
            state["idx"] = min(idx + 1, len(paths) - 1)
            load_frame(state["idx"])
        elif key in (ord("a"), ord(",")):  # prev (save first)
            if state["dirty"]:
                save_current()
            state["idx"] = max(idx - 1, 0)
            load_frame(state["idx"])
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            state["selected"] = key - ord("1")
        elif key in (82, 84, 81, 83, 0x82, 0x84, 0x81, 0x83):  # arrow keys
            arrow = key & 0xFF
            step = 1
            k = state["selected"]
            dx, dy = {82: (0, -1), 84: (0, 1), 81: (-1, 0), 83: (1, 0)}.get(
                arrow, (0, 0))
            state["corners"][k] += np.array([dx * step, dy * step], dtype=np.float32)
            state["dirty"] = True
        elif key == ord("v"):
            k = state["selected"]
            state["visible"][k] = 0 if state["visible"][k] else 1
            state["dirty"] = True
        elif key == ord("y"):
            state["show_yellow"] = not state["show_yellow"]
        elif key == ord("g"):
            guess = guess_from_yellow(img)
            if guess is not None:
                state["corners"] = guess
                state["visible"] = [1, 1, 1, 1]
                state["dirty"] = True
        elif key == ord("r"):
            load_frame(idx, propagate=True)
        elif key == ord("n"):  # jump to first unlabeled frame
            for j in range(len(paths)):
                if Path(paths[j]).name not in records:
                    state["idx"] = j
                    load_frame(j)
                    break

    cv2.destroyAllWindows()
    print(f"saved {len(load_annotations(ann_path))}/{len(paths)} labels -> {ann_path}")


def _shift_held() -> bool:
    # cv2 has no portable modifier query on all builds; keep arrow nudge at 1px.
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/gate_real")
    ap.add_argument("--ann", default=None, help="annotations path (default: <dir>/annotations.jsonl)")
    ap.add_argument("--scale", type=int, default=1, help="display magnification (1 or 2)")
    ap.add_argument("--ext", default="jpg")
    ap.add_argument("--seed", default=None,
                    help="pseudo-label annotations.jsonl to seed initial corners")
    args = ap.parse_args()

    d = Path(args.dir)
    paths = sorted(glob.glob(str(d / f"*.{args.ext}")))
    if not paths:
        raise SystemExit(f"no *.{args.ext} in {d}; run tools/prepare_gate_real.py first")
    ann_path = Path(args.ann) if args.ann else d / "annotations.jsonl"
    run_gui(paths, ann_path, scale=args.scale,
            seed_path=Path(args.seed) if args.seed else None)


if __name__ == "__main__":
    main()
