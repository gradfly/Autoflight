"""4-inner-corner gate detector + detect->PnP pipeline (plan §3).

Contract (aligned with gate_pnp & synthetic_gate):
  - Input: distorted BGR frame from the C03 160-deg fisheye camera.
  - Output: 4 inner corners in DISTORTED pixel coordinates, order [TL, TR, BR, BL]
    viewed along -normal, plus per-corner visibility confidence and gate presence.
  - ``GateCornerDetector.detect_and_solve()`` undistorts only those 4 corners and
    calls ``solve_gate_pose`` for gate center/normal in camera frame.

Architecture (CenterNet-style keypoint head, stride 4):
  - Compact conv backbone -> 4 corner heatmaps + 8 sub-cell offset maps.
  - Each visible corner has a 2D Gaussian heat target; decode = argmax(heat)
    + predicted offset -> sub-pixel corner in normalized [0,1] frame coords.
  - This preserves spatial precision that global-pooling coordinate regression
    loses, and matches the "YOLO + 4 corner keypoints" plan while staying tiny
    enough for ONNX deployment on the ground-station PC.

NOTE: corner ordering and ``detect_inner_corners=True`` must match the mocap
survey (config/air65.yaml). Pre-train on synthetic + public gate datasets, then
fine-tune on 200-500 real venue frames (P0).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gate_pnp import GatePose, solve_gate_pose
from tools.calibrate_camera import undistort_corners


class _ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class GateCornerNet(nn.Module):
    """Stride-4 keypoint heatmap + offset network for 4 gate inner corners.

    Forward returns dict:
      heat   (B, 4, h, w)  logits, one Gaussian peak per visible corner
      offset (B, 8, h, w)  (dx, dy) sub-cell offset for each of 4 corners
    where h = H/4, w = W/4.
    """

    def __init__(self, channels: tuple[int, ...] = (24, 40, 64),
                 blocks: int = 1):
        super().__init__()
        c0, c1, c2 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0), nn.SiLU(inplace=True),
            nn.Conv2d(c0, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.SiLU(inplace=True),
        )
        mid = [_ResBlock(c1) for _ in range(blocks)]
        self.mid = nn.Sequential(*mid) if mid else nn.Identity()
        self.head_conv = nn.Sequential(
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2), nn.SiLU(inplace=True),
        )
        self.heat = nn.Conv2d(c2, 4, 1)
        self.offset = nn.Conv2d(c2, 8, 1)
        # Initialize heat bias so background dominates at start
        nn.init.constant_(self.heat.bias, -2.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.head_conv(self.mid(self.stem(x)))  # stride 4
        return {"heat": self.heat(f), "offset": self.offset(f)}


def make_heat_target(corners_norm: torch.Tensor, vis: torch.Tensor,
                     h: int, w: int, sigma: float = 2.0) -> torch.Tensor:
    """Build (B, 4, h, w) Gaussian heat targets from normalized corner coords."""
    B = corners_norm.shape[0]
    target = torch.zeros((B, 4, h, w), dtype=torch.float32, device=corners_norm.device)
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    ys = ys.float().to(corners_norm.device)
    xs = xs.float().to(corners_norm.device)
    for k in range(4):
        cx = corners_norm[:, k, 0] * w - 0.5
        cy = corners_norm[:, k, 1] * h - 0.5
        for b in range(B):
            if vis[b, k] < 0.5:
                continue
            g = torch.exp(-((xs - cx[b]) ** 2 + (ys - cy[b]) ** 2) / (2 * sigma ** 2))
            target[b, k] = g
    return target


def _focal_heat_loss(heat: torch.Tensor, heat_t: torch.Tensor,
                     alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet modified focal loss for sparse Gaussian heatmaps.

    Unlike BCE+pos_weight, the (1-p)^alpha * p^2 negative term strongly
    penalizes the exact failure mode of a saturated background false peak
    (p≈1 where heat_t≈0), which otherwise hijacks argmax decoding.
    """
    p = torch.sigmoid(heat).clamp(1e-6, 1 - 1e-6)
    pos = (heat_t > 0.05).float()
    pos_term = pos * (1 - p).pow(alpha) * torch.log(p)
    neg_term = (1 - pos) * (1 - heat_t).pow(beta) * p.pow(alpha) * torch.log(1 - p)
    return -(pos_term + neg_term).sum() / pos.sum().clamp(min=1.0)


def detector_loss(out: dict[str, torch.Tensor],
                  target: torch.Tensor,
                  pos_weight: float = 12.0) -> tuple[torch.Tensor, dict]:
    """Multi-task loss aligned with the (8+4+4+1)=17 target layout.

    - Heatmap CenterNet modified focal loss against Gaussian targets (robust
      against saturated background false peaks that BCE+pos_weight misses).
      ``pos_weight`` is kept for API backwards-compatibility and unused.
    - Sub-cell offset SmoothL1 at the ground-truth cell of visible corners.
    - Objectness BCE (derived flag: any visible corner).
    """
    heat = out["heat"]
    offset = out["offset"]
    B, _, h, w = heat.shape
    c_true = target[:, 0:8].reshape(B, 4, 2)
    vis = target[:, 8:12]
    obj = target[:, 16]

    heat_t = make_heat_target(c_true, vis, h, w)
    heat_loss = _focal_heat_loss(heat, heat_t)

    off_pred = offset.reshape(B, 4, 2, h, w)
    off_loss_sum = torch.tensor(0.0, device=heat.device)
    n_vis = vis.sum() * 2 + 1e-6
    for k in range(4):
        cx = (c_true[:, k, 0] * w - 0.5).clamp(0, w - 1)
        cy = (c_true[:, k, 1] * h - 0.5).clamp(0, h - 1)
        ix = cx.round().long()
        iy = cy.round().long()
        b_idx = torch.arange(B, device=heat.device)
        pred_k = off_pred[b_idx, k, :, iy, ix]  # (B, 2)
        true_k = torch.stack([cx - ix.float(), cy - iy.float()], dim=1)
        l1 = F.smooth_l1_loss(pred_k, true_k, reduction="none").sum(dim=1)
        off_loss_sum = off_loss_sum + (l1 * vis[:, k]).sum()
    offset_loss = off_loss_sum / n_vis

    peak = torch.sigmoid(heat).amax(dim=(2, 3))
    obj_pred = peak.amax(dim=1)
    obj_loss = F.binary_cross_entropy(obj_pred.clamp(1e-6, 1 - 1e-6), obj)

    total = heat_loss + 0.5 * offset_loss + 0.1 * obj_loss
    return total, {
        "heat": float(heat_loss.item()),
        "offset": float(offset_loss.item()),
        "obj": float(obj_loss.item()),
    }


@dataclass
class Detection:
    corners_px: np.ndarray       # (4,2) float32 in distorted pixels [TL,TR,BR,BL]
    visible: np.ndarray          # (4,) bool
    vis_conf: np.ndarray         # (4,) float32
    bbox: np.ndarray             # (4,) float32 [x1,y1,x2,y2]
    objectness: float
    gate_present: bool


def decode_output(heat: np.ndarray, offset: np.ndarray,
                  width: int, height: int,
                  conf_thresh: float = 0.35,
                  vis_thresh: float = 0.5) -> Detection:
    """Decode heat (4,h,w) + offset (8,h,w) -> Detection in given pixel space."""
    h, w = heat.shape[1], heat.shape[2]
    off = offset.reshape(4, 2, h, w)
    conf = 1.0 / (1.0 + np.exp(-np.clip(heat, -30, 30)))
    corners = np.zeros((4, 2), dtype=np.float32)
    vis_conf = np.zeros(4, dtype=np.float32)
    for k in range(4):
        flat = conf[k].reshape(-1)
        idx = int(np.argmax(flat))
        cy, cx = divmod(idx, w)
        vis_conf[k] = float(flat[idx])
        dx = float(off[k, 0, cy, cx])
        dy = float(off[k, 1, cy, cx])
        u = (cx + 0.5 + dx) / w
        v = (cy + 0.5 + dy) / h
        corners[k] = [u * width, v * height]
    visible = vis_conf >= vis_thresh
    bbox = np.array([corners[:, 0].min(), corners[:, 1].min(),
                     corners[:, 0].max(), corners[:, 1].max()], dtype=np.float32)
    objectness = float(vis_conf.max())
    return Detection(corners_px=corners, visible=visible, vis_conf=vis_conf,
                     bbox=bbox, objectness=objectness,
                     gate_present=objectness >= conf_thresh)


class GateCornerDetector:
    """High-level detector: distorted frame -> corners -> undistort -> PnP pose."""

    def __init__(self, weights: str | None = None,
                 input_size: tuple[int, int] = (480, 360),
                 conf_thresh: float = 0.35, vis_thresh: float = 0.5,
                 device: str = "cpu", channels: tuple[int, ...] = (24, 40, 64),
                 blocks: int = 1):
        self.input_size = input_size  # (W, H), must be divisible by 4
        self.conf_thresh = conf_thresh
        self.vis_thresh = vis_thresh
        self.device = torch.device(device)
        self.model = GateCornerNet(channels=channels, blocks=blocks).to(self.device)
        if weights:
            self.load_weights(weights)
        self.model.eval()

    def load_weights(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray) -> Detection:
        """Detect 4 inner corners in a distorted BGR frame."""
        h, w = frame_bgr.shape[:2]
        W, H = self.input_size
        resized = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(self.device)
        out = self.model(t)
        heat = out["heat"].cpu().numpy()[0]
        offset = out["offset"].cpu().numpy()[0]
        det = decode_output(heat, offset, W, H, self.conf_thresh, self.vis_thresh)
        sx, sy = w / W, h / H
        det.corners_px *= np.array([sx, sy], dtype=np.float32)
        det.bbox *= np.array([sx, sy, sx, sy], dtype=np.float32)
        return det

    def detect_and_solve(self, frame_bgr: np.ndarray, K: np.ndarray,
                         D: np.ndarray, side_m: float = 0.6096,
                         max_reproj_norm: float = 0.02) -> tuple[Detection, GatePose]:
        """Full perception step: frame -> corners -> undistort -> IPPE_SQUARE PnP.

        Requires all 4 corners visible for the square prior (IPPE_SQUARE).
        Feed GatePose into the ESKF / gate counter downstream.
        """
        det = self.predict(frame_bgr)
        if not det.gate_present or int(det.visible.sum()) < 4:
            return det, GatePose(ok=False, reason="gate/corners not fully visible")
        corners_norm = undistort_corners(det.corners_px, K, D)
        pose = solve_gate_pose(corners_norm, side_m=side_m,
                               max_reproj_norm=max_reproj_norm)
        return det, pose
