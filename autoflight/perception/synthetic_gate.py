"""Synthetic gate-image generator with C03 fisheye optics + domain randomization.

Purpose (plan §3): produce (image -> 4 inner corners + visibility + pose) pairs
for pre-training / domain-adaptation the gate-corner detector BEFORE any real
hardware is available. Geometry matches ``gate_pnp`` and ``Gate.corners_world``
exactly, so generated samples can validate the full chain:

    distorted corners -> undistort_corners() -> solve_gate_pose() -> true pose

Key design choices:
  - Gate edges are sampled in 3D and projected through ``cv2.fisheye.projectPoints``
    (not drawn as straight pixel lines), so strong 160-deg barrel distortion is
    physically consistent with the corner ground truth.
  - Corner order is [TL, TR, BR, BL] viewed along -normal, identical to
    ``gate_pnp._square_object_points`` (gate-local XY plane, +Z normal).
  - Domain randomization targets the real capture pipeline: lighting/color
    temperature, motion blur, analog 5.8G VTX noise/chroma bleed/scanlines,
    background clutter, partial occlusion and out-of-frame truncation.
  - Because K/D are placeholders until P0 calibration, all camera parameters
    live in ``CameraModel`` and can be swapped for the calibrated values.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from .gate_pnp import _square_object_points


@dataclass
class CameraModel:
    """Fisheye intrinsics. Placeholder values approximate C03 160-deg FOV."""

    width: int = 960
    height: int = 540
    fx: float = 400.0          # [NEEDS CALIBRATION] ~160deg diagonal on 960x540
    fy: float = 400.0
    cx: float = 480.0
    cy: float = 270.0
    k1: float = -0.02
    k2: float = 0.005
    k3: float = 0.0
    k4: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.k3, self.k4], dtype=np.float64)

    @classmethod
    def from_calibration_yaml(cls, path: str | Path) -> "CameraModel":
        import yaml

        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        w, h = d["image_size"]
        K = np.asarray(d["K"], dtype=float)
        D = np.asarray(d["D"], dtype=float).reshape(-1)
        return cls(width=int(w), height=int(h),
                   fx=float(K[0, 0]), fy=float(K[1, 1]),
                   cx=float(K[0, 2]), cy=float(K[1, 2]),
                   k1=float(D[0]), k2=float(D[1]),
                   k3=float(D[2]) if len(D) > 2 else 0.0,
                   k4=float(D[3]) if len(D) > 3 else 0.0)


@dataclass
class RandomizeConfig:
    dist_range_m: tuple[float, float] = (1.0, 7.0)
    bearing_deg_range: tuple[float, float] = (-28.0, 28.0)
    tilt_deg_range: tuple[float, float] = (-22.0, 22.0)
    side_m: float = 0.6096
    pipe_m: float = 0.028            # PVC pipe outer diameter
    brightness: tuple[float, float] = (0.65, 1.35)
    contrast: tuple[float, float] = (0.75, 1.25)
    color_gain_jitter: float = 0.18
    noise_sigma: tuple[float, float] = (1.0, 9.0)
    chroma_shift_px: int = 2
    scanline_prob: float = 0.5
    motion_blur_prob: float = 0.35
    occlusion_prob: float = 0.20
    clutter_prob: float = 0.85
    jpeg_artifact_prob: float = 0.4


@dataclass
class SyntheticSample:
    image: np.ndarray             # BGR uint8 (H, W, 3)
    corners_px: np.ndarray        # (4, 2) float32 [TL, TR, BR, BL] in distorted pixels
    visible: np.ndarray           # (4,) bool
    bbox: np.ndarray              # (4,) float32 [x1, y1, x2, y2]
    center_cam: np.ndarray        # (3,) float64 ground-truth gate center in camera frame (m)
    normal_cam: np.ndarray        # (3,) float64 ground-truth gate normal in camera frame
    rvec: np.ndarray              # (3,) float64
    tvec: np.ndarray              # (3,) float64
    dist_m: float
    occluded: bool


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _project_fisheye(points3: np.ndarray, rvec: np.ndarray,
                     tvec: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Project (N,3) gate-local 3D points to distorted pixels (N,2)."""
    proj, _ = cv2.fisheye.projectPoints(
        points3.reshape(-1, 1, 3).astype(np.float64),
        rvec.reshape(3, 1), tvec.reshape(3, 1), cam.K, cam.D)
    return proj.reshape(-1, 2)


def _sample_edge(a: np.ndarray, b: np.ndarray, n: int = 12) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a[None, :] * (1.0 - t) + b[None, :] * t


def gate_pose_in_camera(rng: np.random.Generator, cfg: RandomizeConfig):
    """Sample a front-facing gate pose in camera frame (OpenCV +X right/+Y down/+Z fwd).

    Base rotation Rx(pi) puts the gate normal along -Z_cam (pointing back toward
    the camera), matching ``test_gate_pnp`` and ``gate_pnp.solve_gate_pose``.
    """
    d = float(rng.uniform(*cfg.dist_range_m))
    az = math.radians(float(rng.uniform(*cfg.bearing_deg_range)))
    el = math.radians(float(rng.uniform(*cfg.bearing_deg_range)))
    # Gate center in camera frame; keep positive depth
    tvec = np.array([d * math.tan(az), d * math.tan(el), d], dtype=np.float64)
    ty = math.radians(float(rng.uniform(*cfg.tilt_deg_range)))
    tp = math.radians(float(rng.uniform(*cfg.tilt_deg_range)))
    tr = math.radians(float(rng.uniform(*cfg.tilt_deg_range)))
    R = _rot_x(math.pi) @ _rot_y(ty) @ _rot_x(tp) @ _rot_z(tr)
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3), tvec, R


def _background(h: int, w: int, rng: np.random.Generator,
                cfg: RandomizeConfig) -> np.ndarray:
    """Simple indoor-gym-like background with strong domain randomization."""
    base = rng.integers(90, 175, size=3)
    img = np.empty((h, w, 3), dtype=np.uint8)
    # vertical gradient (wall -> floor)
    grad = np.linspace(-18, 22, h).astype(np.float32)[:, None, None]
    wall = np.clip(base[None, None, :] + grad, 0, 255)
    img[:] = np.asarray(wall, dtype=np.uint8)
    # horizon / floor band
    horizon = int(h * rng.uniform(0.55, 0.78))
    floor_col = np.clip(base * rng.uniform(0.55, 0.85), 0, 255)
    img[horizon:] = np.asarray(floor_col, dtype=np.uint8).astype(np.uint8)
    cv2.line(img, (0, horizon), (w, horizon), (60, 60, 60), 2)

    if rng.random() < cfg.clutter_prob:
        for _ in range(int(rng.integers(2, 7))):
            x1 = int(rng.integers(0, w))
            y1 = int(rng.integers(0, horizon + 40))
            x2 = min(w, x1 + int(rng.integers(30, 220)))
            y2 = min(h, y1 + int(rng.integers(20, 140)))
            col = tuple(int(v) for v in rng.integers(40, 210, size=3))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
    # soft light blobs
    for _ in range(int(rng.integers(1, 4))):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, max(1, horizon)))
        r = int(rng.integers(50, 200))
        col = tuple(int(v) for v in rng.integers(170, 245, size=3))
        cv2.circle(img, (cx, cy), r, col, -1)
    cv2.GaussianBlur(img, (0, 0), sigmaX=14.0, dst=img)
    return img


def _draw_gate(img: np.ndarray, obj_in: np.ndarray, obj_out: np.ndarray,
               rvec: np.ndarray, tvec: np.ndarray, cam: CameraModel,
               rng: np.random.Generator) -> None:
    """Render the PVC gate frame as fisheye-curved strips between inner/outer quads."""
    # PVC body color + tape accents (white / black / fluorescent orange/green)
    pvc = tuple(int(v) for v in rng.integers(190, 240, size=3))
    tape = [(20, 20, 22), (30, 220, 120), (30, 160, 240), (40, 200, 230)]
    accent = tape[int(rng.integers(0, len(tape)))]
    use_tape = rng.random() < 0.55

    for i in range(4):
        j = (i + 1) % 4
        inner = _sample_edge(obj_in[i], obj_in[j], 12)
        outer = _sample_edge(obj_out[i], obj_out[j], 12)
        pi = _project_fisheye(inner, rvec, tvec, cam).astype(np.int32)
        po = _project_fisheye(outer, rvec, tvec, cam).astype(np.int32)
        poly = np.vstack([pi, po[::-1]]).reshape(-1, 1, 2)
        cv2.fillPoly(img, [poly], accent if use_tape else pvc)
        cv2.polylines(img, [pi.reshape(-1, 1, 2)], False, (240, 240, 240), 1)
        cv2.polylines(img, [po.reshape(-1, 1, 2)], False, (70, 70, 70), 1)


def _apply_vtx_and_motion(img: np.ndarray, rng: np.random.Generator,
                          cfg: RandomizeConfig) -> np.ndarray:
    """Simulate analog 5.8G VTX artifacts + motion blur + photometric jitter."""
    h, w = img.shape[:2]
    # brightness / contrast / per-channel color temperature
    alpha = float(rng.uniform(*cfg.contrast))
    beta = float(rng.uniform(-25, 25))
    gains = 1.0 + rng.normal(0, cfg.color_gain_jitter, size=3)
    gains = np.clip(gains, 0.6, 1.4)
    f = img.astype(np.float32) * (alpha * gains[None, None, :]) + beta
    img = np.clip(f, 0, 255).astype(np.uint8)

    # motion blur (directional)
    if rng.random() < cfg.motion_blur_prob:
        length = int(rng.integers(5, 18))
        angle = float(rng.uniform(0, math.pi))
        kernel = np.zeros((length, length), dtype=np.float32)
        cv2.line(kernel, (0, length // 2), (length - 1, length // 2), 1.0, 1)
        M = cv2.getRotationMatrix2D((length / 2, length / 2),
                                    math.degrees(angle), 1.0)
        kernel = cv2.warpAffine(kernel, M, (length, length))
        kernel /= max(kernel.sum(), 1e-6)
        img = cv2.filter2D(img, -1, kernel)

    # chroma bleed: shift R/B channels horizontally (analog VTX color smear)
    if cfg.chroma_shift_px > 0:
        s = int(rng.integers(1, cfg.chroma_shift_px + 1))
        shifted = img.copy()
        shifted[:, :, 2] = np.roll(img[:, :, 2], s, axis=1)
        shifted[:, :, 0] = np.roll(img[:, :, 0], -s, axis=1)
        img = shifted

    # scanlines / horizontal noise bands
    if rng.random() < cfg.scanline_prob:
        for _ in range(int(rng.integers(1, 5))):
            y = int(rng.integers(0, h))
            band = int(rng.integers(1, 6))
            shift = int(rng.integers(-12, 13))
            img[y:y + band] = np.roll(img[y:y + band], shift, axis=1)

    # Gaussian sensor/analog noise
    sigma = float(rng.uniform(*cfg.noise_sigma))
    noise = rng.normal(0, sigma, size=(h, w, 3)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # JPEG / capture-card blockiness
    if rng.random() < cfg.jpeg_artifact_prob:
        scale = float(rng.uniform(0.35, 0.7))
        small = cv2.resize(img, (max(16, int(w * scale)), max(16, int(h * scale))),
                           interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return img


def generate_sample(cam: CameraModel, cfg: RandomizeConfig,
                    rng: np.random.Generator) -> SyntheticSample:
    """Generate one randomized synthetic gate frame with exact corner GT."""
    h, w = cam.height, cam.width
    rvec, tvec, R = gate_pose_in_camera(rng, cfg)
    obj_in = _square_object_points(cfg.side_m)                 # [TL,TR,BR,BL]
    half = cfg.side_m / 2.0
    o = half + cfg.pipe_m
    obj_out = np.array([[-o, +o, 0], [+o, +o, 0], [+o, -o, 0], [-o, -o, 0]],
                       dtype=np.float64)

    img = _background(h, w, rng, cfg)
    _draw_gate(img, obj_in, obj_out, rvec, tvec, cam, rng)
    img = _apply_vtx_and_motion(img, rng, cfg)

    corners = _project_fisheye(obj_in, rvec, tvec, cam).astype(np.float32)
    visible = (
        (corners[:, 0] >= 0) & (corners[:, 0] < w) &
        (corners[:, 1] >= 0) & (corners[:, 1] < h)
    )

    # Random occluder (e.g., another gate pipe / prop blur / pillar)
    occluded = False
    if rng.random() < cfg.occlusion_prob:
        ox = int(rng.integers(0, w))
        oy = int(rng.integers(0, h))
        ow = int(rng.integers(40, 180))
        oh = int(rng.integers(40, 180))
        cv2.rectangle(img, (ox, oy), (min(w, ox + ow), min(h, oy + oh)),
                      tuple(int(v) for v in rng.integers(30, 120, size=3)), -1)
        in_occ = ((corners[:, 0] >= ox) & (corners[:, 0] <= ox + ow) &
                  (corners[:, 1] >= oy) & (corners[:, 1] <= oy + oh))
        if np.any(in_occ & visible):
            occluded = True
            visible = visible & ~in_occ

    bbox = np.array([float(corners[:, 0].min()), float(corners[:, 1].min()),
                     float(corners[:, 0].max()), float(corners[:, 1].max())],
                    dtype=np.float32)
    center_cam = tvec.copy()
    normal_cam = R[:, 2].copy()
    return SyntheticSample(
        image=img, corners_px=corners, visible=visible, bbox=bbox,
        center_cam=center_cam, normal_cam=normal_cam,
        rvec=rvec, tvec=tvec, dist_m=float(np.linalg.norm(tvec)),
        occluded=occluded,
    )


def sample_to_record(sample: SyntheticSample, filename: str) -> dict:
    """Serialize a sample to the shared annotation record format."""
    return {
        "image": filename,
        "width": int(sample.image.shape[1]),
        "height": int(sample.image.shape[0]),
        "corners": sample.corners_px.tolist(),
        "visible": [int(v) for v in sample.visible],
        "bbox": sample.bbox.tolist(),
        "source": "synthetic",
        "center_cam": sample.center_cam.tolist(),
        "normal_cam": sample.normal_cam.tolist(),
        "dist_m": sample.dist_m,
        "occluded": bool(sample.occluded),
    }


def generate_dataset(n: int, out_dir: str | Path, seed: int = 0,
                     cam: CameraModel | None = None,
                     cfg: RandomizeConfig | None = None,
                     prefix: str = "gate") -> Path:
    """Write n synthetic images + annotations.jsonl (shared loader format)."""
    cam = cam or CameraModel()
    cfg = cfg or RandomizeConfig()
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ann_path = out / "annotations.jsonl"
    with ann_path.open("w", encoding="utf-8") as f:
        for i in range(n):
            s = generate_sample(cam, cfg, rng)
            fn = f"{prefix}_{i:06d}.png"
            cv2.imwrite(str(out / fn), s.image)
            f.write(json.dumps(sample_to_record(s, fn)) + "\n")
    return ann_path
