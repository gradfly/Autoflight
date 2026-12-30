"""Synchronized multi-source logging and end-to-end latency measurement.

Sources (each with a monotonic timestamp in seconds):
  - frame:   image capture time host monotonic
  - detect:  4-corner / PnP output time
  - eskf:    state estimate time
  - cmd:     CTBR / MSP_SET_RAW_RC send time
  - mocap:   ground-truth pose (imported/aligned, e.g. from OptiTrack)
  - fc:      flight-controller blackbox (offline, aligned by angular-rate xcorr)

Two utilities:
  1. SyncLogger: append JSONL rows with a shared monotonic clock, flush often.
  2. estimate_lag_xcorr: estimate lag between two sampled signals via
     cross-correlation (used for both clock alignment and latency measurement).

Latency definitions measured here (see plan §2.2 / §5.3):
  - pipeline_latency = cmd_time - frame_time       (perception+control)
  - total_loop_latency = fc_effect_time - frame_time (needs mocap/blackbox)
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np


class SyncLogger:
    """Thread-safe JSONL logger stamped with time.perf_counter() (monotonic)."""

    def __init__(self, path: str | Path, clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or time.perf_counter
        self._lock = threading.Lock()
        self._fp = self.path.open("w", encoding="utf-8")
        self._count = 0

    def log(self, source: str, **fields) -> float:
        t = self._clock()
        row = {"t": t, "source": source, **fields}
        with self._lock:
            self._fp.write(json.dumps(row, default=_json_default) + "\n")
            self._fp.flush()
            self._count += 1
        return t

    @property
    def count(self) -> int:
        return self._count

    def close(self) -> None:
        with self._lock:
            self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not serializable: {type(obj)}")


def load_log(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resample_uniform(t: np.ndarray, y: np.ndarray, dt: float,
                     t_start: float | None = None, t_end: float | None = None):
    """Resample a scalar time series onto a uniform grid."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(t)
    t, y = t[order], y[order]
    t0 = t_start if t_start is not None else t[0]
    t1 = t_end if t_end is not None else t[-1]
    grid = np.arange(t0, t1, dt)
    return grid, np.interp(grid, t, y)


def estimate_lag_xcorr(t_a: np.ndarray, y_a: np.ndarray,
                       t_b: np.ndarray, y_b: np.ndarray,
                       dt: float = 0.001, max_lag_s: float = 0.5) -> tuple[float, float]:
    """Estimate lag tau such that y_b(t) ~ y_a(t - tau) (b lags a by tau).

    Returns (tau_seconds, correlation_peak). Positive tau means b occurs
    later than a. Signals are zero-meaned before correlation.
    """
    t0 = max(t_a.min(), t_b.min())
    t1 = min(t_a.max(), t_b.max())
    ga, va = resample_uniform(t_a, y_a, dt, t0, t1)
    gb, vb = resample_uniform(t_b, y_b, dt, t0, t1)
    va = va - va.mean()
    vb = vb - vb.mean()
    n = len(va)
    max_lag = int(min(max_lag_s / dt, n // 2))
    best_lag, best_corr = 0, -1e18
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(va[: n - lag], vb[lag:]))
        else:
            c = float(np.dot(va[-lag:], vb[: n + lag]))
        if c > best_corr:
            best_corr, best_lag = c, lag
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-12
    return best_lag * dt, best_corr / denom


def pipeline_latency_stats(rows: list[dict]) -> dict:
    """Compute cmd_time - frame_time pairing each cmd with its most recent frame."""
    frames = sorted((r["t"], r) for r in rows if r.get("source") == "frame")
    cmds = sorted((r["t"], r) for r in rows if r.get("source") == "cmd")
    if not frames or not cmds:
        return {"count": 0}
    lags = []
    ft = np.array([t for t, _ in frames])
    j = 0
    for t_cmd, _ in cmds:
        while j + 1 < len(frames) and frames[j + 1][0] <= t_cmd:
            j += 1
        if frames[j][0] <= t_cmd:
            lags.append(t_cmd - frames[j][0])
    if not lags:
        return {"count": 0}
    a = np.array(lags) * 1000.0
    return {
        "count": len(a),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }
