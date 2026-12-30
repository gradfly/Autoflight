"""Tests for sync logger and latency measurement (no hardware needed)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autoflight.logging import (
    SyncLogger, load_log, estimate_lag_xcorr, pipeline_latency_stats,
)


def test_logger_roundtrip():
    p = Path(tempfile.gettempdir()) / "sync_logger_test.jsonl"
    with SyncLogger(p) as log:
        log.log("frame", idx=1, shape=[960, 540])
        log.log("cmd", ctbr=[0.3, 0.0, 0.0, 0.0])
    rows = load_log(p)
    assert len(rows) == 2
    assert rows[0]["source"] == "frame" and rows[0]["shape"] == [960, 540]
    assert rows[1]["source"] == "cmd"


def test_pipeline_latency_stats():
    rows = [
        {"source": "frame", "t": 0.00},
        {"source": "cmd", "t": 0.05},
        {"source": "frame", "t": 0.02},
        {"source": "cmd", "t": 0.08},
    ]
    st = pipeline_latency_stats(rows)
    assert st["count"] == 2
    # cmd0.05 pairs with frame0.02 -> 30ms; cmd0.08 pairs with frame0.02 -> 60ms
    assert abs(st["mean_ms"] - 45.0) < 1e-6
    assert st["p95_ms"] >= st["p50_ms"]


def test_xcorr_recovers_known_lag():
    dt = 0.001
    rng = np.random.default_rng(0)
    t = np.arange(0, 1.0, dt)
    sig_a = rng.normal(size=len(t))  # broadband, no periodicity ambiguity
    true_lag = 0.037  # b lags a by 37ms
    t_b = t + true_lag
    sig_b = sig_a.copy()  # same waveform arriving later
    tau, corr = estimate_lag_xcorr(t, sig_a, t_b, sig_b, dt=dt, max_lag_s=0.1)
    assert abs(tau - true_lag) <= 0.002
    assert corr > 0.95


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL PASSED")
