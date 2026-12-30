"""Tests for system-ID helpers (offline, synthetic RPM/mocap data)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from tools.identify_dynamics import (
    fit_motor_time_constant, cross_validate, write_identified, align_clocks,
)
from autoflight.sim import WhoopParams


def test_fit_motor_time_constant_recovers_true():
    dt = 0.001
    true_tm = 0.045
    rng = np.random.default_rng(0)
    n = 2000
    u = np.zeros(n)
    u[200:1000] = 0.8
    u[1000:] = 0.2
    omega_max = 13000.0
    omega_cmd = np.sqrt(u) * omega_max
    rpm = np.zeros(n)
    alpha = np.exp(-dt / true_tm)
    for k in range(1, n):
        rpm[k] = alpha * rpm[k - 1] + (1 - alpha) * omega_cmd[k]
    rpm += rng.normal(0, 20, size=n)  # small sensor noise
    est = fit_motor_time_constant(u, rpm, dt)
    assert abs(est - true_tm) < 0.01, f"estimated {est} vs {true_tm}"


def test_cross_validate_perfect_match():
    p = WhoopParams()
    # generate mocap by simulating the exact same params with hover input
    from autoflight.sim import WhoopDynamics
    d = WhoopDynamics(p, dt=0.01)
    d.reset(pos=(0, 0, 1.0))
    thr = np.full(20, d.hover_throttle())
    cmd = np.column_stack([thr, np.zeros(20), np.zeros(20), np.zeros(20)])
    traj = []
    for a in cmd:
        d.step(a)
        traj.append(d.pos.copy())
    traj = np.array(traj)
    mt = np.arange(len(traj)) * 0.01
    res = cross_validate(p, cmd, mt, traj, start_pos=np.array([0, 0, 1.0]), dt=0.01)
    assert res["rmse_position_m"] < 0.05
    assert res["pass_go_no_go"] is True


def test_write_identified_yaml():
    p = WhoopParams(identified=True)
    out = Path(tempfile.gettempdir()) / "air65_id_test.yaml"
    write_identified(p, out)
    d = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert d["identified"] is True and d["mass_kg"] == p.mass_kg


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL PASSED")
