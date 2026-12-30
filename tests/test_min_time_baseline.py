"""Tests for the minimum-time lap baseline (plan §4/§6)."""

import numpy as np

from autoflight.track import Gate, min_time_profile, reference_position


def test_straight_trap_profile_physics():
    # 10m straight at 8m/s, 12m/s^2: accel 0.667s (2.67m) + cruise + decel
    gates = [Gate(0, (0, 0, 0.6), (0, 1, 0)),
             Gate(1, (0, 5, 0.6), (0, 1, 0)),
             Gate(2, (0, 10, 0.6), (0, 1, 0))]
    p = min_time_profile(gates, v_max=8.0, a_max=12.0, gate_speed_cap=8.0)
    assert np.allclose(p.segment_lengths_m, [5.0, 5.0])
    assert np.isclose(p.gate_s_m[-1], 10.0)
    assert p.gate_speeds_m_s[0] == 0.0 and p.gate_speeds_m_s[-1] == 0.0
    assert abs(p.gate_speeds_m_s[1] - 8.0) < 0.3
    assert 1.8 < p.total_time_s < 2.1  # analytic ~1.917s
    # monotone time, speeds respect cap
    assert np.all(np.diff(p.sample_t_s) > 0)
    assert np.max(p.sample_v_m_s) <= 8.0 + 1e-6
    # position interpolation hits gate centers at gate times
    for g, sg in zip(gates, p.gate_s_m):
        t = float(np.interp(sg, p.sample_s_m, p.sample_t_s))
        assert np.allclose(reference_position(p, gates, t), g.center, atol=1e-6)


def test_gate_speed_cap_slows_corner():
    # 3 gates: middle gate speed cap forces decel+re-accel -> longer time
    gates = [Gate(0, (0, 0, 0.6), (0, 1, 0)),
             Gate(1, (0, 5, 0.6), (0, 1, 0)),
             Gate(2, (0, 10, 0.6), (0, 1, 0))]
    fast = min_time_profile(gates, gate_speed_cap=8.0)
    slow = min_time_profile(gates, gate_speed_cap=3.0)
    assert slow.total_time_s > fast.total_time_s
    assert abs(slow.gate_speeds_m_s[1] - 3.0) < 0.3


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
