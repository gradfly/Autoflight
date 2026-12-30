"""Minimum-time reference trajectory baseline for gate sequences (plan §4/§6 P3).

A lightweight point-mass time-optimal speed profile along the polyline through
gate centers, with velocity/acceleration limits and per-gate pass speed caps.
This is a conservative, interpretable stand-in for ZJU-FAST-Lab/GCOPTER MINCO
(SE(3) minimum-time spline) used as the P3 lap-time yardstick:
  P3 Go/No-Go requires policy lap time < 1.2x this baseline with zero crashes.

Method: forward/backward pass (time-optimal velocity profile along path
parameter s, a.k.a. trapezoidal profile with corner/gate speed caps). The
resulting time is a kinematic lower bound for a point mass; a real 1S whoop
with tilt/dynamics limits will be slower, so 1.2x is a meaningful target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gates import Gate


@dataclass
class TimeOptimalProfile:
    total_time_s: float
    segment_lengths_m: list[float]
    gate_s_m: list[float]            # cumulative arc length at each gate
    gate_speeds_m_s: list[float]     # optimal speed at each gate
    sample_s_m: np.ndarray
    sample_t_s: np.ndarray
    sample_v_m_s: np.ndarray


def min_time_profile(
    gates: list[Gate],
    v_max: float = 8.0,
    a_max: float = 12.0,
    gate_speed_cap: float = 8.0,
    ds: float = 0.05,
) -> TimeOptimalProfile:
    """Compute time-optimal 1D speed profile along the gate-center polyline.

    ``gate_speed_cap`` limits speed at each gate (corners / tighter gates should
    lower it); set >= v_max for straight sprint tracks.
    """
    gates = sorted(gates, key=lambda g: g.index)
    pts = np.array([g.center for g in gates], dtype=float)
    if len(pts) < 2:
        raise ValueError("need at least 2 gates for a lap baseline")
    seg_len = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    s_gates = [0.0]
    for L in seg_len:
        s_gates.append(s_gates[-1] + L)
    S = s_gates[-1]
    n = max(int(np.ceil(S / ds)), 2) + 1
    s = np.linspace(0.0, S, n)

    # Speed cap at each arc-length sample: v_max globally, lower near gates
    cap = np.full(n, v_max, dtype=float)
    for sg in s_gates:
        # local cap around gate within ~0.3m (turn/aperture allowance)
        mask = np.abs(s - sg) < 0.30
        cap[mask] = np.minimum(cap[mask], gate_speed_cap)

    # Forward pass: accelerate from v=0 subject to cap and a_max
    v = np.zeros(n, dtype=float)
    v[0] = 0.0
    for i in range(1, n):
        d = s[i] - s[i - 1]
        v[i] = min(cap[i], np.sqrt(v[i - 1] ** 2 + 2 * a_max * d))
    # Backward pass: decelerate to v=0 at end
    v[-1] = 0.0
    for i in range(n - 2, -1, -1):
        d = s[i + 1] - s[i]
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_max * d), cap[i])

    # Integrate dt = ds / average speed
    t = np.zeros(n, dtype=float)
    for i in range(1, n):
        v_avg = max(0.5 * (v[i] + v[i - 1]), 1e-6)
        t[i] = t[i - 1] + (s[i] - s[i - 1]) / v_avg

    gate_speeds = [float(np.interp(sg, s, v)) for sg in s_gates]
    return TimeOptimalProfile(
        total_time_s=float(t[-1]),
        segment_lengths_m=seg_len,
        gate_s_m=s_gates,
        gate_speeds_m_s=gate_speeds,
        sample_s_m=s,
        sample_t_s=t,
        sample_v_m_s=v,
    )


def reference_position(profile: TimeOptimalProfile, gates: list[Gate],
                       t: float) -> np.ndarray:
    """Interpolate the reference 3D position at time t along the gate polyline."""
    gates = sorted(gates, key=lambda g: g.index)
    pts = np.array([g.center for g in gates], dtype=float)
    s = float(np.interp(t, profile.sample_t_s, profile.sample_s_m))
    # find segment
    sg = profile.gate_s_m
    for i in range(len(sg) - 1):
        if s <= sg[i + 1] or i == len(sg) - 2:
            frac = (s - sg[i]) / max(sg[i + 1] - sg[i], 1e-9)
            frac = float(np.clip(frac, 0.0, 1.0))
            return pts[i] + frac * (pts[i + 1] - pts[i])
    return pts[-1]
