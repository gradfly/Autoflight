"""Offline demo of the gate-racing sim environment contract.

Shows two things:
  1. A "perfect-info / zero-delay" scripted trajectory passes a gate and gets
     the gate bonus (environment gate-crossing + reward + termination work).
  2. A naive proportional controller under realistic 60ms delay + noise
     crashes — illustrating WHY RL + delay compensation is required rather
     than a hand-tuned P controller (plan §2.2 / §4).

Usage: python tools/sim_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autoflight.sim.gate_env import GateRacingEnv, EnvConfig
from autoflight.track import Gate


def main() -> None:
    gates = [Gate(0, (0, 2.0, 0.6), (0, 1, 0))]

    # (1) Ideal gate pass: drone launched straight through gate center
    cfg_ideal = EnvConfig(dr_strength=0.0, delay_range_ms=(0, 0),
                          obs_noise_pos=0.0, obs_noise_vel=0.0, drop_prob=0.0,
                          ctrl_decim=1, max_tilt_rad=np.deg2rad(80))
    env = GateRacingEnv(gates, cfg_ideal, seed=0)
    env.reset()
    env.dyn.pos = np.array([0.0, 1.90, 0.6])
    env.dyn.vel = np.array([0.0, 3.0, 0.0])
    env.dyn.quat = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    total = 0.0
    info = {}
    for _ in range(5):
        _, r, done, info = env.step(np.array([env.dyn.hover_throttle(), 0, 0, 0]))
        total += r
        if done:
            break
    print(f"[ideal] gate_passed={info['gate_passed']} finished={info['finished']} "
          f"reward={total:.2f}")

    # (2) Naive P controller under 60ms delay + PnP noise (why RL is needed)
    cfg_real = EnvConfig(dr_strength=0.0, delay_range_ms=(60, 60),
                         obs_noise_pos=0.03, obs_noise_vel=0.15, drop_prob=0.0,
                         ctrl_decim=5)
    env = GateRacingEnv(gates, cfg_real, seed=0)
    obs = env.reset()
    hover = env.dyn.hover_throttle()
    total = 0.0
    info = {}
    for _ in range(400):
        lat, vert, fwd = obs[0:3]
        rv = obs[3:6]
        thr = float(np.clip(hover + 0.02 - 0.005 * vert, 0, 1))
        pitch = float(np.clip(0.3 * fwd - 0.4 * rv[2], -1, 1))
        roll = float(np.clip(-0.8 * lat - 0.3 * rv[0], -1, 1))
        obs, r, done, info = env.step(np.array([thr, roll, pitch, 0.0]))
        total += r
        if done:
            break
    print(f"[naive-P @60ms] gate_passed={info['gate_passed']} "
          f"crashed={info['crashed']} reward={total:.2f} "
          f"survival={info['time_s']:.2f}s  (expected to fail -> motivates RL)")


if __name__ == "__main__":
    main()
