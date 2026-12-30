"""Tests for Air65 parameterized dynamics and gate-racing env (offline)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from autoflight.sim import WhoopParams, WhoopDynamics, randomize_params
from autoflight.sim.gate_env import GateRacingEnv, EnvConfig
from autoflight.track import Gate


def test_hover_throttle_keeps_altitude():
    p = WhoopParams(identified=False)
    dyn = WhoopDynamics(p, dt=0.005)
    dyn.reset(pos=(0, 0, 1.0))
    thr = dyn.hover_throttle()
    for _ in range(200):  # 1 second
        dyn.step(np.array([thr, 0, 0, 0]))
    assert abs(dyn.pos[2] - 1.0) < 0.25, f"altitude drift {dyn.pos[2]}"


def test_motor_lag_and_voltage_sag():
    p = WhoopParams()
    dyn = WhoopDynamics(p, dt=0.005)
    dyn.reset()
    z0 = dyn.pos[2]
    for _ in range(50):
        dyn.step(np.array([1.0, 0, 0, 0]))
    assert dyn.v_bat <= p.v_nom and dyn.v_bat >= p.v_min
    assert dyn.pos[2] > z0  # full throttle climbs


def test_randomization_is_nonzero_and_bounded():
    rng = np.random.default_rng(1)
    base = WhoopParams()
    samples = [randomize_params(base, rng) for _ in range(20)]
    taus = np.array([s.motor_time_constant_s for s in samples])
    assert taus.std() > 0  # non-zero randomization
    assert np.all((taus > base.motor_time_constant_s * 0.5) &
                  (taus < base.motor_time_constant_s * 1.6))


def test_env_shapes_and_delay():
    gates = [Gate(0, (0, 2.0, 0.6), (0, 1, 0)), Gate(1, (2.0, 2.0, 0.6), (0, 1, 0))]
    env = GateRacingEnv(gates, EnvConfig(delay_range_ms=(60, 150)), seed=0)
    obs = env.reset()
    assert obs.shape == (env.observation_dim(),) == (23,)
    assert env.action_dim() == 4
    assert env.privileged_state().shape[0] == 22  # 18 state + 4 privileged params

    o, r, done, info = env.step(np.array([0.55, 0.0, 0.0, 0.0]))
    assert o.shape == (23,)
    assert np.isfinite(r)
    assert "delay_steps" in info and info["delay_steps"] > 0
    # injected delay must match configured ms (policy-step history, not sim dt)
    actual_ms = info["delay_steps"] * env.cfg.dt * env.cfg.ctrl_decim * 1000.0
    assert 60 - 50 <= actual_ms <= 150 + 50


def test_gate_crossing_reward_and_termination():
    gates = [Gate(0, (0, 2.0, 0.6), (0, 1, 0))]
    cfg = EnvConfig(dr_strength=0.0, delay_range_ms=(0, 0),
                    obs_noise_pos=0.0, obs_noise_vel=0.0, drop_prob=0.0,
                    ctrl_decim=1, max_tilt_rad=np.deg2rad(80))
    env = GateRacingEnv(gates, cfg, seed=0)
    env.reset()
    # place drone just behind gate moving through center along +Y
    env.dyn.pos = np.array([0.0, 1.90, 0.6])
    env.dyn.vel = np.array([0.0, 3.0, 0.0])
    env.dyn.quat = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    total_r = 0.0
    done = False
    info = {}
    for _ in range(5):
        _, r, done, info = env.step(np.array([env.dyn.hover_throttle(), 0, 0, 0]))
        total_r += r
        if done:
            break
    r = total_r
    assert info["gate_passed"] is True
    assert info["finished"] is True and done is True
    assert r > cfg.reward_gate  # gate bonus dominates


def test_env_ablation_zero_dr_deterministic():
    gates = [Gate(0, (0, 2.0, 0.6), (0, 1, 0))]
    cfg = EnvConfig(dr_strength=0.0, delay_range_ms=(50, 50),
                    obs_noise_pos=0.0, obs_noise_vel=0.0, drop_prob=0.0)
    e1 = GateRacingEnv(gates, cfg, seed=7)
    e2 = GateRacingEnv(gates, cfg, seed=7)
    o1 = e1.reset()
    o2 = e2.reset()
    assert np.allclose(o1, o2)
    a = np.array([0.55, 0.0, 0.0, 0.0])
    assert np.allclose(e1.step(a)[0], e2.step(a)[0])


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL PASSED")
