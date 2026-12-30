"""Lightweight gate-racing RL environment for interface/algorithm validation.

This is NOT Flightmare — it is a fast pure-numpy Gym-like env that implements
the exact observation / action / reward / delay / randomization contract from
plan §4, so the RL pipeline can be developed and unit-tested offline before
integrating Flightmare. It also serves as the reference spec for the
Flightmare wrapper (same obs/action shapes).

Observation (actor, 23 dims, computed from a DELAYED + NOISY state history):
  rel_pos_gate(3), rel_vel_gate(3), align_err(1), dist(1),
  quat(4), body_rates(3), prev_action(4),
  progress(1), dist_scaled(1), delay_s(1), gate_visible(1).

Action: [throttle, roll_rate, pitch_rate, yaw_rate] in [0,1]/[-1,1] (CTBR).
Reward: progress + gate pass + gate speed bonus - time - crash - action diff.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .dynamics import WhoopDynamics, WhoopParams, randomize_params, quat_rotate
from autoflight.track import Gate


@dataclass
class EnvConfig:
    dt: float = 0.01                       # 100Hz sim (matches Swift)
    ctrl_decim: int = 5                    # policy at 20Hz (50ms)
    gate_side_m: float = 0.6096
    delay_range_ms: tuple[float, float] = (60.0, 150.0)  # plan §4.4
    obs_noise_pos: float = 0.03            # PnP noise [EST]
    obs_noise_vel: float = 0.15
    dr_strength: float = 1.0               # 0 = ablation (no randomization)
    reward_time: float = 0.02
    reward_progress: float = 3.0           # dense shaping: distance reduction to gate center (per m)
    reward_align: float = 0.05             # small progress-gated alignment bonus (no idle-farming)
    reward_gate: float = 10.0
    reward_gate_speed: float = 2.0
    penalty_crash: float = 20.0
    penalty_action_diff: float = 0.01
    penalty_low_alt: float = 1.5           # soft penalty below safe_alt_m
    safe_alt_m: float = 0.25
    max_episode_s: float = 30.0
    max_tilt_rad: float = np.deg2rad(70)
    pass_margin_m: float = 0.06            # aperture safety margin
    drop_prob: float = 0.02                # gate detection drop rate [EST]


def _gate_frame(normal: np.ndarray) -> np.ndarray:
    """Return world->gate basis rows [right, up, normal]."""
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, normal)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    true_up = np.cross(normal, right)
    return np.vstack([right, true_up, normal])


class GateRacingEnv:
    """Single-agent gate-sequence racing env with delayed noisy observations."""

    def __init__(self, gates: list[Gate], cfg: EnvConfig | None = None,
                 base_params: WhoopParams | None = None, seed: int = 0):
        self.gates = sorted(gates, key=lambda g: g.index)
        self.cfg = cfg or EnvConfig()
        self.base_params = base_params or WhoopParams()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.dyn = WhoopDynamics(self.base_params, dt=self.cfg.dt)
        self.params = self.base_params

    def observation_dim(self) -> int:
        return 23

    def action_dim(self) -> int:
        return 4

    def _delay_steps(self) -> int:
        # Observation history is appended once per POLICY step (ctrl_decim sim
        # steps), so convert delay_ms to policy steps, not sim dt.
        policy_dt = self.cfg.dt * self.cfg.ctrl_decim
        return max(0, int(round(self.rng.uniform(*self.cfg.delay_range_ms)
                                / 1000.0 / policy_dt)))

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.params = randomize_params(self.base_params, self.rng, self.cfg.dr_strength)
        self.dyn = WhoopDynamics(self.params, dt=self.cfg.dt)

        g0 = self.gates[0]
        n0 = np.asarray(g0.normal, dtype=float)
        n0 /= np.linalg.norm(n0)
        start = np.asarray(g0.center) - n0 * 1.2
        yaw = float(np.arctan2(n0[1], n0[0]))
        self.dyn.reset(pos=start, yaw=yaw)

        self.gate_idx = 0
        self.time_s = 0.0
        self.prev_action = np.zeros(4)
        self.delay_steps = self._delay_steps()
        self._obs_history: deque[np.ndarray] = deque(maxlen=self.delay_steps + 6)
        self._visible_history: deque[bool] = deque(maxlen=self.delay_steps + 6)

        obs = self._compute_obs(visible=True, noisy=False)
        for _ in range(self._obs_history.maxlen):
            self._obs_history.append(obs.copy())
            self._visible_history.append(True)
        return self._delayed_obs()

    def _compute_obs(self, visible: bool = True, noisy: bool = True) -> np.ndarray:
        d = self.dyn
        g = self.gates[min(self.gate_idx, len(self.gates) - 1)]
        center = np.asarray(g.center, dtype=float)
        R = _gate_frame(np.asarray(g.normal, dtype=float))

        rel_pos = R @ (center - d.pos)
        rel_vel = R @ d.vel
        fwd_gate = R @ quat_rotate(d.quat, np.array([1.0, 0.0, 0.0]))
        align_err = float(1.0 - fwd_gate[2])
        dist = float(np.linalg.norm(center - d.pos))
        if noisy and visible:
            rel_pos = rel_pos + self.rng.normal(0, self.cfg.obs_noise_pos, size=3)
            rel_vel = rel_vel + self.rng.normal(0, self.cfg.obs_noise_vel, size=3)

        return np.concatenate([
            rel_pos, rel_vel, [align_err, dist],
            d.quat, d.omega, self.prev_action,
            [self.gate_idx / max(len(self.gates) - 1, 1),
             dist / 10.0, self.delay_steps * self.cfg.dt * self.cfg.ctrl_decim,
             float(visible)],
        ]).astype(np.float32)

    def _delayed_obs(self) -> np.ndarray:
        hist = list(self._obs_history)
        idx = max(0, len(hist) - 1 - self.delay_steps)
        obs = hist[idx].copy()
        obs[-1] = float(list(self._visible_history)[idx])
        return obs

    def _crossed_current_gate(self, prev_pos: np.ndarray) -> bool:
        g = self.gates[self.gate_idx]
        center = np.asarray(g.center, dtype=float)
        normal = np.asarray(g.normal, dtype=float)
        normal /= np.linalg.norm(normal)
        d0 = float(np.dot(prev_pos - center, normal))
        d1 = float(np.dot(self.dyn.pos - center, normal))
        if not (d0 < 0.0 <= d1):
            return False
        t = (-d0) / (d1 - d0 + 1e-12)
        cross = prev_pos + t * (self.dyn.pos - prev_pos)
        R = _gate_frame(normal)
        delta = R @ (cross - center)
        limit = g.side_m / 2.0 - self.cfg.pass_margin_m
        return abs(delta[0]) <= limit and abs(delta[1]) <= limit

    def _crashed(self) -> bool:
        d = self.dyn
        if d.pos[2] < 0.05 or d.pos[2] > 3.5:
            return True
        body_up = quat_rotate(d.quat, np.array([0.0, 0.0, 1.0]))
        return np.arccos(np.clip(body_up[2], -1.0, 1.0)) > self.cfg.max_tilt_rad

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        cfg = self.cfg
        action = np.asarray(action, dtype=float).reshape(4)
        reward = -cfg.reward_time - cfg.penalty_action_diff * float(
            np.sum((action - self.prev_action) ** 2))
        done = False
        info = {"gate_passed": False, "crashed": False, "finished": False}

        # Dense shaping computed from the target gate at the start of this step
        g0 = self.gates[min(self.gate_idx, len(self.gates) - 1)]
        center = np.asarray(g0.center, dtype=float)
        start_dist = float(np.linalg.norm(center - self.dyn.pos))

        for _ in range(cfg.ctrl_decim):
            prev_pos = self.dyn.pos.copy()
            self.dyn.step(action)
            self.time_s += cfg.dt
            if self._crossed_current_gate(prev_pos):
                speed = float(np.linalg.norm(self.dyn.vel))
                reward += cfg.reward_gate + cfg.reward_gate_speed * min(speed, 8.0)
                info["gate_passed"] = True
                self.gate_idx += 1
                if self.gate_idx >= len(self.gates):
                    done = True
                    info["finished"] = True
                    break
            if self._crashed():
                reward -= cfg.penalty_crash
                done = True
                info["crashed"] = True
                break
            if self.time_s >= cfg.max_episode_s:
                done = True
                break

        # Dense progress + alignment shaping (plan §4): guides early learning
        end_dist = float(np.linalg.norm(center - self.dyn.pos))
        to_center = center - self.dyn.pos
        to_center /= np.linalg.norm(to_center) + 1e-9
        fwd = quat_rotate(self.dyn.quat, np.array([1.0, 0.0, 0.0]))
        point_score = float(np.dot(fwd, to_center))  # 1 = nose at gate center
        progress = start_dist - end_dist
        # Gate alignment reward by positive progress so hovering cannot farm it.
        reward += (cfg.reward_progress * progress
                   + cfg.reward_align * point_score * max(0.0, progress) * 5.0)
        if self.dyn.pos[2] < cfg.safe_alt_m:
            reward -= cfg.penalty_low_alt * (cfg.safe_alt_m - self.dyn.pos[2]) / cfg.safe_alt_m

        visible = self.rng.random() > cfg.drop_prob
        obs = self._compute_obs(visible=visible, noisy=True)
        self._obs_history.append(obs)
        self._visible_history.append(visible)
        self.prev_action = action.copy()
        info.update(gate_idx=self.gate_idx, time_s=self.time_s,
                    delay_steps=self.delay_steps)
        return self._delayed_obs(), float(reward), done, info

    def privileged_state(self) -> np.ndarray:
        """Critic-only true state + identified params (never given to actor)."""
        d = self.dyn
        return np.concatenate([
            d.get_state(),
            [self.params.motor_time_constant_s, self.params.k_thrust,
             self.params.mass_kg, self.delay_steps * self.cfg.dt * self.cfg.ctrl_decim],
        ]).astype(np.float32)
