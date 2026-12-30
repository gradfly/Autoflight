"""Parameterized 1S whoop dynamics for RL training (Air65 template).

No Air65/whoop model exists in Flightmare / gym-pybullet-drones / AirSim /
Isaac Lab / MuJoCo. We use a Crazyflie-2.1-scale structural template and
REPLACE all parameters with values identified on the real Air65 (P1).
Placeholders below are [ESTIMATED / MUST BE IDENTIFIED] — do NOT treat them
as measured Air65 values.

Model (Newton-Euler, body frame FLU, world frame ENU / OptiTrack):
  - PC action = CTBR [throttle, roll_rate, pitch_rate, yaw_rate], normalized
  - Betaflight rate PID (inner loop, 4-8kHz on real FC) approximated as a
    first-order rate tracker with time constant ``rate_tau_s``; inertia and
    motor authority enter through effective rate tracking.
  - 4 rotors, first-order motor lag: Omega += (Omega_cmd - Omega) * dt/T_m
  - thrust per rotor: f_i = k_f * (v_bat / v_nom)^2 * Omega_i^2
  - 1S battery sag: v_bat = clip(v_nom - sag_coeff * I_est, v_min, v_nom)
  - aerodynamic drag in body frame: -k_d_lin*v - k_d_quad*|v|*v

Selective domain randomization via ``randomize_params`` (plan §4.4): narrow
but NON-ZERO (0% randomization is known to fail sim-to-real).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

GRAVITY = 9.80665


@dataclass
class WhoopParams:
    # ---- Structural template placeholders: MUST be replaced by P1 system ID ----
    mass_kg: float = 0.035                 # ~17g frame + ~18g 1S 260mAh [EST]
    inertia: np.ndarray = field(default_factory=lambda: np.diag([1.4e-5, 1.6e-5, 2.6e-5]))
    arm_length_m: float = 0.046            # 65mm wheelbase -> arm ~46mm [EST]
    motor_time_constant_s: float = 0.04    # T_m [EST; 3"=0.04, CF2.1=0.072]
    # Chosen so max thrust / weight ~= 5.8 (Air65 Racing TWR), i.e. hover u ~= 0.17
    k_thrust: float = 2.9e-9               # f = k_f * Omega^2 (N/(rad/s)^2) [EST]
    k_drag_lin: float = 1.2e-3             # [EST]
    k_drag_quad: float = 6.0e-4            # [EST]
    k_yaw_torque: float = 2.4e-9           # yaw reaction torque coeff [EST]
    omega_max_rad_s: float = 13000.0       # 0702 30000KV @4.2V ~13krad/s [EST]
    v_nom: float = 4.2
    v_min: float = 3.4
    battery_capacity_ah: float = 0.26
    sag_coeff: float = 0.12                # [EST]
    rate_tau_s: float = 0.012              # Betaflight rate-loop lag [EST]
    max_rate_dps: float = 600.0            # [NEEDS CALIBRATION vs BF rates]
    identified: bool = False               # True only after P1 system ID

    def copy(self) -> "WhoopParams":
        return replace(self, inertia=self.inertia.copy())


# Quad-X rotor mixer, rotor order [FR, FL, RL, RR], body axes FLU.
# Rows = rotors, cols = [throttle, roll, pitch, yaw].
MIX_ROTORS = np.array([
    [1.0, +1.0, -1.0, -1.0],  # FR
    [1.0, -1.0, -1.0, +1.0],  # FL
    [1.0, -1.0, +1.0, -1.0],  # RL
    [1.0, +1.0, +1.0, +1.0],  # RR
], dtype=float)


def randomize_params(base: WhoopParams, rng: np.random.Generator,
                     strength: float = 1.0) -> WhoopParams:
    """Selective domain randomization (plan §4.4), narrow but non-zero."""
    p = base.copy()
    p.mass_kg *= 1.0 + rng.uniform(-0.10, 0.10) * strength
    p.inertia *= (1.0 + rng.uniform(-0.20, 0.20, size=3) * strength)
    p.motor_time_constant_s *= 1.0 + rng.uniform(-0.40, 0.50) * strength
    p.k_thrust *= 1.0 + rng.uniform(-0.15, 0.15) * strength
    p.k_yaw_torque *= 1.0 + rng.uniform(-0.30, 0.30) * strength
    p.k_drag_lin *= 1.0 + rng.uniform(-0.30, 0.30) * strength
    p.k_drag_quad *= 1.0 + rng.uniform(-0.30, 0.30) * strength
    p.rate_tau_s *= 1.0 + rng.uniform(-0.30, 0.30) * strength
    return p


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by unit quaternion q=[w,x,y,z]."""
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


class WhoopDynamics:
    """State vector: pos(3), vel(3), quat(4 wxyz), omega(3), rotor_omega(4), v_bat(1)."""

    def __init__(self, params: WhoopParams | None = None, dt: float = 0.01):
        self.p = params or WhoopParams()
        self.dt = dt

    def reset(self, pos=(0.0, 0.0, 0.5), yaw: float = 0.0) -> np.ndarray:
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(3)
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        self.quat = np.array([cy, 0.0, 0.0, sy])  # wxyz
        self.omega = np.zeros(3)
        # initialize rotors near hover so the drone starts trimmed, not launching
        hover_u = np.clip(self.hover_throttle(), 0.0, 1.0)
        self.rotor_omega = np.full(4, np.sqrt(hover_u) * self.p.omega_max_rad_s)
        self.v_bat = self.p.v_nom
        return self.get_state()

    def get_state(self) -> np.ndarray:
        return np.concatenate([self.pos, self.vel, self.quat,
                               self.omega, self.rotor_omega, [self.v_bat]])

    def step(self, action: np.ndarray) -> np.ndarray:
        """action = [throttle, roll_rate, pitch_rate, yaw_rate] in [0,1]/[-1,1]."""
        p = self.p
        thr = float(np.clip(action[0], 0.0, 1.0))
        rpy = np.clip(action[1:4], -1.0, 1.0)
        rate_cmd = rpy * np.deg2rad(p.max_rate_dps)

        # Betaflight rate loop: body rates track command with first-order lag.
        # Rate authority degrades if motors saturate (u clipped to [0,1]).
        u = np.clip(MIX_ROTORS @ np.array([thr, *rpy]), 0.0, 1.0)
        alpha_r = min(1.0, self.dt / max(p.rate_tau_s, 1e-4))
        self.omega += (rate_cmd - self.omega) * alpha_r

        # Motor first-order lag
        omega_cmd = np.sqrt(u) * p.omega_max_rad_s
        alpha_m = min(1.0, self.dt / max(p.motor_time_constant_s, 1e-4))
        self.rotor_omega += (omega_cmd - self.rotor_omega) * alpha_m

        # 1S voltage sag from estimated current draw
        thrust_unsag = p.k_thrust * float(np.sum(self.rotor_omega ** 2))
        current_est = thrust_unsag / max(self.v_bat, 1.0) * 3.0
        self.v_bat = float(np.clip(p.v_nom - p.sag_coeff * current_est, p.v_min, p.v_nom))
        k_f = p.k_thrust * (self.v_bat / p.v_nom) ** 2

        f = k_f * self.rotor_omega ** 2
        thrust_total = float(np.sum(f))

        # Body-frame forces: thrust +z minus aerodynamic drag
        v_body = quat_rotate(quat_conj(self.quat), self.vel)
        speed = float(np.linalg.norm(v_body))
        f_drag = -(p.k_drag_lin + p.k_drag_quad * speed) * v_body
        F_body = np.array([0.0, 0.0, thrust_total]) + f_drag
        acc = quat_rotate(self.quat, F_body) / p.mass_kg + np.array([0.0, 0.0, -GRAVITY])

        # Integrate translation + orientation
        self.vel += acc * self.dt
        self.pos += self.vel * self.dt
        wx, wy, wz = self.omega
        qw, qx, qy, qz = self.quat
        dq = 0.5 * np.array([
            -wx * qx - wy * qy - wz * qz,
            +wx * qw + wy * qz - wz * qy,
            -wx * qz + wy * qw + wz * qx,
            +wx * qy - wy * qx + wz * qw,
        ])
        self.quat = self.quat + dq * self.dt
        self.quat /= np.linalg.norm(self.quat)
        return self.get_state()

    def hover_throttle(self) -> float:
        """Approximate normalized throttle to hover (curriculum init)."""
        p = self.p
        f_per_rotor = p.mass_kg * GRAVITY / 4.0
        omega = np.sqrt(f_per_rotor / p.k_thrust)
        return float(np.clip((omega / p.omega_max_rad_s) ** 2, 0.0, 1.0))
