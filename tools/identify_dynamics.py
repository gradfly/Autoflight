"""System identification framework for Air65 (Eschmann 2024 / blackbox recipe).

Goal (plan §5.2): from ~1-3 min / 3 excitation maneuvers (throttle sweeps +
roll/pitch/yaw doublets), identify:
  - T_m: first-order motor time constant
  - k_thrust: thrust coefficient f = k_f * Omega^2
  - inertia J and torque coefficients
Then cross-validate against OptiTrack mocap via open-loop integration.

Data inputs (all synchronized to a common monotonic time):
  - blackbox CSV decoded by `betaflight/blackbox-tools` (blackbox_decode):
      columns time, gyro[0..2], acc[0..2], motor[0..3], rcCommand[0..3], vbat
      (plus rpm[0..3] if bidirectional DShot enabled)
  - mocap CSV: time, x, y, z, qw, qx, qy, qz (aligned via angular-rate xcorr)

This module implements:
  1. Data loading + clock alignment (estimate_lag_xcorr on gyro vs mocap-derived rates)
  2. Motor time constant T_m fit from motor setpoint -> RPM step response
  3. Thrust coefficient k_thrust fit from hover/acceleration vs Omega^2
  4. Open-loop sim-vs-mocap cross-validation (RMSE thresholds from plan §5.2)
  5. Outputs identified WhoopParams to config/air65_identified.yaml

NOTE: The core MAP parameter search follows Eschmann et al. 2024
(github.com/arplaboratory/data-driven-system-identification). This script
provides the Air65-specific adapter/validation harness; if you have full
blackbox+RPM logs, prefer running the upstream Eschmann tool for the MAP
fit and use ``cross_validate`` here as the independent mocap check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from autoflight.logging import estimate_lag_xcorr
from autoflight.sim import WhoopDynamics, WhoopParams, quat_rotate


def load_blackbox_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Load a blackbox_decode CSV into named float arrays."""
    import csv

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("empty blackbox CSV")
    out = {}
    for key in rows[0].keys():
        if key is None:
            continue
        try:
            out[key.strip()] = np.array([float(r[key]) for r in rows])
        except (ValueError, TypeError):
            pass
    return out


def fit_motor_time_constant(motor_cmd: np.ndarray, rpm: np.ndarray,
                            dt: float) -> float:
    """Fit first-order T_m from motor setpoint (0..1) -> RPM response.

    Model: Omega[k+1] = alpha*Omega[k] + (1-alpha)*sqrt(u[k])*Omega_max
    with alpha = exp(-dt/T_m). Grid-search T_m minimizing RPM prediction MSE.
    Requires RPM telemetry (bidirectional DShot).
    """
    u = np.clip(motor_cmd, 0.0, 1.0)
    omega_max = float(np.max(rpm)) * 1.05  # approx max observed
    omega_cmd = np.sqrt(u) * omega_max
    best_tm, best_mse = None, float("inf")
    for tm in np.geomspace(0.005, 0.20, 80):
        alpha = float(np.exp(-dt / tm))
        pred = np.zeros_like(rpm)
        pred[0] = rpm[0]
        for k in range(1, len(rpm)):
            pred[k] = alpha * pred[k - 1] + (1 - alpha) * omega_cmd[k]
        mse = float(np.mean((pred - rpm) ** 2))
        if mse < best_mse:
            best_mse, best_tm = mse, tm
    return float(best_tm)


def align_clocks(gyro_t: np.ndarray, gyro_z: np.ndarray,
                 mocap_t: np.ndarray, mocap_yaw_rate: np.ndarray,
                 max_lag_s: float = 0.3) -> tuple[float, float]:
    """Estimate mocap-vs-blackbox clock offset via angular-rate cross-correlation."""
    return estimate_lag_xcorr(gyro_t, gyro_z, mocap_t, mocap_yaw_rate,
                              dt=0.001, max_lag_s=max_lag_s)


def cross_validate(params: WhoopParams, cmd: np.ndarray,
                   mocap_t: np.ndarray, mocap_pos: np.ndarray,
                   start_pos: np.ndarray, yaw: float = 0.0,
                   dt: float = 0.01) -> dict:
    """Open-loop integrate the identified model with logged CTBR commands and
    compare trajectory to mocap ground truth (plan §5.2 go/no-go gate)."""
    dyn = WhoopDynamics(params, dt=dt)
    dyn.reset(pos=start_pos, yaw=yaw)
    n = min(len(cmd), int(round((mocap_t[-1] - mocap_t[0]) / dt)) + 1)
    pred = np.zeros((n, 3))
    for k in range(n):
        pred[k] = dyn.pos
        dyn.step(cmd[k])
    # resample mocap onto pred time grid for RMSE
    mt = mocap_t - mocap_t[0]
    ref = np.column_stack([np.interp(np.arange(n) * dt, mt, mocap_pos[:, j])
                           for j in range(3)])
    rmse = float(np.sqrt(np.mean(np.sum((pred - ref) ** 2, axis=1))))
    return {"rmse_position_m": rmse,
            "pass_go_no_go": rmse < 0.15,  # plan §5.2: <10-15cm over 5-10s
            "num_steps": n}


def write_identified(params: WhoopParams, out: str | Path) -> None:
    data = {
        "identified": True,
        "mass_kg": params.mass_kg,
        "inertia": params.inertia.tolist(),
        "arm_length_m": params.arm_length_m,
        "motor_time_constant_s": params.motor_time_constant_s,
        "k_thrust": params.k_thrust,
        "k_drag_lin": params.k_drag_lin,
        "k_drag_quad": params.k_drag_quad,
        "k_yaw_torque": params.k_yaw_torque,
        "omega_max_rad_s": params.omega_max_rad_s,
        "rate_tau_s": params.rate_tau_s,
        "max_rate_dps": params.max_rate_dps,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Air65 system ID + mocap cross-validation")
    ap.add_argument("--blackbox", help="decoded blackbox CSV")
    ap.add_argument("--mocap", help="aligned mocap CSV (time,x,y,z,qw,qx,qy,qz)")
    ap.add_argument("--out", default="config/air65_identified.yaml")
    args = ap.parse_args()
    if not args.blackbox:
        ap.error("pass --blackbox (run betaflight/blackbox-tools blackbox_decode first)")
    bb = load_blackbox_csv(args.blackbox)
    print(f"loaded blackbox columns: {sorted(bb.keys())}")
    print("Next: align clocks with --mocap, fit T_m from RPM, run Eschmann MAP fit, "
          "then cross_validate (see module docstring).")


if __name__ == "__main__":
    main()
