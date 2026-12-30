"""CTBR (Collective Thrust + Body Rates) -> Betaflight MSP_SET_RAW_RC mapping.

Betaflight Acro/Rate mode expects AERT channel order on MSP_SET_RAW_RC:
  CH1 Roll, CH2 Pitch, CH3 Yaw, CH4 Throttle, CH5..AUX (1000-2000 us).

Action convention (normalized):
  a = [throttle, roll_rate, pitch_rate, yaw_rate]
  throttle in [0, 1] (0 = idle, 1 = full)
  rates in [-1, 1] (normalized desired body angular rate)

Rate scaling to RC microseconds depends on the Betaflight rates profile
(RC Rate / Rates / Super Rate). The defaults here are linear placeholders;
calibrate ``rate_scale_deg_s`` against your Betaflight rates settings before
flight (see config/air65.yaml). This mapping is a known sim-to-real
calibration point, NOT a fixed constant.
"""

from __future__ import annotations

from dataclasses import dataclass

from .msp_protocol import RC_MAX, RC_MIN, RC_NEUTRAL


@dataclass
class RcMapConfig:
    # Max commanded body rate (deg/s) at full stick, per Betaflight rates profile
    max_roll_rate_dps: float = 600.0
    max_pitch_rate_dps: float = 600.0
    max_yaw_rate_dps: float = 400.0
    # Throttle endpoints in us (min ~ 1000, max ~ 2000); idle should be above
    # motor stop but low enough to stay safe; calibrate on bench
    throttle_min_us: int = 1000
    throttle_max_us: int = 2000
    # AUX1 arm channel (kept as a safety handle; arm via physical switch in flight)
    aux1_arm_us: int = 1000
    # Max per-cycle change in microseconds (slew limit to protect 1S battery/motors)
    max_slew_us: float = 400.0


class RcMapper:
    def __init__(self, cfg: RcMapConfig | None = None):
        self.cfg = cfg or RcMapConfig()
        self._prev = [RC_NEUTRAL] * 8

    def ctbr_to_channels(self, action: tuple[float, float, float, float]) -> list[int]:
        """Map [throttle, roll, pitch, yaw] to 8 RC channel values in us."""
        thr, roll, pitch, yaw = action
        thr = max(0.0, min(1.0, float(thr)))
        roll = max(-1.0, min(1.0, float(roll)))
        pitch = max(-1.0, min(1.0, float(pitch)))
        yaw = max(-1.0, min(1.0, float(yaw)))

        ch1 = RC_NEUTRAL + roll * 500.0
        ch2 = RC_NEUTRAL + pitch * 500.0
        ch3 = RC_NEUTRAL + yaw * 500.0
        ch4 = self.cfg.throttle_min_us + thr * (self.cfg.throttle_max_us - self.cfg.throttle_min_us)
        target = [ch1, ch2, ch3, ch4,
                  self.cfg.aux1_arm_us, RC_NEUTRAL, RC_NEUTRAL, RC_NEUTRAL]

        # slew limit on all channels
        out = []
        for t, p in zip(target, self._prev):
            delta = max(-self.cfg.max_slew_us, min(self.cfg.max_slew_us, t - p))
            v = p + delta
            out.append(int(round(max(RC_MIN, min(RC_MAX, v)))))
        self._prev = out
        return out

    def reset(self) -> None:
        self._prev = [RC_NEUTRAL] * 8
