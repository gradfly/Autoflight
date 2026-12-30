"""MspClient: 25-50Hz heartbeat RC sender + telemetry poller + failsafe.

Design notes:
  - A dedicated sender thread maintains MSP_SET_RAW_RC at ``rate_hz`` even if
    the caller stops updating actions. Betaflight 2026.6+ falls back to the
    physical receiver after ``RX_MSP_RC_FRAME_FRESH_MS = 300`` of MSP silence,
    so we NEVER stop sending; instead, on command staleness we continuously
    send a SAFE neutral RC (attitude centered + throttle down) until fresh
    actions resume. This matches the official "MSP Companion Computer Control"
    guidance and avoids holding a stale attitude/throttle command in the air.
  - Telemetry is polled in a round-robin at a lower rate; MSP is request/response,
    so avoid spamming the FC (Betaflight/MSP guidance).
  - The PHYSICAL receiver ARM/kill (ELRS on UART3) remains the ultimate
    authority on the aircraft; ``msp_override_channels_mask`` limits which
    channels the PC may drive.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .msp_protocol import (
    MSP_ALTITUDE, MSP_ANALOG, MSP_ATTITUDE, MSP_RAW_IMU, MSP_STATUS,
    MSP_SET_RAW_RC, Attitude, Imu, Analog, Status,
    decode_altitude, decode_analog, decode_attitude, decode_raw_imu,
    decode_status, encode_frame, encode_set_raw_rc, extract_frame,
)
from .rc_mapping import RcMapConfig, RcMapper
from .transport import Transport


@dataclass
class Telemetry:
    attitude: Attitude | None = None
    imu: Imu | None = None
    analog: Analog | None = None
    status: Status | None = None
    altitude_cm: int | None = None
    vario_cm_s: int | None = None
    last_rx_time: float = field(default_factory=time.perf_counter)
    poll_count: int = 0


class MspClient:
    TELEMETRY_CMDS = (MSP_ATTITUDE, MSP_ANALOG, MSP_STATUS, MSP_RAW_IMU, MSP_ALTITUDE)

    def __init__(self, transport: Transport, rate_hz: float = 50.0,
                 telemetry_hz: float = 10.0,
                 cmd_timeout_s: float = 0.25,
                 rc_cfg: RcMapConfig | None = None,
                 failsafe_action: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)):
        """Create an MSP client.

        ``failsafe_action`` is CTBR ``[throttle, roll, pitch, yaw]`` sent while
        commands are stale. Default ``(0, 0, 0, 0)`` = attitude centered
        (roll/pitch/yaw = 1500us) + throttle down (1000us); slew-limited by
        ``RcMapper`` so the descent is gradual, not a step.
        """
        if not (5.0 <= rate_hz <= 100.0):
            raise ValueError("rate_hz should be in [5, 100]")
        if cmd_timeout_s <= 0.0:
            raise ValueError("cmd_timeout_s must be positive")
        self.transport = transport
        self.period = 1.0 / rate_hz
        self.telemetry_period = 1.0 / telemetry_hz
        self.cmd_timeout_s = cmd_timeout_s
        self.mapper = RcMapper(rc_cfg)
        self.failsafe_action = tuple(float(v) for v in failsafe_action)
        self.telemetry = Telemetry()

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._action = (0.0, 0.0, 0.0, 0.0)
        self._last_action_time = time.perf_counter()
        self._rx_buffer = bytearray()
        self._poll_idx = 0
        self._last_poll = 0.0
        self._last_send = 0.0
        self._sent_frames = 0
        self._failsafe_sent_frames = 0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="msp-client")

    def start(self) -> None:
        if not self._thread.is_alive():
            self._stop.clear()
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.transport.close()

    def set_action(self, ctbr: tuple[float, float, float, float]) -> None:
        """Update desired [throttle, roll, pitch, yaw]; clears failsafe.

        If this is not called within ``cmd_timeout_s``, the sender thread
        automatically falls back to ``failsafe_action`` (centered attitude +
        throttle down) while continuing to send MSP RC frames.
        """
        with self._lock:
            self._action = tuple(float(v) for v in ctbr)
            self._last_action_time = time.perf_counter()

    @property
    def failsafe(self) -> bool:
        """True if no fresh action arrived within cmd_timeout_s (sending safe RC)."""
        with self._lock:
            return (time.perf_counter() - self._last_action_time) > self.cmd_timeout_s

    @property
    def sent_frames(self) -> int:
        return self._sent_frames

    @property
    def failsafe_sent_frames(self) -> int:
        """Number of RC frames sent in failsafe (safe neutral) state."""
        return self._failsafe_sent_frames

    def _loop(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            # 1. heartbeat RC frame (always) — falls back to safe neutral on staleness
            if now - self._last_send >= self.period:
                with self._lock:
                    fs = (now - self._last_action_time) > self.cmd_timeout_s
                    action = self.failsafe_action if fs else self._action
                channels = self.mapper.ctbr_to_channels(action)
                self.transport.send(encode_set_raw_rc(channels))
                self._sent_frames += 1
                if fs:
                    self._failsafe_sent_frames += 1
                self._last_send = now
            # 2. poll one telemetry command (round-robin)
            if now - self._last_poll >= self.telemetry_period:
                cmd = self.TELEMETRY_CMDS[self._poll_idx % len(self.TELEMETRY_CMDS)]
                self._poll_idx += 1
                self.transport.send(encode_frame(cmd, b"", ">"))
                self._last_poll = now
            # 3. drain inbound bytes and parse
            try:
                chunk = self.transport.recv(timeout=0.002)
            except Exception:
                chunk = b""
            if chunk:
                self._rx_buffer.extend(chunk)
                while True:
                    frame, rest = extract_frame(bytes(self._rx_buffer))
                    self._rx_buffer = bytearray(rest)
                    if frame is None:
                        break
                    self._on_frame(frame)
            else:
                time.sleep(0.001)

    def _on_frame(self, frame) -> None:
        if frame.direction != "<":
            return
        t = self.telemetry
        try:
            if frame.cmd == MSP_ATTITUDE:
                t.attitude = decode_attitude(frame.payload)
            elif frame.cmd == MSP_RAW_IMU:
                t.imu = decode_raw_imu(frame.payload)
            elif frame.cmd == MSP_ANALOG:
                t.analog = decode_analog(frame.payload)
            elif frame.cmd == MSP_STATUS:
                t.status = decode_status(frame.payload)
            elif frame.cmd == MSP_ALTITUDE:
                t.altitude_cm, t.vario_cm_s = decode_altitude(frame.payload)
            else:
                return
            t.last_rx_time = time.perf_counter()
            t.poll_count += 1
        except Exception:
            # ignore malformed payloads, keep running
            return
