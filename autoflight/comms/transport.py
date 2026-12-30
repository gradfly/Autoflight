"""Pluggable byte transports for MSP communication.

Supported:
  - SerialTransport: USB/UART direct (pyserial), lowest latency, for bench/SITL
  - UDPTransport:    external ESP32/WiFi MSP bridge (raw MSP over UDP)
  - TCPTransport:    external WiFi bridge running a TCP MSP server
  - MockTransport:   in-process Betaflight simulator for hardware-free self-test

NOTE: The ESP8285 soldered on BetaFPV Matrix 1S 5IN1 II is the ELRS 2.4G RX
  WiFi-update module, NOT an FC MSP bridge. Use an EXTERNAL bridge on a spare
  FC UART (or USB serial) for the PC<->FC MSP loop. See config/air65.yaml.

IMPORTANT for DroneBridge/ESP32:
  DroneBridge's ESP32 firmware may wrap MSP frames in its own frame header.
  This UDPTransport sends/receives *raw MSP v1 bytes*. If your flashed
  DroneBridge firmware expects a DB frame header, set ``wrap_dronebridge=True``
  or adapt ``_wrap``/``_unwrap`` after reading the exact firmware version.
  Do NOT assume a header format without verifying against your flashed build.
"""

from __future__ import annotations

import socket
import threading
import time
from abc import ABC, abstractmethod

from .msp_protocol import Attitude, MSPFrame, encode_frame, extract_frame


class Transport(ABC):
    @abstractmethod
    def send(self, data: bytes) -> None:
        """Send raw bytes."""

    @abstractmethod
    def recv(self, timeout: float = 0.01) -> bytes:
        """Receive available bytes (may return b'' on timeout)."""

    def close(self) -> None:
        pass


class SerialTransport(Transport):
    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.01):
        import serial  # lazy import so the module works without pyserial

        self._ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()

    def send(self, data: bytes) -> None:
        self._ser.write(data)

    def recv(self, timeout: float = 0.01) -> bytes:
        self._ser.timeout = timeout
        return self._ser.read(4096)

    def close(self) -> None:
        self._ser.close()


class UDPTransport(Transport):
    """Raw MSP v1 over UDP to an external ESP32/ESP8266 WiFi MSP bridge.

    Recommended over TCP for 50Hz closed-loop control: no retransmit jitter.
    """
    def __init__(self, target_ip: str, target_port: int,
                 local_ip: str = "0.0.0.0", local_port: int = 0,
                 timeout: float = 0.01):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((local_ip, local_port))
        self._sock.settimeout(timeout)
        self._target = (target_ip, target_port)

    def send(self, data: bytes) -> None:
        self._sock.sendto(data, self._target)

    def recv(self, timeout: float = 0.01) -> bytes:
        self._sock.settimeout(timeout)
        try:
            data, _ = self._sock.recvfrom(4096)
            return data
        except socket.timeout:
            return b""

    def close(self) -> None:
        self._sock.close()


class TCPTransport(Transport):
    """Raw MSP v1 over TCP to a WiFi bridge running a TCP server.

    Many external bridge firmwares (e.g. MSPWifiBridge on ESP8266/ESP32) expose a TCP server
    (commonly port 5760). TCP avoids packet loss but retransmission adds
    latency jitter; prefer UDPTransport for high-rate control if supported.
    """
    def __init__(self, target_ip: str, target_port: int = 5760,
                 timeout: float = 0.01, connect_timeout: float = 2.0):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(connect_timeout)
        self._sock.connect((target_ip, target_port))
        self._sock.settimeout(timeout)

    def send(self, data: bytes) -> None:
        self._sock.sendall(data)

    def recv(self, timeout: float = 0.01) -> bytes:
        self._sock.settimeout(timeout)
        try:
            return self._sock.recv(4096)
        except socket.timeout:
            return b""

    def close(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()


class MockTransport(Transport):
    """In-process Betaflight mock responding to MSP_SET_RAW_RC with synthetic telemetry.

    Useful for validating the client loop, heartbeat, failsafe and rc_mapping
    without hardware. Physics is intentionally trivial (attitude follows RC
    with a first-order lag); do NOT use for dynamics validation.
    """

    def __init__(self, latency_s: float = 0.005):
        self._lock = threading.Lock()
        self._rx_buffer = bytearray()
        self._out_buffer = bytearray()
        self._channels = [1500] * 16
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._latency = latency_s
        self._last_update = time.perf_counter()
        self._armed = False

    def send(self, data: bytes) -> None:
        # Parse any MSP_SET_RAW_RC frames, respond to queries
        buf = data
        while True:
            frame, buf = extract_frame(buf)
            if frame is None:
                break
            self._handle_frame(frame)

    def _handle_frame(self, frame: MSPFrame) -> None:
        import struct
        from .msp_protocol import (
            MSP_API_VERSION, MSP_ANALOG, MSP_ATTITUDE, MSP_FC_VARIANT,
            MSP_RAW_IMU, MSP_SET_RAW_RC, MSP_STATUS,
        )
        with self._lock:
            if frame.cmd == MSP_SET_RAW_RC and len(frame.payload) >= 8:
                self._channels = list(struct.unpack("<8H", frame.payload[:16]))
                self._armed = self._channels[4] >= 1700  # AUX1 as mock arm switch
                # trivial first-order attitude response to stick deflection
                dt = min(time.perf_counter() - self._last_update, 0.1)
                self._last_update = time.perf_counter()
                alpha = min(1.0, dt / 0.05)
                roll_cmd = (self._channels[0] - 1500) / 500.0 * 45.0
                pitch_cmd = (self._channels[1] - 1500) / 500.0 * 45.0
                yaw_rate = (self._channels[2] - 1500) / 500.0 * 200.0
                self._roll += (roll_cmd - self._roll) * alpha
                self._pitch += (pitch_cmd - self._pitch) * alpha
                self._yaw = (self._yaw + yaw_rate * dt) % 360.0
            elif frame.cmd == MSP_API_VERSION:
                self._queue(encode_frame(MSP_API_VERSION, bytes([1, 4, 5]), "<"))
            elif frame.cmd == MSP_FC_VARIANT:
                self._queue(encode_frame(MSP_FC_VARIANT, b"BTFL", "<"))
            elif frame.cmd == MSP_STATUS:
                payload = struct.pack("<HHHI", 125, 0, 0x0B, 0x00000001 if self._armed else 0) + b"\x00"
                self._queue(encode_frame(MSP_STATUS, payload, "<"))
            elif frame.cmd == MSP_ATTITUDE:
                payload = struct.pack("<hhh",
                                      int(self._roll * 10), int(self._pitch * 10),
                                      int(self._yaw))
                self._queue(encode_frame(MSP_ATTITUDE, payload, "<"))
            elif frame.cmd == MSP_RAW_IMU:
                payload = struct.pack("<" + "h" * 6, 512, 0, 512, 0, 0, 0)
                self._queue(encode_frame(MSP_RAW_IMU, payload, "<"))
            elif frame.cmd == MSP_ANALOG:
                self._queue(encode_frame(MSP_ANALOG, bytes([42, 0, 90, 5]) + struct.pack("<H", 4200), "<"))

    def _queue(self, frame: bytes) -> None:
        self._out_buffer.extend(frame)

    def recv(self, timeout: float = 0.01) -> bytes:
        with self._lock:
            out = bytes(self._out_buffer)
            self._out_buffer.clear()
        if out:
            time.sleep(min(self._latency, timeout))
        return out

    def get_channels(self) -> list[int]:
        with self._lock:
            return list(self._channels)
