"""Minimal MSP v1 protocol codec for Betaflight / INAV.

Pure encode/decode, no I/O. Implements the subset needed for PC-in-the-loop
control and telemetry:

  Outbound (to FC):   MSP_SET_RAW_RC (200)
  Inbound  (from FC): MSP_API_VERSION (1), MSP_FC_VARIANT (2),
                      MSP_STATUS (101), MSP_RAW_IMU (102),
                      MSP_ATTITUDE (108), MSP_ALTITUDE (109), MSP_ANALOG (110)

MSP v1 frame layout:
    '$' 'M' '>' (to FC) or '<' (from FC) | size(1) | cmd(1) | payload(size) | crc(1)
    crc = size ^ cmd ^ payload[0] ^ ... ^ payload[size-1]
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

# ---- Command codes (MSP v1) ----
MSP_API_VERSION = 1
MSP_FC_VARIANT = 2
MSP_STATUS = 101
MSP_RAW_IMU = 102
MSP_ATTITUDE = 108
MSP_ALTITUDE = 109
MSP_ANALOG = 110
MSP_SET_RAW_RC = 200

PROTO_HEADER_OUT = b"$M>"
PROTO_HEADER_IN = b"$M<"

# RC channel neutral / range (microseconds)
RC_MIN = 1000
RC_NEUTRAL = 1500
RC_MAX = 2000
NUM_RC_CHANNELS = 16


class MSPError(Exception):
    """Base error for MSP framing / parsing."""


class MSPBadChecksum(MSPError):
    pass


class MSPBadHeader(MSPError):
    pass


class MSPUnexpectedCommand(MSPError):
    pass


@dataclass
class MSPFrame:
    cmd: int
    payload: bytes
    direction: str = ">"  # '>' to FC, '<' from FC
    crc: int = field(default=0)


def compute_crc(size: int, cmd: int, payload: bytes) -> int:
    crc = size ^ cmd
    for b in payload:
        crc ^= b
    return crc & 0xFF


def encode_frame(cmd: int, payload: bytes = b"", direction: str = ">") -> bytes:
    """Build a complete MSP v1 frame."""
    if direction not in (">", "<"):
        raise ValueError("direction must be '>' or '<'")
    size = len(payload)
    if size > 255:
        raise ValueError("MSP v1 payload exceeds 255 bytes")
    head = b"$M" + direction.encode("ascii")
    crc = compute_crc(size, cmd, payload)
    return head + bytes([size, cmd]) + payload + bytes([crc])


def decode_frame(data: bytes) -> tuple[MSPFrame, int]:
    """Decode one MSP v1 frame from the start of ``data``.

    Returns (frame, bytes_consumed). Raises MSPError on malformed input.
    Does not require the caller to strip leading noise; raises MSPBadHeader
    if the buffer does not start with '$M'.
    """
    # Minimum valid MSP v1 frame: '$M' + dir + size + cmd + crc = 6 bytes
    if len(data) < 6:
        raise MSPError("frame too short")
    if data[0:3] not in (PROTO_HEADER_OUT, PROTO_HEADER_IN):
        raise MSPBadHeader(f"bad header: {data[0:3]!r}")
    direction = chr(data[2])
    size = data[3]
    cmd = data[4]
    total = 3 + 2 + size + 1
    if len(data) < total:
        raise MSPError("incomplete frame")
    payload = data[5 : 5 + size]
    crc = data[5 + size]
    expected = compute_crc(size, cmd, payload)
    if crc != expected:
        raise MSPBadChecksum(f"cmd={cmd} got crc={crc} expected={expected}")
    return MSPFrame(cmd=cmd, payload=payload, direction=direction, crc=crc), total


def extract_frame(buffer: bytes) -> tuple[MSPFrame | None, bytes]:
    """Find and decode the first valid MSP frame in a byte stream.

    Skips leading noise and corrupt frames until '$M' is found. Returns
    (frame_or_None, remaining_buffer). On checksum failure, drops 3 bytes
    and keeps searching so the stream resynchronizes.
    """
    buf = buffer
    while True:
        idx = buf.find(b"$M")
        if idx < 0:
            return None, buf[-2:]  # keep possible partial '$M'
        buf = buf[idx:]
        if len(buf) < 5:
            return None, buf
        direction = buf[2:3]
        if direction not in (b">", b"<"):
            buf = buf[3:]
            continue
        size = buf[3]
        total = 3 + 2 + size + 1
        if len(buf) < total:
            return None, buf  # wait for more bytes
        try:
            frame, consumed = decode_frame(buf[:total])
            return frame, buf[consumed:]
        except MSPError:
            # Bad checksum/corrupt frame: drop header and resynchronize
            buf = buf[3:]
            continue


# ---- Outbound encoders ----


def encode_set_raw_rc(channels: list[int] | tuple[int, ...]) -> bytes:
    """Encode MSP_SET_RAW_RC with up to 16 channel values in microseconds."""
    if len(channels) > NUM_RC_CHANNELS:
        raise ValueError("at most 16 RC channels")
    padded = list(channels) + [RC_NEUTRAL] * (NUM_RC_CHANNELS - len(channels))
    for ch in padded:
        if not (800 <= ch <= 2200):
            raise ValueError(f"RC channel out of safe range: {ch}")
    payload = struct.pack("<" + "H" * NUM_RC_CHANNELS, *padded)
    return encode_frame(MSP_SET_RAW_RC, payload, ">")


# ---- Inbound decoders ----
# Note on units (Betaflight):
#   MSP_ATTITUDE: roll, pitch in 0.1 deg; yaw in deg [0, 359]
#   MSP_RAW_IMU:  accel in 1/512 g (16-bit), gyro in 1/16 deg/s (BF default)
#   MSP_ALTITUDE: alt in cm, vario in cm/s
#   MSP_ANALOG:   vbat in 0.1 V; newer BF appends power/rssi/current/mV


@dataclass
class Attitude:
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass
class Imu:
    accel: tuple[float, float, float]  # raw units; convert with 512.0 for g
    gyro: tuple[float, float, float]   # raw units; convert with 16.0 for deg/s


@dataclass
class Analog:
    vbat_decivolt: int
    rssi: int | None = None
    amperage_decia: int | None = None
    voltage_mv: int | None = None


@dataclass
class Status:
    cycle_time_us: int
    i2c_errors: int
    sensors: int
    flight_mode: int


def decode_attitude(payload: bytes) -> Attitude:
    if len(payload) < 6:
        raise MSPError("MSP_ATTITUDE payload too short")
    roll, pitch, yaw = struct.unpack("<hhh", payload[:6])
    return Attitude(roll / 10.0, pitch / 10.0, float(yaw))


def decode_raw_imu(payload: bytes) -> Imu:
    if len(payload) < 12:
        raise MSPError("MSP_RAW_IMU payload too short")
    vals = struct.unpack("<" + "h" * 6, payload[:12])
    return Imu(accel=vals[0:3], gyro=vals[3:6])


def decode_altitude(payload: bytes) -> tuple[int, int]:
    if len(payload) < 6:
        raise MSPError("MSP_ALTITUDE payload too short")
    return struct.unpack("<ih", payload[:6])  # alt_cm, vario_cm_s


def decode_analog(payload: bytes) -> Analog:
    if len(payload) < 1:
        raise MSPError("MSP_ANALOG payload too short")
    vbat = payload[0]
    rssi = payload[2] if len(payload) >= 3 else None
    amperage = payload[3] if len(payload) >= 4 else None
    voltage_mv = struct.unpack("<H", payload[4:6])[0] if len(payload) >= 6 else None
    return Analog(vbat, rssi, amperage, voltage_mv)


def decode_status(payload: bytes) -> Status:
    if len(payload) < 10:
        raise MSPError("MSP_STATUS payload too short")
    cycle_time, i2c_err, sensors, mode = struct.unpack("<HHHI", payload[:10])
    return Status(cycle_time, i2c_err, sensors, mode)


def decode_fc_variant(payload: bytes) -> str:
    return payload[:4].decode("ascii", errors="replace")


def decode_api_version(payload: bytes) -> tuple[int, int, int]:
    if len(payload) < 3:
        raise MSPError("MSP_API_VERSION payload too short")
    return struct.unpack("<BBB", payload[:3])
