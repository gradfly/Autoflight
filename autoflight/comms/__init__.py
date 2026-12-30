"""MSP communication layer for Betaflight/INAV."""

from .msp_protocol import (
    MSPFrame, MSPError, MSPBadChecksum, MSPBadHeader,
    encode_frame, decode_frame, extract_frame, encode_set_raw_rc,
    Attitude, Imu, Analog, Status,
    decode_attitude, decode_raw_imu, decode_altitude, decode_analog, decode_status,
)
from .rc_mapping import RcMapConfig, RcMapper
from .client import MspClient, Telemetry
from .transport import (
    Transport, SerialTransport, UDPTransport, TCPTransport, MockTransport,
)

__all__ = [
    "MSPFrame", "MSPError", "MSPBadChecksum", "MSPBadHeader",
    "encode_frame", "decode_frame", "extract_frame", "encode_set_raw_rc",
    "Attitude", "Imu", "Analog", "Status",
    "decode_attitude", "decode_raw_imu", "decode_altitude", "decode_analog", "decode_status",
    "RcMapConfig", "RcMapper", "MspClient", "Telemetry",
    "Transport", "SerialTransport", "UDPTransport", "TCPTransport", "MockTransport",
]
