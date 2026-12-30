"""Unit tests for MSP codec, RC mapping and MspClient loop (no hardware needed)."""

import struct
import time
from contextlib import contextmanager

from autoflight.comms.msp_protocol import (
    MSP_ATTITUDE, MSP_ANALOG, MSP_API_VERSION, MSP_SET_RAW_RC, MSP_STATUS,
    MSPBadChecksum, MSPError,
    decode_altitude, decode_analog, decode_attitude, decode_status,
    decode_frame, encode_frame, encode_set_raw_rc, extract_frame, compute_crc,
)
from autoflight.comms.rc_mapping import RcMapConfig, RcMapper
from autoflight.comms.client import MspClient
from autoflight.comms.transport import MockTransport, TCPTransport, UDPTransport


@contextmanager
def raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def test_frame_roundtrip():
    payload = b"\x01\x02\x03"
    frame = encode_frame(MSP_API_VERSION, payload, "<")
    decoded, rest = extract_frame(frame)
    assert decoded is not None
    assert decoded.cmd == MSP_API_VERSION
    assert decoded.payload == payload
    assert decoded.direction == "<"
    assert rest == b""


def test_bad_checksum():
    frame = bytearray(encode_frame(MSP_ATTITUDE, b"\x00" * 6, "<"))
    frame[-1] ^= 0xFF
    with raises(MSPBadChecksum):
        decode_frame(bytes(frame))
    # extract_frame resynchronizes by skipping corrupt bytes
    good = encode_frame(MSP_API_VERSION, bytes([1, 4, 5]), "<")
    decoded, _ = extract_frame(bytes(frame) + good)
    assert decoded is not None and decoded.cmd == MSP_API_VERSION


def test_extract_with_leading_noise_and_partial():
    frame = encode_frame(MSP_ATTITUDE, struct.pack("<hhh", 100, -50, 90), "<")
    stream = b"\x00\x99junk" + frame + b"$M<"
    decoded, rest = extract_frame(stream)
    assert decoded is not None and decoded.cmd == MSP_ATTITUDE
    assert rest.endswith(b"$M<")  # partial header preserved


def test_decode_telemetry():
    att = decode_attitude(struct.pack("<hhh", 123, -45, 270))
    assert (att.roll_deg, att.pitch_deg, att.yaw_deg) == (12.3, -4.5, 270.0)
    assert decode_altitude(struct.pack("<ih", 250, -12)) == (250, -12)
    an = decode_analog(bytes([42, 0, 90, 5]) + struct.pack("<H", 4200))
    assert an.vbat_decivolt == 42 and an.voltage_mv == 4200
    st = decode_status(struct.pack("<HHHI", 125, 0, 11, 1) + b"\x00")
    assert st.cycle_time_us == 125 and st.flight_mode == 1


def test_set_raw_rc_payload():
    frame = encode_set_raw_rc([1500, 1500, 1500, 1000])
    decoded, _ = extract_frame(frame)
    assert decoded.cmd == MSP_SET_RAW_RC
    ch = struct.unpack("<16H", decoded.payload)
    assert ch[:4] == (1500, 1500, 1500, 1000)
    assert ch[4:] == (1500,) * 12


def test_rc_mapper_limits_and_slew():
    mapper = RcMapper(RcMapConfig(max_slew_us=100.0))
    ch = mapper.ctbr_to_channels((1.0, 1.0, -1.0, 1.0))
    assert ch[0] == 1500 + 100  # roll (2000 target) slew-limited from neutral
    assert ch[3] == 1500 + 100  # throttle (2000 target) slew-limited from neutral
    ch2 = mapper.ctbr_to_channels((1.0, 1.0, -1.0, 1.0))
    assert ch2[0] == 1600 + 100
    assert ch2[3] == 1600 + 100


def test_client_heartbeat_and_telemetry():
    transport = MockTransport()
    client = MspClient(transport, rate_hz=50, telemetry_hz=50, cmd_timeout_s=0.5)
    client.start()
    client.set_action((0.3, 0.1, 0.0, -0.1))
    time.sleep(0.25)
    assert client.sent_frames >= 8
    t = client.telemetry
    assert t.attitude is not None and t.analog is not None
    assert t.attitude.roll_deg != 0.0  # mock responded to roll stick
    assert client.failsafe is False
    client.stop()


def test_tcp_transport_loopback():
    import socket
    import threading

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    received = []

    def server():
        conn, _ = srv.accept()
        data = conn.recv(4096)
        received.append(data)
        conn.sendall(encode_frame(MSP_API_VERSION, bytes([1, 4, 5]), "<"))
        conn.close()
        srv.close()

    th = threading.Thread(target=server, daemon=True)
    th.start()
    client = TCPTransport("127.0.0.1", port, connect_timeout=2.0)
    frame = encode_set_raw_rc([1500] * 8)
    client.send(frame)
    reply = client.recv(timeout=0.5)
    th.join(timeout=2.0)
    client.close()
    assert received and received[0] == frame
    decoded, _ = extract_frame(reply)
    assert decoded is not None and decoded.cmd == MSP_API_VERSION


def test_udp_transport_loopback():
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.settimeout(0.5)
    tx = UDPTransport("127.0.0.1", port)
    frame = encode_set_raw_rc([1500] * 8)
    tx.send(frame)
    got, _ = sock.recvfrom(4096)
    tx.close()
    sock.close()
    assert got == frame


def test_client_failsafe_flag():
    client = MspClient(MockTransport(), rate_hz=50, cmd_timeout_s=0.05)
    client.set_action((0.2, 0.0, 0.0, 0.0))
    assert client.failsafe is False
    time.sleep(0.08)
    assert client.failsafe is True


def test_client_failsafe_sends_safe_neutral_rc():
    """On command staleness, send centered attitude + throttle down, keep frames flowing."""
    transport = MockTransport()
    client = MspClient(transport, rate_hz=50, telemetry_hz=20, cmd_timeout_s=0.06)
    client.start()
    client.set_action((0.9, 0.8, 0.5, -0.4))  # high throttle + hard stick
    time.sleep(0.25)  # > cmd_timeout_s: failsafe should have converged via slew
    assert client.failsafe is True
    assert client.failsafe_sent_frames > 0

    ch = transport.get_channels()
    assert abs(ch[0] - 1500) <= 1  # roll centered
    assert abs(ch[1] - 1500) <= 1  # pitch centered
    assert abs(ch[2] - 1500) <= 1  # yaw centered
    assert abs(ch[3] - 1000) <= 1  # throttle down (min)
    assert ch[4] == 1000           # AUX1 arm stays off

    # Must keep sending during failsafe (not stop -> avoids 300ms BF RX fallback)
    n = client.sent_frames
    time.sleep(0.10)
    assert client.sent_frames > n

    # Fresh action clears failsafe and resumes normal command
    client.set_action((0.5, 0.0, 0.0, 0.0))
    assert client.failsafe is False
    time.sleep(0.05)  # < cmd_timeout_s; allow a few 50Hz frames for slew
    assert client.failsafe is False
    assert transport.get_channels()[3] > 1200  # throttle back up
    client.stop()


def test_client_custom_failsafe_action():
    """Custom failsafe_action (e.g. gentle descent throttle) is honored."""
    transport = MockTransport()
    client = MspClient(transport, rate_hz=50, telemetry_hz=20, cmd_timeout_s=0.05,
                       failsafe_action=(0.1, 0.0, 0.0, 0.0))  # 10% throttle descent
    client.start()
    client.set_action((0.8, 0.0, 0.0, 0.0))
    time.sleep(0.25)
    assert client.failsafe is True
    ch = transport.get_channels()
    assert abs(ch[3] - 1100) <= 1  # 1000 + 0.1*1000
    client.stop()
