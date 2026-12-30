"""Hardware-free bench smoke test of the P0 software chain.

Runs MspClient against MockTransport at 50Hz for a few seconds, logs frames,
commands and telemetry through SyncLogger, and reports heartbeat rate,
telemetry freshness and measured pipeline latency.

Usage (offline / MockTransport):
    python tools/bench_smoke.py --duration 3.0 --out data/logs/bench_smoke.jsonl

Usage (real FC over BT SPP / USB serial — REMOVE PROPELLERS FIRST):
    python tools/bench_smoke.py --port COM3 --baud 115200 --duration 3.0

This validates: MSP heartbeat/failsafe, telemetry polling, RC mapping/slew,
sync logging, latency stats. Real-port mode sends neutral/low-throttle RC only
(no ARM) to verify MSP round-trip and telemetry; it does NOT validate flight,
camera latency or dynamics — those require full P0 hardware steps.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoflight.comms import MspClient, MockTransport, SerialTransport
from autoflight.logging import SyncLogger, load_log, pipeline_latency_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--out", default="data/logs/bench_smoke.jsonl")
    ap.add_argument("--port", default=None,
                    help="real serial/BT SPP COM port (e.g. COM3). REMOVE PROPELLERS FIRST")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    real = args.port is not None
    if real:
        print("=" * 60)
        print("REAL FC LINK MODE — REMOVE ALL PROPELLERS BEFORE RUNNING!")
        print("Sending neutral RC (throttle=0, AUX1=1000 -> no ARM).")
        print("=" * 60)
        transport = SerialTransport(args.port, baudrate=args.baud)
    else:
        transport = MockTransport()

    client = MspClient(transport, rate_hz=args.rate, telemetry_hz=20,
                       cmd_timeout_s=0.25)
    with SyncLogger(args.out) as log:
        client.start()
        t0 = time.perf_counter()
        step = 0
        while time.perf_counter() - t0 < args.duration:
            t = time.perf_counter() - t0
            if real:
                # Safe neutral: throttle 0 (1000us), zero rates, AUX1=1000 (no arm)
                action = (0.0, 0.0, 0.0, 0.0)
            else:
                action = (0.25 + 0.1 * math.sin(2 * t),
                          0.1 * math.sin(3 * t),
                          0.05 * math.cos(2 * t),
                          0.05 * math.sin(t))
            client.set_action(action)
            log.log("frame", idx=step)
            log.log("cmd", ctbr=list(action))
            if client.telemetry.attitude is not None:
                a = client.telemetry.attitude
                log.log("eskf", roll=a.roll_deg, pitch=a.pitch_deg, yaw=a.yaw_deg)
            step += 1
            time.sleep(1.0 / 60.0)  # simulate 60fps capture
        client.stop()

    rows = load_log(args.out)
    stats = pipeline_latency_stats(rows)
    print(f"mode={'REAL:' + args.port if real else 'MOCK'}  duration={args.duration}s  "
          f"sent_frames={client.sent_frames}  "
          f"effective_hz={client.sent_frames / args.duration:.1f}")
    print(f"telemetry_polls={client.telemetry.poll_count}  "
          f"last_attitude={client.telemetry.attitude}  "
          f"last_analog={client.telemetry.analog}")
    print(f"pipeline_latency ({'real' if real else 'simulated'}): {stats}")


if __name__ == "__main__":
    main()
