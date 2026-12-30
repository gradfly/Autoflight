"""Run all offline self-tests (zero hardware, zero pytest required).

Usage: python tests/run_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import (
    test_msp, test_track_and_calib, test_sync_logger, test_gate_pnp, test_sim,
    test_identify, test_rl, test_min_time_baseline, test_gate_detector,
)

MODULES = [
    test_msp, test_track_and_calib, test_sync_logger, test_gate_pnp, test_sim,
    test_identify, test_rl, test_min_time_baseline, test_gate_detector,
]


def main() -> int:
    total = 0
    for mod in MODULES:
        names = sorted(n for n in dir(mod) if n.startswith("test_"))
        for n in names:
            getattr(mod, n)()
            print(f"PASS {mod.__name__}.{n}")
            total += 1
    print(f"\nALL {total} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
