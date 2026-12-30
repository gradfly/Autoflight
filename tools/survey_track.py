"""Convert a mocap gate survey CSV into a validated Track 1 YAML.

Usage:
    python tools/survey_track.py --csv data/track/track1_mocap.csv \
        --out data/track/track1.yaml

CSV columns: index,cx,cy,cz,nx,ny,nz[,label]
Coordinates in meters, OptiTrack world frame. Normal points in the direction
the drone should fly through the gate. See plan §3 and §5.
"""

from __future__ import annotations

import argparse

from autoflight.track import import_mocap_survey


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=float, default=0.6096)
    ap.add_argument("--name", default="RaceGOW6 Track 1")
    args = ap.parse_args()

    track = import_mocap_survey(args.csv, side_m=args.side, name=args.name)
    track.to_yaml(args.out)
    print(f"validated {len(track.gates)} gates -> {args.out}")
    for g in track.ordered_gates():
        c = g.corners_world()
        print(f"  gate {g.index}: center={g.center} normal={g.normal} "
              f"corner0={tuple(round(float(x), 3) for x in c[0])}")


if __name__ == "__main__":
    main()
