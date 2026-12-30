"""Track 1 gate geometry model, mocap survey import and consistency checks.

Coordinate convention (right-handed, world frame as defined by OptiTrack):
  - Gate center C (m)
  - Gate normal n (unit vector, direction of intended travel through the gate)
  - Gate inner side length s (m), default 0.6096 (24 inch)
  - Four inner corners in world frame derived from (C, n, s) using a stable
    up reference (world +Z); order: TL, TR, BR, BL when viewed along -n.

IMPORTANT: ``detect_inner_corners`` in config/air65.yaml must match the survey
convention. PVC pipe thickness is non-negligible; mixing inner/outer corners
injects several cm of position error directly into PnP.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import yaml


DEFAULT_GATE_SIDE_M = 0.6096  # 24 inch


@dataclass
class Gate:
    index: int
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    side_m: float = DEFAULT_GATE_SIDE_M
    label: str = ""

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=float)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            raise ValueError(f"gate {self.index}: zero normal")
        self.normal = tuple((n / norm).tolist())

    def corners_world(self, up=(0.0, 0.0, 1.0)) -> np.ndarray:
        """Return 4x3 inner corners [TL, TR, BR, BL] when viewed along -normal."""
        n = np.asarray(self.normal, dtype=float)
        up = np.asarray(up, dtype=float)
        # right = up x n (normalized); if degenerate use fallback
        right = np.cross(up, n)
        if np.linalg.norm(right) < 1e-4:
            right = np.cross(np.array([1.0, 0.0, 0.0]), n)
        right /= np.linalg.norm(right)
        true_up = np.cross(n, right)
        true_up /= np.linalg.norm(true_up)
        c = np.asarray(self.center, dtype=float)
        h = self.side_m / 2.0
        return np.array([
            c - right * h + true_up * h,  # TL
            c + right * h + true_up * h,  # TR
            c + right * h - true_up * h,  # BR
            c - right * h - true_up * h,  # BL
        ])


@dataclass
class Track:
    name: str
    gates: list[Gate]
    side_m: float = DEFAULT_GATE_SIDE_M
    notes: str = ""

    def ordered_gates(self) -> list[Gate]:
        return sorted(self.gates, key=lambda g: g.index)

    def to_yaml(self, path: str | Path) -> None:
        data = {
            "name": self.name,
            "side_m": self.side_m,
            "notes": self.notes,
            "corner_convention": "inner corners; order TL,TR,BR,BL viewed along -normal",
            "gates": [asdict(g) for g in self.ordered_gates()],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Track":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        gates = [Gate(**g) for g in data["gates"]]
        return cls(name=data["name"], gates=gates,
                   side_m=data.get("side_m", DEFAULT_GATE_SIDE_M),
                   notes=data.get("notes", ""))


def validate_track(track: Track, min_gate_spacing_m: float = 0.8) -> list[str]:
    """Return list of consistency warnings/errors (empty = OK)."""
    issues = []
    gates = track.ordered_gates()
    if len(gates) < 1:
        issues.append("no gates defined")
    indices = [g.index for g in gates]
    if indices != list(range(len(gates))):
        issues.append(f"gate indices not sequential from 0: {indices}")

    for g in gates:
        if abs(g.side_m - track.side_m) > 1e-6:
            issues.append(f"gate {g.index}: side {g.side_m} != track {track.side_m}")
        if abs(np.linalg.norm(g.normal) - 1.0) > 1e-6:
            issues.append(f"gate {g.index}: normal not unit length")

    for a, b in zip(gates, gates[1:]):
        d = float(np.linalg.norm(np.asarray(a.center) - np.asarray(b.center)))
        if d < min_gate_spacing_m:
            issues.append(f"gates {a.index}->{b.index}: spacing {d:.2f}m < {min_gate_spacing_m}m")
    return issues


def import_mocap_survey(csv_path: str | Path, side_m: float = DEFAULT_GATE_SIDE_M,
                        name: str = "RaceGOW6 Track 1") -> Track:
    """Import gate centers/normals from a mocap survey CSV.

    Expected CSV columns: index, cx, cy, cz, nx, ny, nz (header row required).
    Normals are normalized automatically. Add ``label`` as optional column.
    """
    import csv

    gates = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"index", "cx", "cy", "cz", "nx", "ny", "nz"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must have columns {sorted(required)}")
        for row in reader:
            gates.append(Gate(
                index=int(row["index"]),
                center=(float(row["cx"]), float(row["cy"]), float(row["cz"])),
                normal=(float(row["nx"]), float(row["ny"]), float(row["nz"])),
                side_m=side_m,
                label=row.get("label", ""),
            ))
    track = Track(name=name, gates=gates, side_m=side_m,
                  notes="imported from mocap survey; verify corner convention")
    issues = validate_track(track)
    if issues:
        raise ValueError("track validation failed:\n  " + "\n  ".join(issues))
    return track
