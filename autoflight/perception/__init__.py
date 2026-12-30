"""Perception: gate corner detection, synthetic domain adaptation & PnP pose."""

from .gate_pnp import GatePose, solve_gate_pose, gate_pose_from_world_center
from .synthetic_gate import (CameraModel, RandomizeConfig, SyntheticSample,
                             generate_sample, sample_to_record, generate_dataset)
from .gate_detector import GateCornerNet, GateCornerDetector, Detection, decode_output, detector_loss
from .detector_data import GateCornerDataset, load_records, encode_target

__all__ = [
    "GatePose", "solve_gate_pose", "gate_pose_from_world_center",
    "CameraModel", "RandomizeConfig", "SyntheticSample", "generate_sample",
    "sample_to_record", "generate_dataset",
    "GateCornerNet", "GateCornerDetector", "Detection", "decode_output", "detector_loss",
    "GateCornerDataset", "load_records", "encode_target",
]
