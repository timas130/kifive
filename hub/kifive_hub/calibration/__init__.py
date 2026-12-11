"""Calibration: data types and file format (``store``); the wizard and solvers live in the
sibling modules ``board``, ``detect``, ``intrinsics``, ``extrinsics``, ``world``, ``refine`` and
``session`` (SPEC section 9), plus ``synth`` (synthetic board views), ``offline`` (calibration
from saved JPEG folders), ``geometry`` and ``cvcompat`` (OpenCV 4.x/5.x differences).

Only ``store`` is imported eagerly (the fusion engine needs it and nothing else); the other
public names are resolved lazily on first access, e.g. ``kifive_hub.calibration.CalibrationSession``.
"""

from __future__ import annotations

import importlib
from typing import Any

from .store import BoardConfig, Calibration, CameraCalib

_LAZY = {
    "CalibrationSession": "session",
    "make_board": "board",
    "write_png": "board",
    "write_pdf": "board",
    "board_preset": "board",
    "BoardDetection": "detect",
    "BoardDetector": "detect",
    "detect_board": "detect",
    "solve_board_pose": "detect",
    "ViewSelector": "intrinsics",
    "calibrate_intrinsics": "intrinsics",
    "calibrate_extrinsics": "extrinsics",
    "group_synchronised": "extrinsics",
    "world_from_floor_board": "world",
    "world_from_floor_points": "world",
    "transform_calibration": "world",
    "refine_with_keypoints": "refine",
    "render_board_view": "synth",
    "calibrate_frames_dir": "offline",
}

__all__ = ["BoardConfig", "Calibration", "CameraCalib", *_LAZY]


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value
