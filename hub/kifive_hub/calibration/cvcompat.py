"""OpenCV version differences that matter for calibration (4.14+ and 5.x).

Verified differences (docs/research/calib-camera2.md, section A1, and re-checked here on
opencv-python-headless 4.14.0 and 5.1.0):

* ``CharucoDetector.detectBoard`` returns ``(N, 1, 2)`` / ``(N, 1)`` arrays on 4.x and ``(N, 2)`` /
  ``(N,)`` on 5.x; with no markers 5.x returns ``[]`` instead of ``None`` for ``markerIds``.
  :func:`normalize_charuco` flattens all of them.
* 4.10-4.13 place ChArUco corners +0.5 px off in x and y (fixed in 4.14 by opencv PR #28380).
  :func:`charuco_bias_px` returns the offset to subtract (0 on supported versions).
* ``cv2.undistortPoints(..., criteria=...)`` exists only on 5.x; 4.x exports the same overload
  as ``cv2.undistortPointsIter``. :func:`undistort_points` picks whichever exists.
* The integer values of ``SOLVEPNP_*`` differ between 4.x and 5.x, so code must always use the
  names (never literals).
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

__all__ = [
    "CV_VERSION",
    "cv_version",
    "charuco_bias_px",
    "undistort_points",
    "normalize_charuco",
    "count_markers",
    "get_dictionary",
    "UNDISTORT_CRITERIA",
]

#: Tight criteria for iterative undistortion (the default 5 iterations are not enough for phone
#: lenses near the image corners).
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-12)


def cv_version(text: str | None = None) -> tuple[int, int, int]:
    """Parse an OpenCV version string (``"4.14.0"``, ``"5.1.0-dev"``) into ``(major, minor, patch)``."""
    text = cv2.__version__ if text is None else text
    nums = [int(n) for n in re.findall(r"\d+", text)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return nums[0], nums[1], nums[2]


CV_VERSION = cv_version()


def charuco_bias_px(version: tuple[int, int, int] = CV_VERSION) -> float:
    """Systematic ChArUco corner offset (px, same in x and y) of this OpenCV build.

    OpenCV 4.10-4.13 return corners shifted by +0.5 px (measured +0.5004 px on a flat
    generated board); 4.14 and 5.x are correct. Older versions are unsupported by the
    ``CharucoDetector`` API anyway.
    """
    if (4, 10, 0) <= version < (4, 14, 0):
        return 0.5
    return 0.0


_HAS_UNDISTORT_ITER = hasattr(cv2, "undistortPointsIter")


def undistort_points(uv: np.ndarray, K: np.ndarray, dist: np.ndarray,
                     criteria: tuple = UNDISTORT_CRITERIA) -> np.ndarray:
    """Distorted pixels ``(N, 2)`` -> normalised undistorted coordinates ``(N, 2)`` (float64).

    Uses the iterative solver with explicit termination criteria on every OpenCV version
    (``undistortPointsIter`` on 4.x, ``undistortPoints(criteria=...)`` on 5.x).
    """
    pts = np.ascontiguousarray(np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2))
    if pts.shape[0] == 0:
        return np.zeros((0, 2))
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    if _HAS_UNDISTORT_ITER:
        out = cv2.undistortPointsIter(pts, K, dist, None, None, criteria)
    else:
        out = cv2.undistortPoints(pts, K, dist, criteria=criteria)
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def normalize_charuco(corners: Any, ids: Any) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ``detectBoard`` corner/id outputs of any version to ``(N, 2) float64`` / ``(N,) int32``.

    ``None`` or empty inputs give empty arrays.
    """
    if corners is None or ids is None:
        return np.zeros((0, 2)), np.zeros((0,), dtype=np.int32)
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    i = np.asarray(ids, dtype=np.int32).reshape(-1)
    if c.shape[0] != i.shape[0]:
        n = min(c.shape[0], i.shape[0])
        c, i = c[:n], i[:n]
    return c, i


def count_markers(marker_ids: Any) -> int:
    """Number of detected ArUco markers from ``detectBoard``'s ``markerIds`` (``None``/``[]``/array)."""
    if marker_ids is None:
        return 0
    return int(np.asarray(marker_ids).size)


def get_dictionary(name: str) -> "cv2.aruco.Dictionary":
    """Predefined ArUco dictionary by name (``"DICT_4X4_50"``; the ``DICT_`` prefix is optional)."""
    key = str(name).strip().upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    dict_id = getattr(cv2.aruco, key, None)
    if not isinstance(dict_id, int):
        raise ValueError(f"unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(dict_id)
