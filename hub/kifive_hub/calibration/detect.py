"""ChArUco detection with the OpenCV >= 4.10 ``CharucoDetector`` API (SPEC section 9).

``detect_board(image_gray, board)`` returns a :class:`BoardDetection` (ChArUco corner ids, image
corners in OpenCV pixel convention, matching board-frame object points in metres) or ``None``.
Works on OpenCV 4.14+ and 5.x (output shapes are normalised; the +0.5 px corner bias of 4.10-4.13
is removed if such a version is used anyway). Detector parameters are the "tuned" set from the
research notes, which detect small/tilted boards much better than the 5.x defaults.

Detectors are cached per thread (``CharucoDetector`` objects are not documented as thread-safe),
so ``detect_board`` can be called from a thread pool.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .board import make_board
from .cvcompat import charuco_bias_px, count_markers, normalize_charuco
from .store import BoardConfig

__all__ = ["BoardDetection", "BoardDetector", "BoardPose", "detect_board", "solve_board_pose", "board_object_points",
           "get_detector", "MIN_CORNERS"]

#: Fewest ChArUco corners accepted for a detection (PnP needs >= 4 non-collinear; 6 is robust).
MIN_CORNERS = 6


def _board_key(cfg: BoardConfig) -> tuple:
    return (int(cfg.cols), int(cfg.rows), float(cfg.square_m), float(cfg.marker_m), str(cfg.dictionary).upper())


def board_object_points(cfg: BoardConfig, ids: np.ndarray | None = None) -> np.ndarray:
    """Board-frame 3D positions (metres, float64) of ChArUco corners ``ids`` (all corners if ``None``).

    ChArUco id = ``row * (cols - 1) + col`` of the inner chessboard corners, row-major from the
    top-left inner corner, which sits at ``(square, square, 0)`` (identical to OpenCV's
    ``getChessboardCorners`` but in float64 instead of float32-rounded).
    """
    n = (cfg.cols - 1) * (cfg.rows - 1)
    ids = np.arange(n) if ids is None else np.asarray(ids, dtype=np.int64).reshape(-1)
    col = ids % (cfg.cols - 1)
    row = ids // (cfg.cols - 1)
    return np.stack([(col + 1) * cfg.square_m, (row + 1) * cfg.square_m, np.zeros(ids.shape[0])], axis=1).astype(np.float64)


@dataclass
class BoardDetection:
    """One detected ChArUco board view."""

    ids: np.ndarray               # (N,) int32 ChArUco corner ids
    corners: np.ndarray           # (N, 2) float64 pixels (OpenCV convention: pixel centres at integers)
    obj_points: np.ndarray        # (N, 3) float64 metres, board frame
    image_size: tuple[int, int]   # (w, h)
    n_markers: int = 0
    marker_corners: list[np.ndarray] = field(default_factory=list, repr=False)   # (4, 2) each, for overlays

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def subset(self, mask: np.ndarray) -> "BoardDetection":
        """Detection restricted to the corners where ``mask`` is true."""
        mask = np.asarray(mask, dtype=bool)
        return BoardDetection(self.ids[mask], self.corners[mask], self.obj_points[mask], self.image_size,
                              self.n_markers, self.marker_corners)

    def to_json(self) -> dict:
        return {"ids": self.ids.tolist(), "corners": self.corners.tolist(), "obj_points": self.obj_points.tolist(),
                "image_size": list(self.image_size), "n_markers": int(self.n_markers)}

    @classmethod
    def from_json(cls, d: dict) -> "BoardDetection":
        return cls(np.asarray(d["ids"], dtype=np.int32).reshape(-1), np.asarray(d["corners"], np.float64).reshape(-1, 2),
                   np.asarray(d["obj_points"], np.float64).reshape(-1, 3), tuple(d["image_size"]),
                   int(d.get("n_markers", 0)))


def _tuned_parameters() -> tuple[Any, Any, Any]:
    """Detector parameters measured in the research notes to detect small / tilted / blurry boards."""
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    cp.minMarkers = 2
    dp = cv2.aruco.DetectorParameters()
    dp.adaptiveThreshWinSizeMin = 3
    dp.adaptiveThreshWinSizeMax = 53
    dp.adaptiveThreshWinSizeStep = 4
    dp.perspectiveRemovePixelPerCell = 8
    dp.perspectiveRemoveIgnoredMarginPerCell = 0.2
    rp = cv2.aruco.RefineParameters()
    return cp, dp, rp


class BoardDetector:
    """ChArUco detector for one :class:`BoardConfig` (thread-safe: one OpenCV detector per thread)."""

    def __init__(self, cfg: BoardConfig, min_corners: int = MIN_CORNERS):
        self.cfg = BoardConfig.from_json(cfg.to_json())
        self.min_corners = int(min_corners)
        self.board = make_board(self.cfg)
        self._bias = charuco_bias_px()
        self._local = threading.local()

    def _detector(self) -> Any:
        det = getattr(self._local, "det", None)
        if det is None:
            cp, dp, rp = _tuned_parameters()
            det = cv2.aruco.CharucoDetector(make_board(self.cfg), cp, dp, rp)
            self._local.det = det
        return det

    def detect(self, image: np.ndarray) -> BoardDetection | None:
        """Detect the board in a grayscale (or BGR) ``uint8`` image; ``None`` if unusable.

        A detection is rejected when it has fewer than ``min_corners`` corners or the corners are
        collinear (``checkCharucoCornersCollinear``), since neither works for PnP or calibration.
        """
        if image is None or image.size == 0:
            return None
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        h, w = gray.shape[:2]
        cc, ci, mc, mi = self._detector().detectBoard(gray)
        corners, ids = normalize_charuco(cc, ci)
        if ids.shape[0] < self.min_corners:
            return None
        # Unique ids only (defensive: duplicates would break PnP / BA bookkeeping).
        ids, first = np.unique(ids, return_index=True)
        corners = corners[first]
        if self._bias:
            corners = corners - self._bias
        if bool(self.board.checkCharucoCornersCollinear(ids.reshape(-1, 1).astype(np.int32))):
            return None
        markers = [np.asarray(m, dtype=np.float64).reshape(4, 2) - self._bias for m in (mc or ())]
        return BoardDetection(ids=ids.astype(np.int32), corners=corners, obj_points=board_object_points(self.cfg, ids),
                              image_size=(int(w), int(h)), n_markers=count_markers(mi), marker_corners=markers)


_DETECTORS: dict[tuple, BoardDetector] = {}
_DETECTORS_LOCK = threading.Lock()


def get_detector(cfg: BoardConfig) -> BoardDetector:
    """Shared :class:`BoardDetector` for a board configuration."""
    key = _board_key(cfg)
    with _DETECTORS_LOCK:
        det = _DETECTORS.get(key)
        if det is None:
            det = _DETECTORS[key] = BoardDetector(cfg)
        return det


def _config_from_cv_board(board: Any) -> BoardConfig:
    cols, rows = board.getChessboardSize()
    d = board.getDictionary()
    # Identify the predefined dictionary by comparing the marker bit tables.
    name = "DICT_4X4_50"
    target = np.asarray(d.bytesList)
    for cand in [n for n in dir(cv2.aruco) if n.startswith("DICT_") and isinstance(getattr(cv2.aruco, n), int)]:
        try:
            ref = np.asarray(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cand)).bytesList)
        except cv2.error:
            continue
        if ref.shape == target.shape and np.array_equal(ref, target):
            name = cand
            break
    return BoardConfig(cols=int(cols), rows=int(rows), square_m=float(board.getSquareLength()),
                       marker_m=float(board.getMarkerLength()), dictionary=name)


def detect_board(image_gray: np.ndarray, board: BoardConfig | Any) -> BoardDetection | None:
    """Detect a ChArUco board. ``board`` is a :class:`BoardConfig` or a ``cv2.aruco.CharucoBoard``."""
    cfg = board if isinstance(board, BoardConfig) else _config_from_cv_board(board)
    return get_detector(cfg).detect(image_gray)


@dataclass
class BoardPose:
    """Pose of a detected board in one camera (``X_cam = R X_board + t``)."""

    T: np.ndarray                   # 4x4 T_cam_board
    rms_px: float                   # reprojection RMS of the chosen solution (inlier corners)
    ambiguous: bool = False         # the planar (IPPE) mirror solution fits almost as well
    alt_T: np.ndarray | None = None
    alt_rms_px: float = float("inf")
    inliers: np.ndarray | None = None   # (N,) bool corner mask; None = all corners


def _pnp_solutions(obj: np.ndarray, img: np.ndarray, K: np.ndarray, D: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Both IPPE solutions refined with LM: ``[(rms, T, per-corner errors), ...]`` sorted by RMS."""
    o = np.ascontiguousarray(obj, dtype=np.float64).reshape(-1, 1, 3)
    u = np.ascontiguousarray(img, dtype=np.float64).reshape(-1, 1, 2)
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(o, u, K, D, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    sols = []
    for k in range(int(n)):
        rv = np.asarray(rvecs[k], np.float64).reshape(3, 1)
        tv = np.asarray(tvecs[k], np.float64).reshape(3, 1)
        try:
            rv, tv = cv2.solvePnPRefineLM(o, u, K, D, rv, tv)
        except cv2.error:
            pass
        proj, _ = cv2.projectPoints(o, rv, tv, K, D)
        err = np.linalg.norm(proj.reshape(-1, 2) - u.reshape(-1, 2), axis=1)
        rms = float(np.sqrt(np.mean(err ** 2)))
        if np.isfinite(rms) and float(np.ravel(tv)[2]) > 0:
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(rv)[0]
            T[:3, 3] = np.ravel(tv)
            sols.append((rms, T, err))
    sols.sort(key=lambda s: s[0])
    return sols


def solve_board_pose(det: BoardDetection, K: np.ndarray, dist: np.ndarray | None,
                     ambiguity_ratio: float = 1.5, ambiguity_px: float = 0.1,
                     outlier_px: float = 2.0, min_corners: int = 6) -> BoardPose | None:
    """Board pose from one detection: ``solvePnPGeneric(IPPE)`` (both planar solutions), each refined
    with ``solvePnPRefineLM``; the better one is returned.

    Corners with an error above ``max(outlier_px, 4 * median)`` are dropped once and the pose is
    re-solved (``inliers`` marks the kept corners). ``ambiguous`` is set when the other solution's
    RMS is below ``ambiguity_ratio * rms + ambiguity_px`` (typical for small, distant, nearly
    fronto-parallel boards), so callers can prefer unambiguous views for initialisation."""
    if det is None or len(det) < 4:
        return None
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    D = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    sols = _pnp_solutions(det.obj_points, det.corners, K, D)
    if not sols:
        return None
    inliers = None
    err = sols[0][2]
    thr = max(outlier_px, 4.0 * float(np.median(err)))
    bad = err > thr
    if bad.any() and int((~bad).sum()) >= max(4, min_corners):
        inliers = ~bad
        sols2 = _pnp_solutions(det.obj_points[inliers], det.corners[inliers], K, D)
        if sols2:
            sols = sols2
        else:
            inliers = None
    rms, T, _ = sols[0]
    if len(sols) > 1:
        alt_rms, alt_T, _ = sols[1]
        return BoardPose(T, rms, alt_rms < ambiguity_ratio * rms + ambiguity_px, alt_T, alt_rms, inliers)
    return BoardPose(T, rms, inliers=inliers)
