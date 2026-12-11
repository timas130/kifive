"""World frame definition (SPEC 2.1 and 9, step 3) and re-expressing calibrations.

The hub world ``W`` is right-handed, metres, +Z up (opposite gravity), origin on the floor.

* **Board on the floor** (:func:`world_from_floor_board`): origin at the board origin (the outer
  top-left corner of the print, OpenCV's board frame origin), +Z = board normal towards the
  cameras (the printed face points up; OpenCV's board +Z points into the board, so
  ``Z_W = -Z_board``), +X along the board's +X (the ``cols`` edge), hence ``Y_W = -Y_board``:
  ``R_W_board = diag(1, -1, -1)``. An optional board thickness lifts the printed surface above
  ``z = 0`` so the origin stays on the floor itself.
* **Floor from feet** (:func:`world_from_floor_points`): a plane robustly fitted to ankle/heel
  positions recorded while walking (lower envelope: RANSAC with a penalty for points below the
  plane, since feet cannot go through the floor, then a least-squares refit on the inliers);
  rigid transform only (the scale is kept).
* **Camera 0** (:func:`world_from_camera0`): provisional Z-up frame before any floor step,
  assuming camera 0 is level (no roll/pitch) and ``height_m`` above the floor.

:func:`transform_calibration` re-expresses a :class:`Calibration` in a new world frame:
with ``x_old = R_on x_new + t_on`` (``T_old_new = inv(T_new_old)``), each camera becomes
``R' = R R_on``, ``t' = R t_on + t``.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np

from .geometry import inv_T, make_T
from .store import BoardConfig, Calibration, CameraCalib

__all__ = [
    "R_WORLD_FROM_FLOOR_BOARD",
    "world_from_floor_board",
    "world_from_camera0",
    "fit_floor_plane",
    "world_from_floor_points",
    "transform_calibration",
    "cameras_in_world",
    "up_hint_from_cameras",
    "WorldFrameError",
]

#: Board lying printed side up -> world: X_W = X_board, Y_W = -Y_board, Z_W = -Z_board (up).
R_WORLD_FROM_FLOOR_BOARD = np.diag([1.0, -1.0, -1.0])


class WorldFrameError(RuntimeError):
    """The world frame could not be determined from the given data."""


def board_point(board: BoardConfig, origin: str | Sequence[float]) -> np.ndarray:
    """Board-frame point (metres) for an origin specification: ``"board_origin"`` (outer top-left
    corner, SPEC default), ``"board_center"`` or explicit ``(x, y[, z])`` board coordinates."""
    if isinstance(origin, str):
        if origin in ("board_origin", "origin", "corner"):
            return np.zeros(3)
        if origin in ("board_center", "center", "centre"):
            return np.array([board.cols * board.square_m / 2.0, board.rows * board.square_m / 2.0, 0.0])
        raise ValueError(f"unknown board origin {origin!r}")
    o = np.zeros(3)
    v = np.asarray(origin, dtype=np.float64).reshape(-1)
    o[: min(3, v.size)] = v[:3]
    return o


def world_from_floor_board(T_ref_board: np.ndarray, board: BoardConfig | None = None,
                           origin: str | Sequence[float] = "board_origin", board_thickness_m: float = 0.0
                           ) -> np.ndarray:
    """``T_world_ref`` from the pose of a board lying on the floor (``T_ref_board``)."""
    o_b = board_point(board or BoardConfig(), origin)
    T_w_b = make_T(R_WORLD_FROM_FLOOR_BOARD, -R_WORLD_FROM_FLOOR_BOARD @ o_b + np.array([0.0, 0.0, board_thickness_m]))
    return T_w_b @ inv_T(np.asarray(T_ref_board, np.float64))


def world_from_camera0(T_cam0_ref: np.ndarray | None = None, height_m: float = 1.5) -> np.ndarray:
    """Provisional ``T_world_ref``: camera 0 level, looking along +Y_W, ``height_m`` above the origin.

    Camera axes (x right, y down, z forward) map to ``X_W = x``, ``Y_W = z``, ``Z_W = -y``.
    """
    R_w_c0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    T_w_c0 = make_T(R_w_c0, np.array([0.0, 0.0, float(height_m)]))
    T_c0_ref = np.eye(4) if T_cam0_ref is None else np.asarray(T_cam0_ref, np.float64)
    return T_w_c0 @ T_c0_ref


def cameras_in_world(T_cam_ref: Sequence[np.ndarray], T_world_ref: np.ndarray) -> list[np.ndarray]:
    """``T_cam_world = T_cam_ref * inv(T_world_ref)`` for every camera."""
    T_ref_world = inv_T(np.asarray(T_world_ref, np.float64))
    return [np.asarray(T, np.float64) @ T_ref_world for T in T_cam_ref]


def up_hint_from_cameras(cameras: Sequence[CameraCalib], points: np.ndarray | None = None) -> np.ndarray:
    """A rough "up" direction: from the floor points (or the origin) towards the mean camera centre."""
    c = np.mean([cam.center_w for cam in cameras], axis=0)
    p = np.zeros(3) if points is None or len(points) == 0 else np.nanmean(np.asarray(points, np.float64), axis=0)
    v = c - p
    n = np.linalg.norm(v)
    return np.array([0.0, 0.0, 1.0]) if n < 1e-9 else v / n


def fit_floor_plane(points: np.ndarray, up_hint: Sequence[float] = (0.0, 0.0, 1.0), inlier_m: float = 0.02,
                    max_tilt_deg: float = 45.0, iterations: int = 400, below_weight: float = 3.0,
                    seed: int = 0) -> tuple[np.ndarray, float, dict]:
    """Robust floor plane ``n . x + d = 0`` (``n`` unit, pointing along ``up_hint``) of foot points.

    RANSAC score = inliers - ``below_weight`` x points more than ``inlier_m`` below the plane,
    which selects the lower envelope (stance phases) rather than a plane through lifted feet.
    Candidate planes tilted more than ``max_tilt_deg`` from ``up_hint`` are ignored. The winner is
    refitted by SVD on its inliers (twice).
    """
    P = np.asarray(points, np.float64).reshape(-1, 3)
    P = P[np.all(np.isfinite(P), axis=1)]
    if P.shape[0] < 10:
        raise WorldFrameError(f"need at least 10 foot points, have {P.shape[0]}")
    up = np.asarray(up_hint, np.float64)
    up = up / np.linalg.norm(up)
    rng = np.random.default_rng(seed)
    cos_tilt = np.cos(np.radians(max_tilt_deg))
    best, best_score = None, -np.inf
    for _ in range(iterations):
        a, b, c = P[rng.choice(P.shape[0], 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n @ up < 0:
            n = -n
        if n @ up < cos_tilt:
            continue
        dist = (P - a) @ n
        score = np.count_nonzero(np.abs(dist) < inlier_m) - below_weight * np.count_nonzero(dist < -inlier_m)
        if score > best_score:
            best, best_score = (n, a), score
    if best is None:
        raise WorldFrameError("no plausible floor plane (points degenerate or far from horizontal)")
    n, a = best
    for _ in range(2):
        inl = np.abs((P - a) @ n) < inlier_m
        if inl.sum() < 3:
            break
        c = P[inl].mean(axis=0)
        _, _, Vt = np.linalg.svd(P[inl] - c)
        n2 = Vt[2] if Vt[2] @ up >= 0 else -Vt[2]
        n, a = n2, c
    d = -float(n @ a)
    dist = P @ n + d
    inl = np.abs(dist) < inlier_m
    info = {"n_points": int(P.shape[0]), "inliers": int(inl.sum()), "inlier_rms_m": float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else 0.0,
            "below": int(np.count_nonzero(dist < -inlier_m)), "tilt_deg": float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))}
    return n, d, info


def world_from_floor_points(points: np.ndarray, up_hint: Sequence[float] = (0.0, 0.0, 1.0), origin: str = "centroid",
                            foot_height_m: float = 0.0, **fit_kw) -> tuple[np.ndarray, dict]:
    """``T_new_old`` making the fitted floor plane ``z = 0`` (points given in the old frame).

    ``origin``: ``"centroid"`` = the inlier foot points' centroid projected onto the floor, or
    ``"keep"`` = the old origin projected onto the floor. +X is the old +X projected onto the floor
    (old +Y if that is degenerate). ``foot_height_m``: height of the fitted points above the real
    floor (e.g. ~0.03 m for heel keypoints when standing), the floor is placed that far below.
    """
    n, d, info = fit_floor_plane(points, up_hint, **fit_kw)
    P = np.asarray(points, np.float64).reshape(-1, 3)
    P = P[np.all(np.isfinite(P), axis=1)]
    dist = P @ n + d
    inl = np.abs(dist) < fit_kw.get("inlier_m", 0.02)
    if origin == "centroid":
        c = P[inl].mean(axis=0) if inl.any() else P.mean(axis=0)
    elif origin == "keep":
        c = np.zeros(3)
    else:
        raise ValueError(f"unknown origin mode {origin!r}")
    o = c - (n @ c + d) * n - float(foot_height_m) * n          # projection onto the plane, then down to the floor
    x = np.array([1.0, 0.0, 0.0]) - n[0] * n
    if np.linalg.norm(x) < 0.3:
        x = np.array([0.0, 1.0, 0.0]) - n[1] * n
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R_no = np.stack([x, y, n])                                # rows: new axes in old coordinates
    T = make_T(R_no, -R_no @ o)
    info.update({"normal_old": n.tolist(), "origin_old": o.tolist()})
    return T, info


def transform_calibration(calib: Calibration, T_new_old: np.ndarray, world: dict | None = None) -> Calibration:
    """Copy of ``calib`` re-expressed in a new world frame (``x_new = T_new_old x_old``).

    ``world`` replaces the ``world`` dict of the copy (default: unchanged)."""
    T_old_new = inv_T(np.asarray(T_new_old, np.float64))
    R_on, t_on = T_old_new[:3, :3], T_old_new[:3, 3]
    cams = []
    for cam in calib.cameras:
        c = copy.deepcopy(cam)
        c.R = cam.R @ R_on
        c.t = cam.R @ t_on + cam.t
        cams.append(c)
    return Calibration(cameras=cams, board=copy.deepcopy(calib.board),
                       world=dict(calib.world if world is None else world), created=calib.created)
