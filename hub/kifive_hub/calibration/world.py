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
  rigid transform only (the scale is kept). The "up" hint comes from the current floor world, or
  from the phones' upright rotations (:func:`up_hint_from_upright`); the camera centroid
  (:func:`up_hint_from_cameras`) is only a last resort, because it is far from vertical when all
  phones stand on one side of the actor. A fit that explains too few points fails.
* **Camera 0** (:func:`world_from_camera0`): provisional Z-up frame before any floor step,
  assuming camera 0 is level (no pitch; its roll is given by the phone's upright rotation) and
  ``height_m`` above the floor.
* **Existing world** (:func:`align_with_calibration`): places a new extrinsics solve in the world of
  an existing calibration through the cameras that did not move.

:func:`transform_calibration` re-expresses a :class:`Calibration` in a new world frame:
with ``x_old = R_on x_new + t_on`` (``T_old_new = inv(T_new_old)``), each camera becomes
``R' = R R_on``, ``t' = R t_on + t``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence

import numpy as np

from .geometry import inv_T, make_T, robust_mean_T, rot_angle_deg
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
    "up_hint_from_upright",
    "upright_axes",
    "align_with_calibration",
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


def upright_axes(upright_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """``(right, up)`` of the upright image in raw camera coordinates (x right, y down, z forward).

    ``upright_deg`` is the phone's upright rotation (SPEC 4.7: the clockwise rotation that makes
    the raw image upright; a back camera with ``SENSOR_ORIENTATION`` 90 held in portrait: 90).
    """
    a = math.radians(float(upright_deg))
    s, c = math.sin(a), math.cos(a)
    return np.array([c, -s, 0.0]), np.array([-s, -c, 0.0])


def world_from_camera0(T_cam0_ref: np.ndarray | None = None, height_m: float = 1.5,
                       upright_deg: float = 0.0) -> np.ndarray:
    """Provisional ``T_world_ref``: camera 0 level, looking along +Y_W, ``height_m`` above the origin.

    ``upright_deg``: camera 0's upright rotation (see :func:`upright_axes`). The upright image's
    right, the optical axis and the upright image's up map to ``X_W``, ``Y_W`` and ``Z_W``; for
    ``upright_deg = 0`` (landscape) that is ``X_W = x``, ``Y_W = z``, ``Z_W = -y``.
    """
    right, up = upright_axes(upright_deg)
    R_w_c0 = np.stack([right, [0.0, 0.0, 1.0], up])                  # rows: world axes in camera coordinates
    T_w_c0 = make_T(R_w_c0, np.array([0.0, 0.0, float(height_m)]))
    T_c0_ref = np.eye(4) if T_cam0_ref is None else np.asarray(T_cam0_ref, np.float64)
    return T_w_c0 @ T_c0_ref


def cameras_in_world(T_cam_ref: Sequence[np.ndarray], T_world_ref: np.ndarray) -> list[np.ndarray]:
    """``T_cam_world = T_cam_ref * inv(T_world_ref)`` for every camera."""
    T_ref_world = inv_T(np.asarray(T_world_ref, np.float64))
    return [np.asarray(T, np.float64) @ T_ref_world for T in T_cam_ref]


def up_hint_from_cameras(cameras: Sequence[CameraCalib], points: np.ndarray | None = None) -> np.ndarray:
    """A rough "up" direction: from the floor points (or the origin) towards the mean camera centre.

    Only usable when the cameras surround the volume: for phones on one side of the actor it is
    60 deg or more from vertical. Prefer :func:`up_hint_from_upright`.
    """
    c = np.mean([cam.center_w for cam in cameras], axis=0)
    p = np.zeros(3) if points is None or len(points) == 0 else np.nanmean(np.asarray(points, np.float64), axis=0)
    v = c - p
    n = np.linalg.norm(v)
    return np.array([0.0, 0.0, 1.0]) if n < 1e-9 else v / n


def up_hint_from_upright(cameras: Sequence[CameraCalib], upright_deg: Mapping[str, float],
                         min_spread: float = 0.1) -> np.ndarray | None:
    """World "up" from the phones' upright rotations (``{device_id: degrees}``, see :func:`upright_axes`).

    Phones stand roughly level (no roll), so each upright image's right axis is horizontal and
    "up" is the direction perpendicular to all of them (smallest eigenvector of their scatter),
    whatever the cameras' pitch. When the right axes are nearly parallel (middle eigenvalue below
    ``min_spread`` per camera) the mean upright image "up" is used instead (off by the cameras'
    pitch). ``None`` when no camera has an upright rotation (or they contradict each other).
    """
    rights, ups = [], []
    for cam in cameras:
        th = upright_deg.get(cam.device_id)
        if th is None or not math.isfinite(float(th)):
            continue
        r, u = upright_axes(float(th))
        rights.append(cam.R.T @ r)
        ups.append(cam.R.T @ u)
    up = np.mean(ups, axis=0) if ups else np.zeros(3)
    if np.linalg.norm(up) < 1e-6:
        return None
    up /= np.linalg.norm(up)
    if len(rights) >= 2:
        R = np.asarray(rights)
        w, V = np.linalg.eigh(R.T @ R)
        if w[1] >= min_spread * len(rights):
            n = V[:, 0]
            return n if n @ up >= 0 else -n
    return up


def fit_floor_plane(points: np.ndarray, up_hint: Sequence[float] = (0.0, 0.0, 1.0), inlier_m: float = 0.02,
                    max_tilt_deg: float = 45.0, iterations: int = 400, below_weight: float = 3.0,
                    seed: int = 0, min_inlier_frac: float = 0.25) -> tuple[np.ndarray, float, dict]:
    """Robust floor plane ``n . x + d = 0`` (``n`` unit, pointing along ``up_hint``) of foot points.

    RANSAC score = inliers - ``below_weight`` x points more than ``inlier_m`` below the plane,
    which selects the lower envelope (stance phases) rather than a plane through lifted feet.
    Candidate planes tilted more than ``max_tilt_deg`` from ``up_hint`` are ignored. The winner is
    refitted by SVD on its inliers (twice). Raises :class:`WorldFrameError` when the final plane
    holds fewer than ``min_inlier_frac`` of the points (walking feet are on the floor for about
    half of the samples) or is tilted more than ``max_tilt_deg`` from the hint.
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
    if info["inliers"] < min_inlier_frac * info["n_points"]:
        raise WorldFrameError(f"the best floor plane holds only {info['inliers']} of {info['n_points']} foot points: "
                              "walk around the whole volume in Track mode and try again")
    if info["tilt_deg"] > max_tilt_deg:
        raise WorldFrameError(f"the fitted floor is tilted {info['tilt_deg']:.0f} deg from the expected vertical")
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


def align_with_calibration(T_cam_ref: Mapping[str, np.ndarray], old: Calibration, max_move_m: float = 0.03,
                           max_turn_deg: float = 1.0) -> tuple[np.ndarray | None, dict]:
    """``T_world_ref`` placing a new extrinsics solve (``{device_id: T_cam_ref}``) in the world of an
    existing calibration, through the cameras common to both that did not move.

    Each common camera ``c`` implies ``T_world_ref = inv(T_cam_world_old(c)) T_cam_ref(c)``. Two
    cameras agree when one's transform puts the other within ``max_move_m`` / ``max_turn_deg`` of
    its old pose; the largest agreeing set is averaged. Returns ``(None, info)`` when no camera is
    shared, or when several are but no two of them agree (then it is unknown which ones moved).
    ``info``: ``common``, ``aligned_on`` and ``moved`` (device ids), ``single`` (aligned on one
    camera with nothing to check it against) and ``ambiguous`` (the shared cameras disagree).
    """
    old_T = {c.device_id: make_T(c.R, c.t) for c in old.cameras}
    common = [d for d in old_T if d in T_cam_ref]
    info: dict = {"common": common, "aligned_on": [], "moved": [], "single": False, "ambiguous": False}
    if not common:
        return None, info
    implied = {d: inv_T(old_T[d]) @ np.asarray(T_cam_ref[d], np.float64) for d in common}

    def agrees(T_w_ref: np.ndarray, d: str) -> bool:
        T_cw = np.asarray(T_cam_ref[d], np.float64) @ inv_T(T_w_ref)
        shift = np.linalg.norm(T_cw[:3, :3].T @ T_cw[:3, 3] - old_T[d][:3, :3].T @ old_T[d][:3, 3])    # centres
        return shift <= max_move_m and rot_angle_deg(T_cw[:3, :3], old_T[d][:3, :3]) <= max_turn_deg

    support = {d: [e for e in common if agrees(implied[d], e)] for d in common}
    best = max(common, key=lambda d: len(support[d]))                  # first camera on ties
    keep = support[best]
    if len(keep) < 2 and len(common) >= 2:
        info["ambiguous"] = True
        return None, info
    T_w_ref = robust_mean_T([implied[d] for d in keep])[0] if len(keep) > 1 else implied[keep[0]]
    keep = [d for d in common if agrees(T_w_ref, d)] or keep
    info.update(aligned_on=keep, moved=[d for d in common if d not in keep], single=len(keep) == 1)
    return T_w_ref, info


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
