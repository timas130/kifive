"""Per-camera intrinsic calibration from ChArUco views (SPEC section 9, step 1).

* :class:`ViewSelector` decides online which detections to keep: at least ``min_corners`` (12)
  corners, and not a near-duplicate of a kept view. Two views are near-duplicates when they share
  most corner ids, the shared corners moved less than ``dup_px`` (default 2 % of the image
  diagonal) and the board normal turned less than ``dup_angle_deg`` (pose diversity: the same
  image position at a different tilt is kept, because tilt is what makes the focal length
  observable). It tracks the 8 x 6 image coverage grid shown by the dashboard. When ``max_views``
  is reached a new view is only accepted if it covers new grid cells, replacing the most
  redundant kept view.
* :func:`calibrate_intrinsics` runs ``cv2.calibrateCameraExtended`` with the 5-parameter
  ``(k1, k2, p1, p2, k3)`` model (initial guess from the phone's ``intrinsics_hint`` when given),
  computes per-view RMS errors, rejects outlier views (RMS above
  ``max(reject_floor_px, reject_factor * median)``, worst first, at most 20 % per round) and
  recalibrates. ``k3`` is fixed automatically when the outer grid cells are poorly covered (the
  research notes: the full model is best when the views reach the image corners, otherwise
  ``CALIB_FIX_K3`` avoids a meaningless k3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import BoardDetection, solve_board_pose

__all__ = [
    "ViewSelector",
    "IntrinsicsResult",
    "IntrinsicsError",
    "calibrate_intrinsics",
    "coverage_grid",
    "default_camera_matrix",
    "camera_matrix_from_hint",
    "GRID",
]

#: Coverage grid (columns, rows) over the image (SPEC 9).
GRID = (8, 6)


class IntrinsicsError(RuntimeError):
    """Intrinsic calibration could not be computed (too few / degenerate views)."""


def default_camera_matrix(image_size: tuple[int, int]) -> np.ndarray:
    """Rough phone-camera guess (horizontal FOV ~ 66 deg, centred principal point)."""
    w, h = image_size
    f = 0.78 * max(w, h)
    return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def camera_matrix_from_hint(hint, image_size: tuple[int, int] | None = None) -> np.ndarray | None:
    """``K`` from a HELLO ``intrinsics_hint`` (``[fx, fy, cx, cy, s]`` or ``[fx, fy, cx, cy]``), a 3x3
    matrix, or ``None``. Implausible hints (non-finite, f <= 0, principal point far outside the
    image) return ``None``."""
    if hint is None:
        return None
    a = np.asarray(hint, dtype=np.float64)
    if a.shape == (3, 3):
        K = a.copy()
    else:
        a = a.reshape(-1)
        if a.size < 4:
            return None
        s = float(a[4]) if a.size >= 5 else 0.0
        K = np.array([[a[0], s, a[2]], [0.0, a[1], a[3]], [0.0, 0.0, 1.0]])
    if not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
        return None
    if image_size is not None:
        w, h = image_size
        if not (-0.25 * w < K[0, 2] < 1.25 * w and -0.25 * h < K[1, 2] < 1.25 * h):
            return None
    K[0, 1] = 0.0          # OpenCV's model has no skew; phones report s = 0 in practice
    return K


def coverage_grid(views: Sequence[BoardDetection], image_size: tuple[int, int], grid: tuple[int, int] = GRID) -> np.ndarray:
    """Corner counts per grid cell, ``int (rows, cols)``."""
    gw, gh = grid
    w, h = image_size
    counts = np.zeros((gh, gw), dtype=np.int64)
    for v in views:
        if len(v) == 0:
            continue
        cx = np.clip((v.corners[:, 0] / w * gw).astype(int), 0, gw - 1)
        cy = np.clip((v.corners[:, 1] / h * gh).astype(int), 0, gh - 1)
        np.add.at(counts, (cy, cx), 1)
    return counts


def _cells(det: BoardDetection, image_size: tuple[int, int], grid: tuple[int, int]) -> set[tuple[int, int]]:
    gw, gh = grid
    w, h = image_size
    cx = np.clip((det.corners[:, 0] / w * gw).astype(int), 0, gw - 1)
    cy = np.clip((det.corners[:, 1] / h * gh).astype(int), 0, gh - 1)
    return set(zip(cy.tolist(), cx.tolist()))


def _border_coverage(counts: np.ndarray) -> float:
    """Fraction of the outer ring of grid cells that contain at least one corner."""
    mask = np.zeros_like(counts, dtype=bool)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
    return float(np.count_nonzero(counts[mask] > 0)) / float(mask.sum())


@dataclass
class _Kept:
    det: BoardDetection
    normal: np.ndarray | None          # board normal in the camera frame (approximate pose)
    cells: set


class ViewSelector:
    """Online selection of informative intrinsics views for one camera."""

    def __init__(self, image_size: tuple[int, int], grid: tuple[int, int] = GRID, min_corners: int = 12,
                 max_views: int = 80, dup_px: float | None = None, dup_angle_deg: float = 8.0,
                 dup_shared_frac: float = 0.6, K_guess: np.ndarray | None = None):
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.grid = grid
        self.min_corners = int(min_corners)
        self.max_views = int(max_views)
        self.dup_px = float(dup_px) if dup_px is not None else 0.02 * float(np.hypot(*self.image_size))
        self.dup_angle_deg = float(dup_angle_deg)
        self.dup_shared_frac = float(dup_shared_frac)
        self.K_guess = default_camera_matrix(self.image_size) if K_guess is None else np.asarray(K_guess, np.float64)
        self._kept: list[_Kept] = []
        self.considered = 0
        self.rejected: dict[str, int] = {"few_corners": 0, "duplicate": 0, "size": 0, "full": 0}

    # ------------------------------------------------------------------ state
    @property
    def views(self) -> list[BoardDetection]:
        return [k.det for k in self._kept]

    def __len__(self) -> int:
        return len(self._kept)

    def coverage_counts(self) -> np.ndarray:
        return coverage_grid(self.views, self.image_size, self.grid)

    def coverage(self) -> float:
        """Fraction of grid cells with at least one kept corner."""
        c = self.coverage_counts()
        return float(np.count_nonzero(c)) / float(c.size)

    def clear(self) -> None:
        self._kept.clear()
        self.considered = 0
        for k in self.rejected:
            self.rejected[k] = 0

    # ------------------------------------------------------------------ selection
    def _normal(self, det: BoardDetection) -> np.ndarray | None:
        pose = solve_board_pose(det, self.K_guess, None)
        return None if pose is None else pose.T[:3, 2].copy()

    def _similarity(self, a: _Kept, b: _Kept) -> float | None:
        """Median displacement (px) of shared corners if the two views are near-duplicates, else None."""
        shared, ia, ib = np.intersect1d(a.det.ids, b.det.ids, return_indices=True)
        if shared.size < self.dup_shared_frac * min(len(a.det), len(b.det)):
            return None
        disp = float(np.median(np.linalg.norm(a.det.corners[ia] - b.det.corners[ib], axis=1)))
        if disp >= self.dup_px:
            return None
        if a.normal is not None and b.normal is not None:
            ang = float(np.degrees(np.arccos(np.clip(a.normal @ b.normal, -1.0, 1.0))))
            if ang >= self.dup_angle_deg:
                return None
        return disp

    def consider(self, det: BoardDetection) -> tuple[bool, str]:
        """Offer a detection; returns ``(kept, reason)``."""
        self.considered += 1
        if tuple(det.image_size) != self.image_size:
            self.rejected["size"] += 1
            return False, "image size differs"
        if len(det) < self.min_corners:
            self.rejected["few_corners"] += 1
            return False, f"only {len(det)} corners (< {self.min_corners})"
        cand = _Kept(det, self._normal(det), _cells(det, self.image_size, self.grid))
        for k in self._kept:
            if self._similarity(cand, k) is not None:
                self.rejected["duplicate"] += 1
                return False, "near-duplicate of a kept view"
        if len(self._kept) >= self.max_views:
            covered = set().union(*(k.cells for k in self._kept))
            if not (cand.cells - covered):
                self.rejected["full"] += 1
                return False, "enough views and no new coverage"
            self._drop_most_redundant()
        self._kept.append(cand)
        return True, "kept"

    def _drop_most_redundant(self) -> None:
        """Remove the kept view that is closest to another kept view and whose cells stay covered."""
        counts = {}
        for k in self._kept:
            for c in k.cells:
                counts[c] = counts.get(c, 0) + 1
        best, best_score = None, np.inf
        for i, a in enumerate(self._kept):
            if any(counts[c] <= 1 for c in a.cells):
                continue
            score = np.inf
            for j, b in enumerate(self._kept):
                if i == j:
                    continue
                shared, ia, ib = np.intersect1d(a.det.ids, b.det.ids, return_indices=True)
                if shared.size:
                    score = min(score, float(np.median(np.linalg.norm(a.det.corners[ia] - b.det.corners[ib], axis=1))))
            if score < best_score:
                best, best_score = i, score
        self._kept.pop(0 if best is None else best)


@dataclass
class IntrinsicsResult:
    """Result of :func:`calibrate_intrinsics`."""

    image_size: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray
    rms_px: float
    used: list[int]                      # indices of the input views used in the final solve
    rejected: list[int]                  # indices rejected as outliers
    per_view_rms: list[float]            # RMS of each used view (same order as ``used``)
    std: dict[str, float]                # standard deviations of fx, fy, cx, cy, k1, k2, p1, p2, k3
    fix_k3: bool
    coverage: float                      # fraction of the 8x6 grid covered by the used views
    border_coverage: float
    rvecs: list[np.ndarray] = field(default_factory=list, repr=False)
    tvecs: list[np.ndarray] = field(default_factory=list, repr=False)

    @property
    def n_views(self) -> int:
        return len(self.used)

    def to_json(self) -> dict:
        return {
            "image_size": list(self.image_size), "K": self.K.tolist(), "dist": self.dist.tolist(),
            "rms_px": float(self.rms_px), "views_used": len(self.used), "views_rejected": len(self.rejected),
            "fx": float(self.K[0, 0]), "fy": float(self.K[1, 1]), "cx": float(self.K[0, 2]), "cy": float(self.K[1, 2]),
            "std": {k: float(v) for k, v in self.std.items()}, "fix_k3": bool(self.fix_k3),
            "coverage": float(self.coverage), "border_coverage": float(self.border_coverage),
            "per_view_rms_max": float(max(self.per_view_rms)) if self.per_view_rms else 0.0,
        }


_STD_NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3")


def _calibrate(views: Sequence[BoardDetection], image_size: tuple[int, int], K0: np.ndarray | None,
               D0: np.ndarray | None, flags: int):
    obj = [np.ascontiguousarray(v.obj_points, dtype=np.float32).reshape(-1, 1, 3) for v in views]
    img = [np.ascontiguousarray(v.corners, dtype=np.float32).reshape(-1, 1, 2) for v in views]
    K_in = None if K0 is None else np.asarray(K0, np.float64).copy()
    D_in = None if D0 is None else np.asarray(D0, np.float64).reshape(-1)[:5].copy()
    if K_in is not None and D_in is None:
        D_in = np.zeros(5)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
    out = cv2.calibrateCameraExtended(obj, img, (int(image_size[0]), int(image_size[1])), K_in, D_in,
                                      flags=flags, criteria=criteria)
    rms, K, D, rvecs, tvecs, std_int, _std_ext, per_view = out
    D = np.asarray(D, np.float64).reshape(-1)[:5]
    if D.size < 5:
        D = np.pad(D, (0, 5 - D.size))
    return (float(rms), np.asarray(K, np.float64), D, [np.asarray(r).reshape(3) for r in rvecs],
            [np.asarray(t).reshape(3) for t in tvecs], np.asarray(std_int, np.float64).reshape(-1),
            np.asarray(per_view, np.float64).reshape(-1))


def calibrate_intrinsics(views: Sequence[BoardDetection], image_size: tuple[int, int] | None = None,
                         K_guess: np.ndarray | None = None, dist_guess: np.ndarray | None = None,
                         fix_k3: bool | None = None, min_views: int = 6, reject: bool = True,
                         reject_factor: float = 3.0, reject_floor_px: float = 0.75, max_reject_rounds: int = 3,
                         max_reject_frac: float = 0.2) -> IntrinsicsResult:
    """Calibrate one camera from board detections (see module docstring).

    ``K_guess`` (e.g. from :func:`camera_matrix_from_hint`) enables ``CALIB_USE_INTRINSIC_GUESS``.
    ``fix_k3``: ``None`` = automatic (fixed when less than half of the outer grid cells are covered).
    Raises :class:`IntrinsicsError` with fewer than ``min_views`` usable views or an implausible result.
    """
    views = list(views)
    if image_size is None:
        first = next((v for v in views if v is not None), None)
        if first is None:
            raise IntrinsicsError("no views")
        image_size = tuple(first.image_size)
    image_size = (int(image_size[0]), int(image_size[1]))
    # Indices refer to the caller's list (None entries and other image sizes are skipped).
    idx = [i for i, v in enumerate(views) if v is not None and len(v) >= 6 and tuple(v.image_size) == image_size]
    if len(idx) < min_views:
        raise IntrinsicsError(f"need at least {min_views} board views, have {len(idx)}")
    counts = coverage_grid([views[i] for i in idx], image_size)
    border = _border_coverage(counts)
    if fix_k3 is None:
        fix_k3 = border < 0.5
    flags = 0
    K0 = None if K_guess is None else np.asarray(K_guess, np.float64).reshape(3, 3).copy()
    D0 = None if dist_guess is None else np.asarray(dist_guess, np.float64).reshape(-1)[:5].copy()
    if K0 is not None:
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
        if D0 is not None:
            D0[4] = 0.0

    used = list(idx)
    rejected: list[int] = []
    try:
        rms, K, D, rvecs, tvecs, std, per_view = _calibrate([views[i] for i in used], image_size, K0, D0, flags)
        for _ in range(max_reject_rounds if reject else 0):
            med = float(np.median(per_view))
            thr = max(reject_floor_px, reject_factor * med)
            bad = np.nonzero(per_view > thr)[0]
            if bad.size == 0:
                break
            max_drop = max(1, int(max_reject_frac * len(used)))
            if len(used) - min(bad.size, max_drop) < min_views:
                break
            worst = bad[np.argsort(per_view[bad])[::-1][:max_drop]]
            rejected += [used[i] for i in worst]
            keep = np.setdiff1d(np.arange(len(used)), worst)
            used = [used[i] for i in keep]
            # Restart from the current estimate (faster and avoids a bad re-initialisation).
            rms, K, D, rvecs, tvecs, std, per_view = _calibrate([views[i] for i in used], image_size, K, D,
                                                                flags | cv2.CALIB_USE_INTRINSIC_GUESS)
    except cv2.error as e:
        raise IntrinsicsError(f"cv2.calibrateCamera failed: {e}") from e

    w, h = image_size
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(D)) and 0.2 * max(w, h) < K[0, 0] < 5.0 * max(w, h)
            and 0.2 * max(w, h) < K[1, 1] < 5.0 * max(w, h) and 0 < K[0, 2] < w and 0 < K[1, 2] < h):
        raise IntrinsicsError(f"implausible intrinsics (fx={K[0, 0]:.1f}, fy={K[1, 1]:.1f}, "
                              f"cx={K[0, 2]:.1f}, cy={K[1, 2]:.1f}); add views with tilted boards")
    used_counts = coverage_grid([views[i] for i in used], image_size)
    std_d = {n: float(std[k]) for k, n in enumerate(_STD_NAMES) if k < std.size}
    return IntrinsicsResult(
        image_size=image_size, K=K, dist=D, rms_px=rms, used=used, rejected=rejected,
        per_view_rms=[float(e) for e in per_view], std=std_d, fix_k3=bool(fix_k3),
        coverage=float(np.count_nonzero(used_counts)) / float(used_counts.size),
        border_coverage=_border_coverage(used_counts), rvecs=rvecs, tvecs=tvecs,
    )
