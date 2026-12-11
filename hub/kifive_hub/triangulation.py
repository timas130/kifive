"""Multi-view triangulation of keypoints (SPEC 7.3).

Per tick and joint: undistort each view to normalised coordinates, weighted DLT with rows
``w (x P3 - P1)``, ``w (y P3 - P2)`` (``w = conf``, ``P = [R | t]``), solved for all joints at once
with a batched SVD. Views are used when ``conf >= min_conf``. Reprojection errors are measured in
distorted pixels (the SVD null vector is computed from the 4x4 normal matrix, see
``triangulate_dlt``); with >= 3 views, while a view's error exceeds its camera's threshold
``max(12, 0.02 * image diagonal)`` one view is dropped and the joint re-triangulated. The dropped
view is chosen by leave-one-out (the removal that best explains the remaining views) rather than
"largest residual of the all-view solution", which picks the wrong view when the outlier camera
faces another camera. Joint confidence = mean conf of the used views x ``min(1, (views - 1) / 2)``.

Left/right swap repair: per camera, if exchanging its left/right keypoints (layout flip pairs)
reduces the camera's median body reprojection error (against the robust triangulation) by more
than 40 % and more than 8 px for ``swap_hysteresis`` consecutive ticks, the camera's swap state
toggles (and is applied from then on, re-triangulating the current tick).

Extensions beyond the SPEC (documented, configurable): views with the point behind the camera
are treated as outliers; a joint seen by exactly two views whose reprojection error exceeds
``two_view_reject_factor`` x threshold is reported invalid (two inconsistent rays have no
majority to fall back on). :class:`SingleViewContinuation` (used by the engine) carries a joint
that was triangulated through a short stretch with only one usable view.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence

import cv2
import numpy as np

from .calibration.cvcompat import undistort_points
from .calibration.store import CameraCalib
from .layouts import Layout

__all__ = [
    "SingleViewContinuation",
    "TriangulationConfig",
    "TriangulationResult",
    "Triangulator",
    "triangulate_dlt",
    "project_points",
]

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-12)


@dataclass
class TriangulationConfig:
    min_conf: float = 0.3
    #: Fixed reprojection threshold in px; ``None`` = ``max(max_reproj_min_px, diag_frac * diagonal)``.
    max_reproj_px: float | None = None
    max_reproj_min_px: float = 12.0
    max_reproj_diag_frac: float = 0.02
    #: Two-view joints with error > factor x threshold are invalid (``0`` disables).
    two_view_reject_factor: float = 3.0
    swap_repair: bool = True
    swap_min_ratio: float = 0.40
    swap_min_px: float = 8.0
    swap_hysteresis: int = 3
    #: Minimum number of body joints evaluated for a swap decision.
    swap_min_joints: int = 4


@dataclass
class TriangulationResult:
    points: np.ndarray          # (K, 3) world metres, NaN where invalid
    conf: np.ndarray            # (K,)
    views: np.ndarray           # (K,) number of views used
    used: np.ndarray            # (C, K) bool
    reproj_px: np.ndarray       # (C, K) reprojection error of every observed view (NaN = none)
    camera_err_px: np.ndarray   # (C,) median reprojection error of the camera's used body views
    swapped: np.ndarray         # (C,) current swap state per camera
    kpts_px: np.ndarray         # (C, K, 3) inputs after swap repair
    valid: np.ndarray = field(default=None)  # (K,) bool
    xn: np.ndarray | None = None              # (C, K, 2) undistorted normalised inputs (NaN = inactive)

    def __post_init__(self) -> None:
        if self.valid is None:
            self.valid = np.all(np.isfinite(self.points), axis=1)


def _median(v: np.ndarray) -> float:
    """Median of a small 1-D array via partition (np.median's overhead dominates at this size)."""
    n = v.size
    k = n // 2
    p = np.partition(v, k)
    if n % 2:
        return float(p[k])
    return 0.5 * float(p[k] + p[:k].max())


def triangulate_dlt(xn: np.ndarray, w: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Weighted DLT for many joints at once.

    ``xn`` ``(C, K, 2)`` normalised undistorted coordinates, ``w`` ``(C, K)`` weights (0 = unused
    view), ``P`` ``(C, 3, 4)``. Returns ``(K, 3)`` (NaN for joints with < 2 weighted views or a
    point at infinity).
    """
    C, K = w.shape
    if K == 0:
        return np.zeros((0, 3))
    x = np.nan_to_num(xn[..., 0:1])
    y = np.nan_to_num(xn[..., 1:2])
    P0 = P[:, None, 0, :]
    P1 = P[:, None, 1, :]
    P2 = P[:, None, 2, :]
    ww = np.where(w > 0, w, 0.0)[..., None]
    r1 = ww * (x * P2 - P0)                     # (C, K, 4) rows of A
    r2 = ww * (y * P2 - P1)
    # The DLT solution is the right singular vector of A (rows r1, r2 of every view) for the
    # smallest singular value, i.e. the eigenvector of the 4x4 normal matrix M = A^T A with the
    # smallest eigenvalue. M is accumulated directly. That eigenvector is found by inverse
    # iteration from e4 = (0, 0, 0, 1): the eigenvalue gap is huge (noise-level vs O(1) for any
    # usable geometry), so two iterations reproduce the batched SVD / eigh result to well below
    # a micrometre at ~2.5x lower cost than eigh (~6x lower than SVD). A relative shift of 1e-12
    # keeps exact (noise-free) data nonsingular; eigh is the fallback.
    M = np.einsum("cki,ckj->kij", r1, r1) + np.einsum("cki,ckj->kij", r2, r2)
    nviews = np.count_nonzero(w > 0, axis=0)
    usable = nviews >= 2
    M[~usable] = np.eye(4)
    tr = M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2] + M[:, 3, 3]
    Ms = M + (1e-12 * tr)[:, None, None] * np.eye(4)
    try:
        h = np.zeros((K, 4, 1))
        h[:, 3, 0] = 1.0
        for _ in range(2):
            h = np.linalg.solve(Ms, h)
            h /= np.sqrt(np.sum(h * h, axis=1, keepdims=True))
        Xh = h[:, :, 0]
        if not np.all(np.isfinite(Xh)):
            raise np.linalg.LinAlgError("non-finite inverse iteration")
    except np.linalg.LinAlgError:
        _, vecs = np.linalg.eigh(M)
        Xh = vecs[:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = Xh[:, :3] / Xh[:, 3:4]
    X[~usable | (np.abs(Xh[:, 3]) < 1e-12)] = np.nan
    return X


def project_points(X: np.ndarray, K: np.ndarray, dist: np.ndarray, R: np.ndarray, t: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Project world points ``(N, 3)`` into ``C`` cameras at once.

    ``K`` ``(C,3,3)``, ``dist`` ``(C,5)``, ``R`` ``(C,3,3)``, ``t`` ``(C,3)``. Returns distorted pixel
    coordinates ``(C, N, 2)`` and depths ``(C, N)``.
    """
    Xc = np.einsum("cij,nj->cni", R, X) + t[:, None, :]
    z = Xc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Xc[..., 0] / z
        y = Xc[..., 1] / z
    k1, k2, p1, p2, k3 = (dist[:, i:i + 1] for i in range(5))
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy2 = 2.0 * x * y
    xd = x * radial + p1 * xy2 + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + p2 * xy2
    u = K[:, 0, 0, None] * xd + K[:, 0, 1, None] * yd + K[:, 0, 2, None]
    v = K[:, 1, 1, None] * yd + K[:, 1, 2, None]
    return np.stack((u, v), axis=-1), z


class Triangulator:
    """Triangulates one layout's keypoints from a fixed set of calibrated cameras."""

    def __init__(self, cameras: Sequence[CameraCalib], layout: Layout,
                 cfg: TriangulationConfig | None = None) -> None:
        self.cfg = cfg or TriangulationConfig()
        self.layout = layout
        self.cameras = list(cameras)
        self.device_ids = [c.device_id for c in self.cameras]
        C = len(self.cameras)
        self.C = C
        self.K = np.array([c.K for c in self.cameras]).reshape(C, 3, 3)
        self.dist = np.array([c.dist for c in self.cameras]).reshape(C, 5)
        self.R = np.array([c.R for c in self.cameras]).reshape(C, 3, 3)
        self.t = np.array([c.t for c in self.cameras]).reshape(C, 3)
        self.P = np.concatenate((self.R, self.t[..., None]), axis=2)
        if self.cfg.max_reproj_px is not None:
            thr = [float(self.cfg.max_reproj_px)] * C
        else:
            thr = [max(self.cfg.max_reproj_min_px, self.cfg.max_reproj_diag_frac * c.diagonal_px)
                   for c in self.cameras]
        self.thr = np.array(thr, dtype=np.float64)
        self.flip_perm = np.array(layout.flip_perm, dtype=np.intp)
        self.body = np.array(layout.body_indices, dtype=np.intp)
        self.swapped = np.zeros(C, dtype=bool)
        self._swap_count = np.zeros(C, dtype=np.int32)

    def reset(self) -> None:
        self.swapped[:] = False
        self._swap_count[:] = 0

    def index_of(self, device_id: str) -> int | None:
        try:
            return self.device_ids.index(device_id)
        except ValueError:
            return None

    # ------------------------------------------------------------------ core
    def _undistort(self, px: np.ndarray, active: np.ndarray) -> np.ndarray:
        C, Kp, _ = px.shape
        xn = np.full((C, Kp, 2), np.nan)
        for c in range(C):
            if active[c]:
                pts = px[c, :, :2].astype(np.float64).reshape(-1, 1, 2)
                # cvcompat: OpenCV 4.x has no ``criteria`` keyword here (it is undistortPointsIter).
                xn[c] = undistort_points(pts, self.K[c], self.dist[c], _UNDISTORT_CRITERIA)
        return xn

    def _reproject(self, X: np.ndarray, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projections ``(C, n, 2)`` and pixel errors ``(C, n)`` (inf behind a camera, NaN for
        invalid points) of points ``X (n, 3)`` against observations ``px (C, n, >=2)``."""
        proj, z = project_points(np.nan_to_num(X), self.K, self.dist, self.R, self.t)
        err = np.linalg.norm(proj - px[..., :2], axis=-1)
        err = np.where(z > 1e-6, err, np.inf)
        err[:, ~np.isfinite(X).all(axis=1)] = np.nan
        return proj, err

    def _solve(self, px: np.ndarray, xn: np.ndarray, used: np.ndarray, conf: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Triangulate with outlier rejection. Mutates ``used``. Returns X, err (C,K), proj.

        While a joint has >= 3 views and a view's error exceeds its camera threshold, one view is
        dropped and the joint re-triangulated. The view to drop is chosen by leave-one-out: the
        view whose removal gives the smallest worst remaining error (relative to the
        thresholds). Simply dropping the view with the largest error of the all-view solution
        fails when the outlier camera faces another camera (opposite cameras see a lateral 3D
        shift alike, so the least-squares compromise puts the largest residual on the good
        opposite view).
        """
        n = used.sum(axis=0)
        w = np.where(used, conf, 0.0)
        X = triangulate_dlt(xn, w, self.P)
        proj, err = self._reproject(X, px)
        thr = self.thr[:, None]
        cams = np.arange(self.C)[:, None]
        for _ in range(max(0, self.C - 2)):
            ratio = np.where(used, err / thr, -np.inf)
            ratio = np.nan_to_num(ratio, nan=-np.inf, posinf=1e30)
            wr = ratio.max(axis=0)
            fail = (n >= 3) & (wr > 1.0)
            if not np.any(fail):
                break
            jd = np.nonzero(fail)[0]
            nj = jd.size
            best_score = np.full(nj, np.inf)
            best_c = np.argmax(ratio[:, jd], axis=0)          # fallback: the worst view
            best_X = np.full((nj, 3), np.nan)
            best_proj = np.zeros((self.C, nj, 2))
            best_err = np.full((self.C, nj), np.nan)
            u_sub = used[:, jd]
            c_sub = conf[:, jd]
            for c in range(self.C):
                cand = u_sub[c]
                if not cand.any():
                    continue
                wc = np.where(u_sub, c_sub, 0.0)
                wc[c] = 0.0
                Xc = triangulate_dlt(xn[:, jd], wc, self.P)
                pc, ec = self._reproject(Xc, px[:, jd])
                rc = np.where(u_sub & (cams != c), ec / thr, -np.inf)
                rc = np.nan_to_num(rc, nan=np.inf, posinf=1e30)
                score = np.where(cand & np.isfinite(Xc).all(axis=1), rc.max(axis=0), np.inf)
                better = score < best_score
                if np.any(better):
                    best_score[better] = score[better]
                    best_c[better] = c
                    best_X[better] = Xc[better]
                    best_proj[:, better] = pc[:, better]
                    best_err[:, better] = ec[:, better]
            used[best_c, jd] = False
            n[jd] -= 1
            found = np.isfinite(best_score)
            if np.any(found):
                jf = jd[found]
                X[jf] = best_X[found]
                proj[:, jf] = best_proj[:, found]
                err[:, jf] = best_err[:, found]
            if np.any(~found):
                jn = jd[~found]
                Xs = triangulate_dlt(xn[:, jn], np.where(used[:, jn], conf[:, jn], 0.0), self.P)
                X[jn] = Xs
                ps, es = self._reproject(Xs, px[:, jn])
                proj[:, jn] = ps
                err[:, jn] = es
        return X, err, proj

    def _finish(self, X: np.ndarray, err: np.ndarray, used: np.ndarray, conf: np.ndarray, px: np.ndarray
                ) -> TriangulationResult:
        n = used.sum(axis=0)
        valid = (n >= 2) & np.all(np.isfinite(X), axis=1)
        # behind-camera or non-finite errors among used views invalidate the joint
        bad_used = used & ~np.isfinite(err)
        valid &= ~bad_used.any(axis=0)
        if self.cfg.two_view_reject_factor and self.cfg.two_view_reject_factor > 0:
            ratio = np.where(used, err / self.thr[:, None], 0.0)
            ratio = np.nan_to_num(ratio, nan=0.0, posinf=1e30)
            valid &= ~((n == 2) & (ratio.max(axis=0) > self.cfg.two_view_reject_factor))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_conf = np.where(n > 0, np.sum(np.where(used, conf, 0.0), axis=0) / np.maximum(n, 1), 0.0)
        jconf = mean_conf * np.minimum(1.0, (n - 1) / 2.0)
        jconf = np.where(valid, np.clip(jconf, 0.0, 1.0), 0.0)
        pts = np.where(valid[:, None], X, np.nan)
        # per-camera median body error over used views
        cam_err = np.full(self.C, np.nan)
        eb = np.where(used[:, self.body] & valid[None, self.body], err[:, self.body], np.nan)
        for c in range(self.C):
            v = eb[c][np.isfinite(eb[c])]
            if v.size:
                cam_err[c] = _median(v)
        reproj = np.where(px[..., 2] > 0, err, np.nan)
        return TriangulationResult(points=pts, conf=jconf, views=np.where(valid, n, 0).astype(np.int32),
                                   used=used & valid[None, :], reproj_px=reproj, camera_err_px=cam_err,
                                   swapped=self.swapped.copy(), kpts_px=px, valid=valid)

    # ------------------------------------------------------------------ public
    def __call__(self, kpts_px: np.ndarray, active: np.ndarray | None = None) -> TriangulationResult:
        """Triangulate one tick.

        ``kpts_px`` ``(C, K, 3)`` pixel x, y and conf per calibrated camera (order of
        ``self.cameras``); ``active`` ``(C,)`` marks cameras that contribute this tick.
        """
        px = np.array(kpts_px, dtype=np.float64, copy=True)
        if active is None:
            active = np.ones(self.C, dtype=bool)
        active = np.asarray(active, dtype=bool)
        px[~active, :, 2] = 0.0
        if np.any(self.swapped):
            px[self.swapped] = px[self.swapped][:, self.flip_perm]
        xn = self._undistort(px, active)
        conf = np.where(np.isfinite(px[..., 2]), px[..., 2], 0.0)
        finite = np.all(np.isfinite(xn), axis=-1)
        used = (conf >= self.cfg.min_conf) & active[:, None] & finite

        X, err, proj = self._solve(px, xn, used, conf)
        if self.cfg.swap_repair and int(active.sum()) >= 3:
            toggle = self._swap_decision(px, proj, X, used, conf, active)
            if toggle is not None:
                self.swapped[toggle] = ~self.swapped[toggle]
                px[toggle] = px[toggle][self.flip_perm]
                xn[toggle] = xn[toggle][self.flip_perm]
                conf[toggle] = conf[toggle][self.flip_perm]
                used = (conf >= self.cfg.min_conf) & active[:, None] & np.all(np.isfinite(xn), axis=-1)
                X, err, proj = self._solve(px, xn, used, conf)
        else:
            self._swap_count[:] = 0
        res = self._finish(X, err, used, conf, px)
        res.xn = xn
        return res

    def _swap_decision(self, px: np.ndarray, proj: np.ndarray, X: np.ndarray, used: np.ndarray,
                       conf: np.ndarray, active: np.ndarray) -> int | None:
        b = self.body
        bp = self.flip_perm[b]
        validX = np.all(np.isfinite(X[b]), axis=1)
        pb = proj[:, b]                                   # (C, B, 2)
        ok_o = (conf[:, b] >= self.cfg.min_conf) & validX[None]
        ok_s = (conf[:, bp] >= self.cfg.min_conf) & validX[None]
        both = ok_o & ok_s & np.all(np.isfinite(pb), axis=-1)
        eo = np.linalg.norm(pb - px[:, b, :2], axis=-1)
        es = np.linalg.norm(pb - px[:, bp, :2], axis=-1)
        best, best_gain = None, 0.0
        for c in range(self.C):
            m = both[c]
            if not active[c] or int(m.sum()) < self.cfg.swap_min_joints:
                self._swap_count[c] = 0
                continue
            mo = _median(eo[c][m])
            ms = _median(es[c][m])
            gain = mo - ms
            if ms < (1.0 - self.cfg.swap_min_ratio) * mo and gain > self.cfg.swap_min_px:
                self._swap_count[c] += 1
                if self._swap_count[c] >= self.cfg.swap_hysteresis and gain > best_gain:
                    best, best_gain = c, gain
            else:
                self._swap_count[c] = 0
        if best is not None:
            self._swap_count[best] = 0
        return best


class SingleViewContinuation:
    """Carries joints through short stretches with a single usable view (extension of SPEC 7.3).

    With two phones every dropout of one phone (a slow frame, a stalled pose thread, a joint
    occluded in one view) leaves joints with one view, which cannot be triangulated. Such a joint is
    continued on the ray of its most confident view, at the depth (in that camera) of its
    *reference*: the filtered position at the last tick it was triangulated from >= 2 views
    (:meth:`set_reference`). The camera then fixes the joint's lateral motion; only its depth is
    frozen. Bounds, so that it cannot run away:

    * only within ``max_ms`` of the reference (after that the joint is invalid as before);
    * the reference is only ever set from multi-view estimates (never from continued points), so
      the depth cannot drift, and the next multi-view estimate replaces it (re-acquisition);
    * a continued point farther than ``max_dist_m`` from the reference, or with the reference
      behind / too close to the camera, is not used.

    Continued joints have ``views = 1`` and ``conf = view conf x conf_factor`` (a 2-view joint
    has ``mean conf x 0.5``).
    """

    def __init__(self, tri: Triangulator, max_ms: float = 500.0, conf_factor: float = 0.3,
                 max_dist_m: float = 0.5, min_depth_m: float = 0.2) -> None:
        self.tri = tri
        self.max_ns = int(max(0.0, float(max_ms)) * 1e6)
        self.conf_factor = float(conf_factor)
        self.max_dist_m = float(max_dist_m)
        self.min_depth_m = float(min_depth_m)
        self.K = int(tri.layout.num_kpts)
        self.reset()

    def reset(self) -> None:
        self.ref = np.full((self.K, 3), np.nan)
        self.t_ref = np.zeros(self.K, dtype=np.int64)
        self.has_ref = np.zeros(self.K, dtype=bool)

    def set_reference(self, t_ns: int, points: np.ndarray, mask: np.ndarray) -> None:
        """Joints in ``mask`` were triangulated from >= 2 views at ``t_ns``; ``points`` are their
        (filtered) positions."""
        m = np.asarray(mask, dtype=bool) & np.all(np.isfinite(points), axis=1)
        if np.any(m):
            self.ref[m] = points[m]
            self.t_ref[m] = int(t_ns)
            self.has_ref[m] = True

    def usable(self, t_ns: int) -> np.ndarray:
        """``(K,)`` joints with a reference recent enough to be continued at ``t_ns``."""
        if self.max_ns <= 0:
            return np.zeros(self.K, dtype=bool)
        return self.has_ref & (int(t_ns) - self.t_ref <= self.max_ns)

    def apply(self, t_ns: int, res: TriangulationResult) -> np.ndarray:
        """Continue the invalid joints of ``res`` that qualify (modifies ``res`` in place: points,
        valid, conf, views, used). Returns the ``(K,)`` mask of continued joints."""
        single = np.zeros(self.K, dtype=bool)
        if self.max_ns <= 0 or res.xn is None:
            return single
        cand = ~res.valid & self.usable(t_ns)
        if not np.any(cand):
            return single
        conf = np.nan_to_num(res.kpts_px[..., 2], nan=0.0)             # (C, K); 0 for inactive cameras
        ok = (conf >= self.tri.cfg.min_conf) & np.all(np.isfinite(res.xn), axis=-1)
        cand &= ok.any(axis=0)
        j = np.nonzero(cand)[0]
        if j.size == 0:
            return single
        c = np.argmax(np.where(ok[:, j], conf[:, j], -1.0), axis=0)
        R = self.tri.R[c]
        t = self.tri.t[c]
        ref = self.ref[j]
        z = np.einsum("nij,nj->ni", R, ref)[:, 2] + t[:, 2]
        ray = np.column_stack((res.xn[c, j, 0], res.xn[c, j, 1], np.ones(j.size)))
        Xw = np.einsum("nji,nj->ni", R, ray * z[:, None] - t)          # R^T (X_cam - t)
        good = (z > self.min_depth_m) & np.all(np.isfinite(Xw), axis=1)
        good &= np.linalg.norm(Xw - ref, axis=1) <= self.max_dist_m
        if not np.any(good):
            return single
        j, c, Xw = j[good], c[good], Xw[good]
        res.points[j] = Xw
        res.valid[j] = True
        res.conf[j] = np.clip(conf[c, j] * self.conf_factor, 0.0, 1.0)
        res.views[j] = 1
        res.used[c, j] = True
        single[j] = True
        return single
