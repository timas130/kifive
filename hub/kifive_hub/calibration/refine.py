"""Optional refinement of the extrinsics from synchronised 2D body keypoints (SPEC 9, step 4).

After the board calibration, a recording of normal tracking (~30 s) gives many 2D keypoints per
camera at common times. Bundle adjustment over

* the poses of all cameras except a reference camera (gauge: it keeps its world pose, so the
  world/floor frame stays attached to the rig),
* optionally one focal-length scale per camera (``fx, fy`` scaled together, prior 2 %),
* one free 3D point per (frame, joint) observation, initialised by weighted DLT triangulation,

with residuals ``sqrt(conf) * (project(X) - uv)`` in pixels, a weak prior pulling the extrinsics
towards the board calibration (``sigma`` = 1 deg / 5 cm per pixel-equivalent, as verified in the
research notes), and a **scale lock**: the summed pairwise distance between camera centres
(the board-derived baselines) is held at its original value by a stiff residual and restored
exactly afterwards (a similarity transform about the reference camera does not change any
reprojection error). Keypoints alone cannot observe the metric scale.

Robustness (research finding): ``loss='huber'`` with ``x_scale='jac'`` barely moves the cameras on
this problem, while ``loss='linear'`` plus anipose-style iterative outlier rejection (drop
observations above 20 px, then 10 px, then 6 px, re-triangulating in between) converges in a few
evaluations per pass and is robust to left/right swaps and other gross errors. That is the
default; ``loss`` can be changed.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from .blas import limit_blas_threads
from .cvcompat import undistort_points
from .geometry import from_T, make_T, project, rot_angle_deg, rotate, to_T
from .store import Calibration

__all__ = ["RefineResult", "RefineError", "refine_with_keypoints", "triangulate_dlt_batch", "baseline_length"]


class RefineError(RuntimeError):
    """Not enough usable keypoint observations."""


def triangulate_dlt_batch(xn: np.ndarray, w: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Weighted DLT for many points: ``xn (C, N, 2)`` normalised undistorted coordinates,
    ``w (C, N)`` weights (0 = unused), ``P (C, 3, 4)`` ``[R | t]``. Returns ``(N, 3)``, NaN where fewer
    than two views have weight."""
    x = np.nan_to_num(xn[..., 0])[..., None]
    y = np.nan_to_num(xn[..., 1])[..., None]
    ww = np.where(w > 0, w, 0.0)[..., None]
    rows = np.concatenate([ww * (x * P[:, None, 2, :] - P[:, None, 0, :]),
                           ww * (y * P[:, None, 2, :] - P[:, None, 1, :])], axis=0)    # (2C, N, 4)
    A = np.transpose(rows, (1, 0, 2))                                                  # (N, 2C, 4)
    _, _, Vt = np.linalg.svd(A)
    h = Vt[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = h[:, :3] / h[:, 3:4]
    X[(np.count_nonzero(w > 0, axis=0) < 2) | (np.abs(h[:, 3]) < 1e-12)] = np.nan
    return X


def baseline_length(T_cam_world: Sequence[np.ndarray]) -> float:
    """Sum of pairwise distances between camera centres (the quantity the scale lock preserves)."""
    C = np.array([-T[:3, :3].T @ T[:3, 3] for T in T_cam_world])
    d = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    return float(np.sum(np.triu(d, 1)))


@dataclass
class RefineResult:
    """Refined calibration and diagnostics."""

    calibration: Calibration
    rms_before_px: float
    rms_after_px: float
    per_camera_rms_px: dict[str, float]
    rot_change_deg: dict[str, float]
    centre_change_m: dict[str, float]
    focal_scale: dict[str, float]
    n_points: int
    n_obs: int
    passes: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"rms_before_px": self.rms_before_px, "rms_after_px": self.rms_after_px,
                "per_camera_rms_px": dict(self.per_camera_rms_px), "rot_change_deg": dict(self.rot_change_deg),
                "centre_change_m": dict(self.centre_change_m), "focal_scale": dict(self.focal_scale),
                "n_points": self.n_points, "n_obs": self.n_obs, "passes": list(self.passes)}


def _ba(T_cw: list[np.ndarray], K: np.ndarray, D: np.ndarray, uv: np.ndarray, w: np.ndarray, X0: np.ndarray,
        ref: int, T_prior: list[np.ndarray], L0: float, refine_focal: bool, sigma_rot: float, sigma_t: float,
        sigma_f: float, scale_weight: float, loss: str, max_nfev: int):
    """One BA pass. ``uv (C, N, 2)``, ``w (C, N)`` weights (0 = unused), ``X0 (N, 3)``."""
    C, N = w.shape
    cams = [c for c in range(C) if c != ref]
    nc = len(cams)
    nf = C if refine_focal else 0
    obs_c, obs_p = np.nonzero(w > 0)
    M = obs_c.size
    sw = np.sqrt(w[obs_c, obs_p])[:, None]
    U = uv[obs_c, obs_p]
    Dn = D[obs_c]
    e0 = np.concatenate([np.concatenate(from_T(T_prior[c])) for c in cams]) if nc else np.zeros(0)
    x0 = np.concatenate([np.concatenate(from_T(T_cw[c])) for c in cams] + [np.zeros(nf)] + [X0.ravel()])
    prior_scale = np.tile(np.r_[[sigma_rot] * 3, [sigma_t] * 3], nc)
    o_f, o_x = 6 * nc, 6 * nc + nf
    fixed = np.concatenate(from_T(T_cw[ref]))

    def unpack(x):
        cp = np.zeros((C, 6))
        cp[ref] = fixed
        if nc:
            cp[cams] = x[:o_f].reshape(nc, 6)
        fs = np.exp(x[o_f:o_x]) if nf else np.ones(C)
        return cp, fs, x[o_x:].reshape(N, 3)

    def centres(cp):
        return np.array([-to_T(cp[c, :3], cp[c, 3:])[:3, :3].T @ cp[c, 3:] for c in range(C)])

    def fun(x):
        cp, fs, X = unpack(x)
        Kc = K[obs_c].copy()
        Kc[:, 0, 0] *= fs[obs_c]
        Kc[:, 1, 1] *= fs[obs_c]
        Xc = rotate(X[obs_p], cp[obs_c, :3]) + cp[obs_c, 3:]
        r = ((project(Xc, Kc, Dn) - U) * sw).ravel()
        parts = [r, (x[:o_f] - e0) / prior_scale]
        if nf:
            parts.append(x[o_f:o_x] / sigma_f)
        if scale_weight > 0:
            Cw = centres(cp)
            d = np.linalg.norm(Cw[:, None, :] - Cw[None, :, :], axis=-1)
            parts.append(np.array([scale_weight * (np.sum(np.triu(d, 1)) / L0 - 1.0)]))
        return np.concatenate(parts)

    # Jacobian sparsity.
    rows, cols = [], []
    cam_col = np.full(C, -1)
    cam_col[cams] = np.arange(nc)
    r_idx = np.arange(2 * M)
    o_of_r = r_idx // 2
    k6, k3 = np.arange(6), np.arange(3)
    cc = cam_col[obs_c[o_of_r]]
    has = cc >= 0
    rows.append(np.repeat(r_idx[has], 6))
    cols.append(np.repeat(6 * cc[has], 6) + np.tile(k6, int(has.sum())))
    if nf:
        rows.append(r_idx)
        cols.append(o_f + obs_c[o_of_r])
    rows.append(np.repeat(r_idx, 3))
    cols.append(np.repeat(o_x + 3 * obs_p[o_of_r], 3) + np.tile(k3, 2 * M))
    row = 2 * M
    rows.append(row + np.arange(6 * nc))
    cols.append(np.arange(6 * nc))
    row += 6 * nc
    if nf:
        rows.append(row + np.arange(nf))
        cols.append(o_f + np.arange(nf))
        row += nf
    if scale_weight > 0:
        rows.append(np.full(6 * nc, row))
        cols.append(np.arange(6 * nc))
        row += 1
    rr, cl = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(rr.size, np.int8), (rr, cl)), shape=(row, x0.size)).tocsr()
    A.data[:] = 1
    with limit_blas_threads(1):          # see blas.py: threaded BLAS makes lsmr ~8x slower here
        res = least_squares(fun, x0, jac_sparsity=A, x_scale="jac", loss=loss, method="trf", tr_solver="lsmr",
                            tr_options={"atol": 1e-10, "btol": 1e-10}, ftol=1e-6, max_nfev=max_nfev)
    cp, fs, X = unpack(res.x)
    T_new = [to_T(cp[c, :3], cp[c, 3:]) for c in range(C)]
    Kc = K[obs_c].copy()
    Kc[:, 0, 0] *= fs[obs_c]
    Kc[:, 1, 1] *= fs[obs_c]
    err = np.full((C, N), np.nan)
    Xc = rotate(X[obs_p], cp[obs_c, :3]) + cp[obs_c, 3:]
    err[obs_c, obs_p] = np.linalg.norm(project(Xc, Kc, Dn) - U, axis=1)
    return T_new, fs, X, err, res


def refine_with_keypoints(calib: Calibration, keypoints: np.ndarray, conf: np.ndarray | None = None, *,
                          joint_indices: Sequence[int] | None = None, conf_min: float = 0.5, min_views: int = 2,
                          max_points: int = 10000, thresholds_px: Sequence[float] = (20.0, 10.0, 6.0),
                          refine_focal: bool = False, prior_sigma_rot_deg: float = 1.0, prior_sigma_t_m: float = 0.05,
                          prior_sigma_focal: float = 0.02, lock_scale: bool = True, scale_weight: float = 1e4,
                          ref: int | str = 0, loss: str = "linear", max_nfev: int = 30, seed: int = 0) -> RefineResult:
    """Refine ``calib`` from synchronised keypoints.

    ``keypoints``: ``(C, F, J, 2 or 3)`` or ``(C, N, 2 or 3)`` pixels in the camera order of
    ``calib.cameras`` (``x, y[, conf]``; NaN or conf 0 = missing). ``conf``: ``(C, F, J)`` /
    ``(C, N)``, defaults to the third channel. ``joint_indices`` restricts the joints (axis J);
    use well-localised body joints, not fingers. Observations below ``conf_min`` are ignored and
    points need ``min_views`` views; at most ``max_points`` points are used (random subset).
    Returns a :class:`RefineResult` with a new :class:`Calibration` (the input is not modified).
    """
    kp = np.asarray(keypoints, np.float64)
    C = len(calib.cameras)
    if kp.shape[0] != C:
        raise RefineError(f"keypoints have {kp.shape[0]} cameras, calibration has {C}")
    if kp.ndim == 4:
        if joint_indices is not None:
            kp = kp[:, :, list(joint_indices)]
            if conf is not None:
                conf = np.asarray(conf)[:, :, list(joint_indices)]
        kp = kp.reshape(C, -1, kp.shape[-1])
        if conf is not None:
            conf = np.asarray(conf, np.float64).reshape(C, -1)
    elif kp.ndim != 3:
        raise RefineError("keypoints must be (C, F, J, 2|3) or (C, N, 2|3)")
    uv = kp[..., :2]
    if conf is None:
        conf = kp[..., 2] if kp.shape[-1] >= 3 else np.ones(uv.shape[:2])
    conf = np.asarray(conf, np.float64)
    w = np.where(np.isfinite(uv).all(axis=-1) & (conf >= conf_min), conf, 0.0)
    good = np.count_nonzero(w > 0, axis=0) >= min_views
    idx = np.nonzero(good)[0]
    if idx.size < 50:
        raise RefineError(f"only {idx.size} keypoints are seen by >= {min_views} cameras (need >= 50)")
    if idx.size > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_points, replace=False))
    uv = np.nan_to_num(uv[:, idx])
    w = w[:, idx]
    N = idx.size

    ref_i = ref if isinstance(ref, int) else [c.device_id for c in calib.cameras].index(ref)
    K = np.array([c.K for c in calib.cameras])
    D = np.array([c.dist for c in calib.cameras])
    T0 = [make_T(c.R, c.t) for c in calib.cameras]
    L0 = baseline_length(T0)
    T = [t.copy() for t in T0]
    fs = np.ones(C)
    passes: list[dict] = []
    rms_before = None
    err = np.full((C, N), np.nan)
    for i in range(len(thresholds_px) + 1):
        Kf = K.copy()
        Kf[:, 0, 0] *= fs
        Kf[:, 1, 1] *= fs
        xn = np.stack([undistort_points(uv[c], Kf[c], D[c]) for c in range(C)])
        X0 = triangulate_dlt_batch(xn, w, np.array([t[:3] for t in T]))
        ok = np.all(np.isfinite(X0), axis=1) & (np.count_nonzero(w > 0, axis=0) >= 2)
        # Points behind any used camera are triangulation failures.
        for c in range(C):
            z = (X0 @ T[c][:3, :3].T + T[c][:3, 3])[:, 2]
            ok &= ~((w[c] > 0) & ~(z > 0))
        if ok.sum() < 50:
            raise RefineError("too few points survive triangulation")
        wk = np.where(ok[None, :], w, 0.0)
        if rms_before is None:
            obs_c, obs_p = np.nonzero(wk > 0)
            Xc = np.einsum("nij,nj->ni", np.array([T[c][:3, :3] for c in obs_c]), X0[obs_p]) + np.array([T[c][:3, 3] for c in obs_c])
            e = np.linalg.norm(project(Xc, Kf[obs_c], D[obs_c]) - uv[obs_c, obs_p], axis=1)
            rms_before = float(np.sqrt(np.mean(e ** 2)))
        T, fs_new, _X, err_ok, res = _ba(T, Kf, D, uv[:, ok], wk[:, ok], X0[ok], ref_i, T0, L0, refine_focal,
                                        np.radians(prior_sigma_rot_deg), prior_sigma_t_m, prior_sigma_focal,
                                        scale_weight if lock_scale else 0.0, loss, max_nfev)
        fs = fs * fs_new
        err = np.full((C, N), np.nan)
        err[:, ok] = err_ok
        e = err[np.isfinite(err)]
        passes.append({"threshold_px": float(thresholds_px[i - 1]) if i else None, "points": int(ok.sum()),
                       "obs": int(e.size), "rms_px": float(np.sqrt(np.mean(e ** 2))), "nfev": int(res.nfev)})
        if i < len(thresholds_px):
            w = np.where(np.nan_to_num(err, nan=np.inf) < thresholds_px[i], w, 0.0)

    # Exact scale restoration about the reference camera centre (reprojection-invariant).
    if lock_scale:
        s = L0 / baseline_length(T)
        c_ref = -T[ref_i][:3, :3].T @ T[ref_i][:3, 3]
        for c in range(C):
            Rc = T[c][:3, :3]
            cen = -Rc.T @ T[c][:3, 3]
            cen = c_ref + s * (cen - c_ref)
            T[c] = make_T(Rc, -Rc @ cen)

    new = copy.deepcopy(calib)
    per_rms, rot_ch, cen_ch, fsd = {}, {}, {}, {}
    for c, cam in enumerate(new.cameras):
        old_centre = cam.center_w.copy()
        old_R = cam.R.copy()
        cam.R = T[c][:3, :3].copy()
        cam.t = T[c][:3, 3].copy()
        if refine_focal:
            cam.K = cam.K.copy()
            cam.K[0, 0] *= fs[c]
            cam.K[1, 1] *= fs[c]
        e = err[c][np.isfinite(err[c])]
        per_rms[cam.device_id] = float(np.sqrt(np.mean(e ** 2))) if e.size else 0.0
        rot_ch[cam.device_id] = rot_angle_deg(old_R, cam.R)
        cen_ch[cam.device_id] = float(np.linalg.norm(cam.center_w - old_centre))
        fsd[cam.device_id] = float(fs[c])
    e = err[np.isfinite(err)]
    return RefineResult(calibration=new, rms_before_px=float(rms_before), rms_after_px=float(np.sqrt(np.mean(e ** 2))),
                        per_camera_rms_px=per_rms, rot_change_deg=rot_ch, centre_change_m=cen_ch, focal_scale=fsd,
                        n_points=int(N), n_obs=int(e.size), passes=passes)
