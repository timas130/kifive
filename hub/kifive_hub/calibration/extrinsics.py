"""Multi-camera extrinsic calibration from synchronised ChArUco views (SPEC section 9, step 2).

Pipeline (verified on synthetic data in docs/research/calib-camera2.md, section A2):

1. **Grouping** (:func:`group_synchronised`): detections from different phones whose hub capture
   times are within 15 ms form one group (one physical board pose). Extension: when the board is
   held still (corners move < ``still_px`` between consecutive uploads of the same phone), frames
   whose still intervals overlap are grouped too; phones upload calibration JPEGs on their own
   timers, so exact 15 ms coincidences are otherwise rare.
2. **Per-view board poses**: ``solvePnPGeneric(IPPE)`` + ``solvePnPRefineLM`` per camera and group;
   views with RMS > 2 px are dropped; views where the planar mirror solution fits almost as well
   are flagged ambiguous and only used for initialisation when nothing better exists.
3. **Pairwise relative poses**: per camera pair, ``T_b_a = T_b_board * inv(T_a_board)`` per shared
   group, robustly averaged (rotation medoid -> inlier chordal L2 mean, MAD thresholds).
4. **Robust rotation averaging + spanning tree**: a maximum spanning tree over inlier
   co-observation counts (rooted at the reference camera) gives the initial poses; they are then
   refined over *all* edges by IRLS chordal rotation averaging and a robust linear least-squares
   solve for the translations (so one bad pair cannot corrupt the initial solution).
5. **Bundle adjustment** (``scipy.optimize.least_squares``, Huber loss with ``f_scale`` = 1 px,
   sparse Jacobian, ``lsmr`` with tight ``atol``/``btol`` = 1e-12, which the research found
   essential) over all non-reference camera poses and all board poses (optionally per-camera
   ``fx, fy, cx, cy, k1, k2``); then corner and group outliers are rejected and a second pass runs.
   The metric scale comes from the board geometry; the gauge is the reference camera at identity.

Everything here is expressed in the reference camera frame (``T_cam_ref``); ``world.py`` moves
it to the floor frame.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from .blas import limit_blas_threads
from .detect import BoardDetection, BoardPose, solve_board_pose
from .geometry import (
    from_T,
    inv_T,
    make_T,
    project,
    project_to_so3,
    robust_mean_T,
    rot_angle_deg,
    rotate,
    to_T,
)

__all__ = [
    "SyncGroup",
    "ExtrinsicsResult",
    "ExtrinsicsError",
    "group_synchronised",
    "calibrate_extrinsics",
    "estimate_static_board_pose",
    "GROUP_TOLERANCE_NS",
]

#: SPEC 9: frames whose effective capture times are within 15 ms belong to one group.
GROUP_TOLERANCE_NS = 15_000_000


class ExtrinsicsError(RuntimeError):
    """Extrinsics could not be computed (too little overlap, disconnected camera graph, ...)."""


# =============================================================================== grouping
@dataclass
class SyncGroup:
    """Detections of one board pose seen by several cameras."""

    t_ns: int                                  # hub time of the anchor frame
    dets: dict[str, BoardDetection]            # device_id -> detection
    static: bool = False                       # formed through overlapping still intervals
    max_dt_ns: int = 0                         # largest |t - t_anchor| among members

    def __len__(self) -> int:
        return len(self.dets)


def _median_disp(a: BoardDetection, b: BoardDetection, min_common: int = 6) -> float:
    common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    if common.size < min_common:
        return float("inf")
    return float(np.median(np.linalg.norm(a.corners[ia] - b.corners[ib], axis=1)))


def _still_intervals(frames: Sequence[tuple[int, BoardDetection]], still_px: float, max_gap_ns: int
                     ) -> list[tuple[int, int]]:
    """Per frame (sorted by time) the interval during which the board was still in this camera.

    Consecutive frames are linked when they are at most ``max_gap_ns`` apart and the shared corners
    moved less than ``still_px`` (median); a chain is broken when it drifts more than
    ``2 * still_px`` from its first frame. Frames not in a chain get a zero-length interval.
    """
    n = len(frames)
    out = [(t, t) for t, _ in frames]
    i = 0
    while i < n:
        j = i
        while (j + 1 < n and frames[j + 1][0] - frames[j][0] <= max_gap_ns
               and _median_disp(frames[j][1], frames[j + 1][1]) < still_px
               and _median_disp(frames[i][1], frames[j + 1][1]) < 2.0 * still_px):
            j += 1
        if j > i:
            for k in range(i, j + 1):
                out[k] = (frames[i][0], frames[j][0])
        i = j + 1
    return out


def group_synchronised(frames: Mapping[str, Sequence[tuple[int, BoardDetection]]],
                       tolerance_ns: int = GROUP_TOLERANCE_NS, use_still: bool = True, still_px: float = 0.6,
                       max_still_gap_ns: int = 600_000_000, min_cams: int = 2) -> list[SyncGroup]:
    """Group detections ``{device_id: [(t_hub_ns, detection), ...]}`` into synchronised board poses.

    Greedy in time order: each unused frame anchors a group; every other device contributes its
    unused frame closest in time that is within ``tolerance_ns`` of the anchor, or (``use_still``)
    whose still interval overlaps the anchor's still interval (both non-degenerate, padded by the
    tolerance). Groups with fewer than ``min_cams`` devices are discarded. Each frame is used at
    most once.
    """
    devs = [d for d in frames if len(frames[d]) > 0]
    per: dict[str, list[tuple[int, BoardDetection]]] = {d: sorted(frames[d], key=lambda x: x[0]) for d in devs}
    times = {d: [t for t, _ in per[d]] for d in devs}
    still = {d: (_still_intervals(per[d], still_px, max_still_gap_ns) if use_still else [(t, t) for t in times[d]])
             for d in devs}
    max_len = {d: max([hi - lo for lo, hi in still[d]] + [0]) for d in devs}
    used = {d: np.zeros(len(per[d]), dtype=bool) for d in devs}
    order = sorted(((t, d, i) for d in devs for i, t in enumerate(times[d])), key=lambda x: (x[0], x[1]))
    groups: list[SyncGroup] = []
    for t_a, d_a, i_a in order:
        if used[d_a][i_a]:
            continue
        lo_a, hi_a = still[d_a][i_a]
        a_still = hi_a > lo_a
        members = {d_a: (i_a, 0)}
        is_static = False
        for d in devs:
            if d == d_a:
                continue
            span = tolerance_ns + (hi_a - lo_a) + max_len[d]
            k0 = bisect.bisect_left(times[d], t_a - span)
            k1 = bisect.bisect_right(times[d], t_a + span)
            best, best_dt, best_static = None, None, False
            for k in range(k0, k1):
                if used[d][k]:
                    continue
                dt = abs(times[d][k] - t_a)
                ok, via_still = dt <= tolerance_ns, False
                if not ok and use_still and a_still:
                    lo, hi = still[d][k]
                    if hi > lo and lo - tolerance_ns <= hi_a and lo_a <= hi + tolerance_ns:
                        ok, via_still = True, True
                if ok and (best_dt is None or dt < best_dt):
                    best, best_dt, best_static = k, dt, via_still
            if best is not None:
                members[d] = (best, best_dt)
                is_static |= best_static
        if len(members) < min_cams:
            continue
        for d, (k, _) in members.items():
            used[d][k] = True
        groups.append(SyncGroup(t_ns=int(t_a), dets={d: per[d][k][1] for d, (k, _) in members.items()},
                                static=is_static, max_dt_ns=int(max(dt for _, dt in members.values()))))
    return groups


# =============================================================================== result type
@dataclass
class ExtrinsicsResult:
    """Camera poses relative to the reference camera (``T_cam_ref``) and diagnostics."""

    device_ids: list[str]
    ref_index: int
    T_cam_ref: list[np.ndarray]
    K: list[np.ndarray]
    dist: list[np.ndarray]
    rms_px: float
    per_camera_rms_px: dict[str, float]
    per_camera_obs: dict[str, int]
    board_poses: dict[int, np.ndarray]           # group index -> T_ref_board
    groups_used: list[int]
    groups_rejected: list[int]
    pair_counts: np.ndarray                      # (C, C) inlier co-observations
    init_rms_px: float
    outliers: int                                # corners rejected (per-view PnP + BA residual tests)
    info: dict = field(default_factory=dict)

    @property
    def ref_device(self) -> str:
        return self.device_ids[self.ref_index]

    def to_json(self) -> dict:
        return {
            "device_ids": list(self.device_ids), "ref_device": self.ref_device, "rms_px": float(self.rms_px),
            "init_rms_px": float(self.init_rms_px),
            "per_camera_rms_px": {k: float(v) for k, v in self.per_camera_rms_px.items()},
            "per_camera_obs": {k: int(v) for k, v in self.per_camera_obs.items()},
            "groups_used": len(self.groups_used), "groups_rejected": len(self.groups_rejected),
            "outliers": int(self.outliers), "pair_counts": self.pair_counts.astype(int).tolist(),
            **{k: v for k, v in self.info.items() if isinstance(v, (int, float, str, bool))},
        }


# =============================================================================== initialisation
def _pairwise(poses: list[list[BoardPose | None]]) -> tuple[dict, np.ndarray]:
    """Robust relative pose ``T_b_a`` per camera pair from shared groups (prefers unambiguous views)."""
    C, F = len(poses), len(poses[0]) if poses else 0
    rel: dict[tuple[int, int], np.ndarray] = {}
    count = np.zeros((C, C))
    for a in range(C):
        for b in range(a + 1, C):
            both = [f for f in range(F) if poses[a][f] is not None and poses[b][f] is not None]
            good = [f for f in both if not poses[a][f].ambiguous and not poses[b][f].ambiguous]
            use = good if len(good) >= 3 else both
            if len(use) < 1:
                continue
            Ts = [poses[b][f].T @ inv_T(poses[a][f].T) for f in use]
            T_ba, inl = robust_mean_T(Ts)
            rel[(a, b)] = T_ba
            rel[(b, a)] = inv_T(T_ba)
            # Single co-observations are allowed but weighted low so trees prefer well-supported pairs.
            count[a, b] = count[b, a] = float(inl.sum()) if len(use) >= 3 else 0.5 * float(inl.sum())
    return rel, count


def _spanning_tree(rel: dict, count: np.ndarray, ref: int) -> list[np.ndarray]:
    C = count.shape[0]
    W = np.where(count > 0, 1.0 / np.maximum(count, 1e-9), 0.0)
    mst = minimum_spanning_tree(csr_matrix(W))
    mst = mst + mst.T
    order, pred = breadth_first_order(mst, ref, directed=False, return_predecessors=True)
    if len(order) < C:
        missing = sorted(set(range(C)) - set(order.tolist()))
        raise ExtrinsicsError(f"camera graph not connected: cameras {missing} share no board views with the reference")
    T = [None] * C
    T[ref] = np.eye(4)
    for c in order[1:]:
        p = pred[c]
        T[c] = rel[(p, c)] @ T[p]              # T_c_ref = T_c_p * T_p_ref
    return T


def _global_average(T_init: list[np.ndarray], rel: dict, count: np.ndarray, ref: int, iters: int = 10,
                    rot_delta_deg: float = 2.0, trans_delta_m: float = 0.05) -> list[np.ndarray]:
    """Refine spanning-tree poses over all edges: IRLS chordal rotation averaging, then robust
    linear least squares for translations (``t_c = R_cp t_p + t_cp`` per edge, ``t_ref = 0``)."""
    C = len(T_init)
    edges = [(p, c) for (p, c) in rel if count[p, c] > 0]
    if len(edges) <= 2 * (C - 1):                 # a tree (each edge appears twice): nothing to average
        return T_init
    R = [T[:3, :3].copy() for T in T_init]
    for _ in range(iters):
        for c in range(C):
            if c == ref:
                continue
            M = np.zeros((3, 3))
            for (p, cc) in edges:
                if cc != c:
                    continue
                Rc_p = rel[(p, c)][:3, :3] @ R[p]
                ang = rot_angle_deg(R[c], Rc_p)
                M += count[p, c] / max(1.0, ang / rot_delta_deg) * Rc_p
            if np.any(M):
                R[c] = project_to_so3(M)
    # Translations: unknowns t_c for c != ref.
    idx = {c: k for k, c in enumerate([c for c in range(C) if c != ref])}
    w = np.array([count[p, c] for (p, c) in edges], dtype=np.float64)
    robust = np.ones(len(edges))
    t = np.zeros((C, 3))
    for _ in range(4):
        A = np.zeros((3 * len(edges), 3 * len(idx)))
        b = np.zeros(3 * len(edges))
        for e, (p, c) in enumerate(edges):
            s = np.sqrt(w[e] * robust[e])
            R_cp = rel[(p, c)][:3, :3]
            rows = slice(3 * e, 3 * e + 3)
            if c != ref:
                A[rows, 3 * idx[c]:3 * idx[c] + 3] += s * np.eye(3)
            if p != ref:
                A[rows, 3 * idx[p]:3 * idx[p] + 3] -= s * R_cp
            b[rows] = s * rel[(p, c)][:3, 3]
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        for c, k in idx.items():
            t[c] = sol[3 * k:3 * k + 3]
        res = np.array([np.linalg.norm(t[c] - rel[(p, c)][:3, :3] @ t[p] - rel[(p, c)][:3, 3]) for (p, c) in edges])
        robust = 1.0 / np.maximum(1.0, res / trans_delta_m)
    out = []
    for c in range(C):
        out.append(np.eye(4) if c == ref else make_T(R[c], t[c]))
    return out


def _init_board_pose(cands: list[tuple[BoardPose, np.ndarray]]) -> np.ndarray | None:
    """Robust ``T_ref_board`` from per-camera poses: ``cands = [(pose, T_ref_cam), ...]``.

    Unambiguous views define the consensus; for ambiguous views the IPPE solution closer to the
    consensus is chosen."""
    if not cands:
        return None
    firm = [Tr @ p.T for p, Tr in cands if not p.ambiguous]
    if firm:
        T0 = robust_mean_T(firm)[0] if len(firm) > 1 else firm[0]
    else:
        # All ambiguous: pick the combination with the best mutual agreement (each camera's best or alt).
        opts = [(Tr @ p.T, None if p.alt_T is None else Tr @ p.alt_T) for p, Tr in cands]
        flat = [T for pair in opts for T in pair if T is not None]
        def spread(T):
            return sum(min(rot_angle_deg(T[:3, :3], o[:3, :3]) + 100.0 * np.linalg.norm(T[:3, 3] - o[:3, 3])
                           for o in pair if o is not None) for pair in opts)
        T0 = min(flat, key=spread)
    chosen = []
    for p, Tr in cands:
        T = Tr @ p.T
        if p.ambiguous and p.alt_T is not None:
            Ta = Tr @ p.alt_T
            if rot_angle_deg(Ta[:3, :3], T0[:3, :3]) < rot_angle_deg(T[:3, :3], T0[:3, :3]):
                T = Ta
        chosen.append(T)
    return robust_mean_T(chosen)[0] if len(chosen) > 1 else chosen[0]


# =============================================================================== bundle adjustment
@dataclass
class _Obs:
    cam: np.ndarray          # (M,) camera index per corner
    frm: np.ndarray          # (M,) frame (group) index per corner (index into the BA frame list)
    P: np.ndarray            # (M, 3) board points
    U: np.ndarray            # (M, 2) observed pixels


def _collect(obs: list[list[BoardDetection | None]], frames: list[int]) -> _Obs:
    cam, frm, P, U = [], [], [], []
    for c in range(len(obs)):
        for fi, f in enumerate(frames):
            o = obs[c][f]
            if o is None or len(o) == 0:
                continue
            n = len(o)
            cam.append(np.full(n, c))
            frm.append(np.full(n, fi))
            P.append(o.obj_points)
            U.append(o.corners)
    if not cam:
        raise ExtrinsicsError("no observations for bundle adjustment")
    return _Obs(np.concatenate(cam), np.concatenate(frm), np.vstack(P).astype(np.float64), np.vstack(U).astype(np.float64))


def _bundle_adjust(obs: list[list[BoardDetection | None]], K: list[np.ndarray], D: list[np.ndarray],
                   T_c_ref: list[np.ndarray], T_ref_b: dict[int, np.ndarray], ref: int, loss: str, f_scale: float,
                   refine_intrinsics: bool, max_nfev: int) -> tuple[list[np.ndarray], dict[int, np.ndarray], dict]:
    C = len(obs)
    frames = sorted(T_ref_b)
    data = _collect(obs, frames)
    cams = [c for c in range(C) if c != ref]
    cam_col = np.full(C, -1)
    cam_col[cams] = np.arange(len(cams))
    K0 = np.asarray(K, np.float64)
    D0 = np.asarray([np.ravel(d)[:5] for d in D], np.float64)
    nc, nf, nobs = len(cams), len(frames), data.cam.size
    ni = C if refine_intrinsics else 0
    intr0 = np.column_stack([K0[:, 0, 0], K0[:, 1, 1], K0[:, 0, 2], K0[:, 1, 2], D0[:, 0], D0[:, 1]])
    x0 = np.concatenate([np.concatenate(from_T(T_c_ref[c])) for c in cams] + ([intr0.ravel()] if ni else [])
                        + [np.concatenate(from_T(T_ref_b[f])) for f in frames]) if (nc or ni or nf) else np.zeros(0)
    o_int, o_brd = 6 * nc, 6 * nc + 6 * ni

    def unpack(x: np.ndarray):
        cp = np.zeros((C, 6))
        if nc:
            cp[cams] = x[:o_int].reshape(nc, 6)
        Kc, Dc = K0.copy(), D0.copy()
        if ni:
            it = x[o_int:o_brd].reshape(C, 6)
            Kc[:, 0, 0], Kc[:, 1, 1], Kc[:, 0, 2], Kc[:, 1, 2] = it[:, 0], it[:, 1], it[:, 2], it[:, 3]
            Dc[:, 0], Dc[:, 1] = it[:, 4], it[:, 5]
        return cp, Kc, Dc, x[o_brd:].reshape(nf, 6)

    def residuals(x: np.ndarray) -> np.ndarray:
        cp, Kc, Dc, bp = unpack(x)
        Xr = rotate(data.P, bp[data.frm, :3]) + bp[data.frm, 3:]          # board -> ref
        Xc = rotate(Xr, cp[data.cam, :3]) + cp[data.cam, 3:]              # ref -> camera
        return (project(Xc, Kc[data.cam], Dc[data.cam]) - data.U).ravel()

    # Jacobian sparsity: rows 2m, 2m+1 depend on camera block, intrinsics block and frame block.
    rows, cols = [], []
    r2 = np.repeat(np.arange(nobs) * 2, 2) + np.tile([0, 1], nobs)          # (2*nobs,)
    obs_of_row = np.repeat(np.arange(nobs), 2)
    k6 = np.arange(6)
    cc = cam_col[data.cam][obs_of_row]
    has = cc >= 0
    rows.append(np.repeat(r2[has], 6))
    cols.append((6 * cc[has])[:, None].repeat(6, 1).ravel() + np.tile(k6, int(has.sum())))
    if ni:
        rows.append(np.repeat(r2, 6))
        cols.append((o_int + 6 * data.cam[obs_of_row])[:, None].repeat(6, 1).ravel() + np.tile(k6, 2 * nobs))
    rows.append(np.repeat(r2, 6))
    cols.append((o_brd + 6 * data.frm[obs_of_row])[:, None].repeat(6, 1).ravel() + np.tile(k6, 2 * nobs))
    rr, cc_ = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(rr.size, dtype=np.int8), (rr, cc_)), shape=(2 * nobs, x0.size)).tocsr()
    A.data[:] = 1

    r0 = residuals(x0)
    with limit_blas_threads(1):
        res = least_squares(residuals, x0, jac_sparsity=A, x_scale="jac", loss=loss, f_scale=f_scale, method="trf",
                            tr_solver="lsmr", tr_options={"atol": 1e-12, "btol": 1e-12},   # tight lsmr: essential
                            ftol=1e-8, xtol=1e-8, max_nfev=max_nfev)
    cp, Kc, Dc, bp = unpack(res.x)
    T_c = [to_T(cp[c, :3], cp[c, 3:]) for c in range(C)]
    T_b = {f: to_T(bp[i, :3], bp[i, 3:]) for i, f in enumerate(frames)}
    r = res.fun.reshape(-1, 2)
    info = {"r0": r0.reshape(-1, 2), "r": r, "cam": data.cam, "frm": np.asarray(frames)[data.frm], "nfev": int(res.nfev),
            "status": int(res.status), "n_params": int(x0.size), "n_obs": int(nobs), "K": [Kc[c] for c in range(C)],
            "D": [Dc[c] for c in range(C)]}
    return T_c, T_b, info


def _rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(r * r, axis=1)))) if r.size else 0.0


# =============================================================================== main entry
def calibrate_extrinsics(groups: Sequence[SyncGroup | Mapping[str, BoardDetection]],
                         intrinsics: Mapping[str, tuple[np.ndarray, np.ndarray]],
                         device_ids: Sequence[str] | None = None, ref: str | int | None = None,
                         min_corners: int = 6, max_pnp_rms_px: float = 2.0, refine_intrinsics: bool = False,
                         loss: str = "huber", f_scale_px: float = 1.0, max_nfev: int = 200,
                         reject_k_sigma: float = 3.0, reject_floor_px: float = 2.0,
                         group_reject_factor: float = 4.0, group_reject_floor_px: float = 3.0) -> ExtrinsicsResult:
    """Calibrate camera poses from synchronised board groups.

    ``groups``: :class:`SyncGroup` or plain ``{device_id: BoardDetection}`` mappings.
    ``intrinsics``: ``{device_id: (K, dist)}`` for every device. ``device_ids`` fixes the camera
    order (default: order of first appearance); ``ref`` (id or index, default the first camera) is
    the gauge camera (identity pose).
    """
    gdets = [g.dets if isinstance(g, SyncGroup) else dict(g) for g in groups]
    if device_ids is None:
        seen: list[str] = []
        for g in gdets:
            for d in g:
                if d not in seen:
                    seen.append(d)
        device_ids = seen
    device_ids = list(device_ids)
    C, F = len(device_ids), len(gdets)
    if C < 2:
        raise ExtrinsicsError("need at least two cameras")
    missing = [d for d in device_ids if d not in intrinsics]
    if missing:
        raise ExtrinsicsError(f"no intrinsics for {missing}")
    ref_i = 0 if ref is None else (device_ids.index(ref) if isinstance(ref, str) else int(ref))
    K = [np.asarray(intrinsics[d][0], np.float64).reshape(3, 3) for d in device_ids]
    D = [np.asarray(intrinsics[d][1], np.float64).reshape(-1)[:5] for d in device_ids]

    obs: list[list[BoardDetection | None]] = [[None] * F for _ in range(C)]
    poses: list[list[BoardPose | None]] = [[None] * F for _ in range(C)]
    n_pnp_out = 0
    for f, g in enumerate(gdets):
        for d, det in g.items():
            if d not in device_ids or det is None or len(det) < min_corners:
                continue
            c = device_ids.index(d)
            p = solve_board_pose(det, K[c], D[c], min_corners=min_corners)
            if p is None or p.rms_px > max_pnp_rms_px:
                continue
            obs[c][f] = det if p.inliers is None else det.subset(p.inliers)
            n_pnp_out += 0 if p.inliers is None else int((~p.inliers).sum())
            poses[c][f] = p
    n_views = [sum(o is not None for o in obs[c]) for c in range(C)]
    if min(n_views) == 0:
        raise ExtrinsicsError("no usable board views for " + ", ".join(d for d, n in zip(device_ids, n_views) if n == 0))

    rel, count = _pairwise(poses)
    T_tree = _spanning_tree(rel, count, ref_i)
    T_c_ref = _global_average(T_tree, rel, count, ref_i)

    T_ref_b: dict[int, np.ndarray] = {}
    for f in range(F):
        cands = [(poses[c][f], inv_T(T_c_ref[c])) for c in range(C) if poses[c][f] is not None]
        if len(cands) >= 2:
            T_ref_b[f] = _init_board_pose(cands)
    if not T_ref_b:
        raise ExtrinsicsError("no board pose was seen by two cameras")
    # Single-camera groups add no constraint: drop them from the observations.
    for f in range(F):
        if f not in T_ref_b:
            for c in range(C):
                obs[c][f] = None

    # Pass 1: robust BA on everything.
    T_c, T_b, info1 = _bundle_adjust(obs, K, D, T_c_ref, T_ref_b, ref_i, loss, f_scale_px, refine_intrinsics, max_nfev)
    init_rms = _rms(info1["r0"])

    # Outliers: corners with large residuals, then whole groups (board moved / bad sync) with large RMS.
    rn = np.linalg.norm(info1["r"], axis=1)
    thr = max(reject_floor_px, reject_k_sigma * 1.4826 * float(np.median(rn)))
    groups_rejected: list[int] = []
    grp_rms = {f: _rms(info1["r"][info1["frm"] == f]) for f in T_b}
    med_g = float(np.median(list(grp_rms.values())))
    g_thr = max(group_reject_floor_px, group_reject_factor * med_g)
    for f, v in grp_rms.items():
        if v > g_thr:
            groups_rejected.append(f)
    obs2: list[list[BoardDetection | None]] = [[None] * F for _ in range(C)]
    k = 0
    n_out = 0
    for c in range(C):
        for f in sorted(T_b):
            o = obs[c][f]
            if o is None:
                continue
            n = len(o)
            good = rn[k:k + n] < thr
            k += n
            n_out += int((~good).sum())
            if f in groups_rejected or good.sum() < 4:
                continue
            obs2[c][f] = o if good.all() else o.subset(good)
    T_b2 = {}
    for f, T in T_b.items():
        if sum(obs2[c][f] is not None for c in range(C)) >= 2:
            T_b2[f] = T
        else:
            for c in range(C):
                obs2[c][f] = None
            if f not in groups_rejected:
                groups_rejected.append(f)
    if not T_b2:
        raise ExtrinsicsError("all board groups were rejected as outliers")
    K2 = info1["K"] if refine_intrinsics else K
    D2 = info1["D"] if refine_intrinsics else D
    T_c, T_b, info2 = _bundle_adjust(obs2, K2, D2, T_c, T_b2, ref_i, loss, f_scale_px, refine_intrinsics, max_nfev)
    seen_after = set(info2["cam"].tolist())
    lost = [device_ids[c] for c in range(C) if c not in seen_after]
    if lost:
        raise ExtrinsicsError(f"cameras {lost} lost all observations to outlier rejection")

    r = info2["r"]
    per_rms = {device_ids[c]: _rms(r[info2["cam"] == c]) for c in range(C)}
    per_n = {device_ids[c]: int(np.count_nonzero(info2["cam"] == c)) for c in range(C)}
    return ExtrinsicsResult(
        device_ids=device_ids, ref_index=ref_i, T_cam_ref=T_c, K=list(info2["K"]), dist=list(info2["D"]),
        rms_px=_rms(r), per_camera_rms_px=per_rms, per_camera_obs=per_n, board_poses=T_b,
        groups_used=sorted(T_b), groups_rejected=sorted(groups_rejected), pair_counts=count, init_rms_px=init_rms,
        outliers=n_pnp_out + n_out,
        info={"nfev": info1["nfev"] + info2["nfev"], "outliers_pnp": n_pnp_out, "outliers_ba": n_out, "n_params": info2["n_params"], "n_obs": info2["n_obs"],
              "corner_threshold_px": thr, "group_threshold_px": g_thr, "rms_pass1_px": _rms(info1["r"]),
              "refined_intrinsics": bool(refine_intrinsics)},
    )


# =============================================================================== static board (floor)
def estimate_static_board_pose(observations: Sequence[tuple[int, BoardDetection]], K: Sequence[np.ndarray],
                               D: Sequence[np.ndarray], T_cam_ref: Sequence[np.ndarray], min_corners: int = 6,
                               max_pnp_rms_px: float = 2.0, f_scale_px: float = 1.0
                               ) -> tuple[np.ndarray, dict]:
    """Pose ``T_ref_board`` of a board that did not move, from any number of detections per camera
    (``observations = [(camera_index, detection), ...]``) with fixed, calibrated cameras.

    Initialisation: robust mean of the per-view PnP poses mapped to the reference frame (views that
    disagree, e.g. because the board was moved, are dropped). Refinement: Huber least squares of
    the 6 board-pose parameters over the reprojection errors of all consistent views.
    Returns ``(T_ref_board, info)`` with per-camera RMS and the number of views used.
    """
    cands, views = [], []
    for c, det in observations:
        if det is None or len(det) < min_corners:
            continue
        p = solve_board_pose(det, K[c], D[c], min_corners=min_corners)
        if p is None or p.rms_px > max_pnp_rms_px:
            continue
        cands.append((p, inv_T(T_cam_ref[c])))
        views.append((c, det if p.inliers is None else det.subset(p.inliers)))
    if not cands:
        raise ExtrinsicsError("the board was not detected by any calibrated camera")
    T0 = _init_board_pose(cands)
    # Consistency: drop views whose own pose (best IPPE solution matching T0) is far from the consensus.
    keep = []
    for (p, Tr), v in zip(cands, views):
        Ts = [Tr @ p.T] + ([Tr @ p.alt_T] if p.alt_T is not None else [])
        ok = any(rot_angle_deg(T[:3, :3], T0[:3, :3]) < 5.0 and np.linalg.norm(T[:3, 3] - T0[:3, 3]) < 0.10 for T in Ts)
        if ok:
            keep.append(v)
    if not keep:
        keep = views
    cam = np.concatenate([np.full(len(d), c) for c, d in keep])
    P = np.vstack([d.obj_points for _, d in keep])
    U = np.vstack([d.corners for _, d in keep])
    Kc = np.asarray([np.asarray(K[c], np.float64) for c in cam])
    Dc = np.asarray([np.asarray(D[c], np.float64).reshape(-1)[:5] for c in cam])
    Tcr = np.asarray([np.asarray(T, np.float64) for T in T_cam_ref])
    rv_c = np.asarray([from_T(Tcr[c])[0] for c in range(len(Tcr))])
    t_c = Tcr[:, :3, 3]

    def residuals(x: np.ndarray) -> np.ndarray:
        Xr = rotate(P, np.broadcast_to(x[:3], P.shape)) + x[3:]
        Xc = rotate(Xr, rv_c[cam]) + t_c[cam]
        return (project(Xc, Kc, Dc) - U).ravel()

    x0 = np.concatenate(from_T(T0))
    res = least_squares(residuals, x0, loss="huber", f_scale=f_scale_px, x_scale="jac", method="trf",
                        ftol=1e-12, xtol=1e-12, max_nfev=200)
    T = to_T(res.x[:3], res.x[3:])
    r = res.fun.reshape(-1, 2)
    per_cam = {int(c): _rms(r[cam == c]) for c in np.unique(cam)}
    return T, {"rms_px": _rms(r), "per_camera_rms_px": per_cam, "views_used": len(keep), "views_total": len(views),
               "cameras": sorted({int(c) for c, _ in keep})}
