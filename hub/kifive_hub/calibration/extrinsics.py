"""Multi-camera extrinsic calibration from synchronised ChArUco views (SPEC section 9, step 2).

Pipeline (verified on synthetic data in docs/research/calib-camera2.md, section A2):

1. **Grouping** (:func:`group_synchronised`): phones upload calibration JPEGs in hub-time slots
   (``X-KF-Slot``: one upload per ``calib_interval_ms`` slot, the camera frame nearest the slot
   time), so detections from different phones with the same slot whose hub capture times are
   within 40 ms form one group (one physical board pose). Fallbacks for uploads without a slot
   (or whose slot partner is missing): detections within 15 ms, and still-board grouping (corners
   move < ``still_px`` between consecutive uploads of the same phone; frames whose still
   intervals overlap are grouped).
2. **Per-view board poses**: ``solvePnPGeneric(IPPE)`` + ``solvePnPRefineLM`` per camera and group;
   views with RMS > 2 px are dropped; views where the planar mirror solution fits almost as well
   are flagged ambiguous and only used for initialisation when nothing better exists.
3. **Pairwise relative poses**: per camera pair, ``T_b_a = T_b_board * inv(T_a_board)`` per shared
   group, robustly averaged (rotation medoid -> inlier chordal L2 mean, MAD thresholds).
4. **Robust rotation averaging + spanning tree**: a maximum spanning tree over inlier
   co-observation counts (rooted at the reference camera) gives the initial poses; they are then
   refined over *all* edges by IRLS chordal rotation averaging and a robust linear least-squares
   solve for the translations, both starting from the tree poses with Cauchy weights (the
   averaged poses are kept only if they fit the edges better than the tree), so one bad pair
   cannot corrupt the initial solution.
5. **View consistency** (:func:`_consistent_views`): with the initial camera poses, the views of
   one group must show the board at the same place in the reference frame (within 10 deg and
   10 cm + 5 % of the camera-board distance, either IPPE solution). Only the largest agreeing set
   of each group is kept: the grouping cannot tell frames of *different* boards or board
   positions apart when they share an upload slot (several boards in view, e.g. one per phone
   left over from a parallel intrinsics session; a board moved within the slot; a phone with a
   wrong clock), and such views would drag the bundle adjustment into a wrong minimum. Steps 3-5
   are repeated without the inconsistent views until the kept set is stable; a camera that
   agrees with fewer than half of its groups is first re-initialised by resection
   (:func:`_resect`: its board views against the board poses of the other cameras). A camera
   left without any consistent view is an error that names it.
6. **Bundle adjustment** (``scipy.optimize.least_squares``, Huber loss with ``f_scale`` = 1 px,
   sparse Jacobian, ``lsmr`` with tight ``atol``/``btol`` = 1e-12, which the research found
   essential) over all non-reference camera poses and all board poses (optionally per-camera
   ``fx, fy, cx, cy, k1, k2``); then corner and view outliers are rejected with per-camera robust
   thresholds (a camera's residuals are judged against its own residual distribution, not one
   dominated by the other cameras) and a second pass runs. If a camera would keep fewer than a
   quarter of its views it is re-initialised by resection and the first pass repeated; a camera
   that still keeps none is an error that names it and says why, one that keeps fewer than half
   gets a warning (as do views left out in step 5). The metric scale comes from the board
   geometry; the gauge is the reference camera at identity.

Everything here is expressed in the reference camera frame (``T_cam_ref``); ``world.py`` moves
it to the floor frame.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Mapping, Sequence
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
    "SLOT_TOLERANCE_NS",
    "CONSISTENCY_ROT_DEG",
    "CONSISTENCY_TRANS_M",
    "CONSISTENCY_TRANS_REL",
]

#: SPEC 9: frames whose effective capture times are within 15 ms belong to one group.
GROUP_TOLERANCE_NS = 15_000_000
#: Frames of the same upload slot belong to one group when their hub capture times are within
#: 40 ms: each phone picks the frame within half a frame period of the slot time (+-17 ms at
#: 30 fps), plus the error of the phone's own hub-time estimate.
SLOT_TOLERANCE_NS = 40_000_000
#: View consistency (SPEC 9): two views of one group agree when the board poses they give in the
#: reference frame (initial camera poses) differ by less than this rotation and less than
#: ``CONSISTENCY_TRANS_M + CONSISTENCY_TRANS_REL * distance`` (the larger camera-board distance).
#: Far above what PnP noise and initial pose errors give (< 2 deg, a few cm), far below what
#: frames of different boards or board positions give.
CONSISTENCY_ROT_DEG = 10.0
CONSISTENCY_TRANS_M = 0.10
CONSISTENCY_TRANS_REL = 0.05
#: Why a camera's views can disagree with the other cameras' views of the same groups, and what
#: to do about it (for error messages).
_CAUSES = "several boards in view, the board moving during an upload slot, or a wrong clock on this phone"
_ACTION = "hold one board still where this phone and another phone both see it, at a few more poses, and compute again"


class ExtrinsicsError(RuntimeError):
    """Extrinsics could not be computed (too little overlap, disconnected camera graph, ...)."""


# =============================================================================== grouping
@dataclass
class SyncGroup:
    """Detections of one board pose seen by several cameras."""

    t_ns: int                                  # hub time of the anchor (earliest) frame
    dets: dict[str, BoardDetection]            # device_id -> detection
    static: bool = False                       # formed through overlapping still intervals
    max_dt_ns: int = 0                         # largest |t - t_anchor| among members
    slot: int | None = None                    # formed from the upload slot ``slot``

    def __len__(self) -> int:
        return len(self.dets)


def _median_disp(a: BoardDetection, b: BoardDetection, min_common: int = 6) -> float:
    common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    if common.size < min_common:
        return float("inf")
    return float(np.median(np.linalg.norm(a.corners[ia] - b.corners[ib], axis=1)))


def _displacement(cache: dict | None) -> Callable[[BoardDetection, BoardDetection], float]:
    """:func:`_median_disp`, memoised in ``cache`` (a dict owned by the caller) when given, so
    regrouping after new uploads only measures the new pairs of detections."""
    if cache is None:
        return _median_disp

    def disp(a: BoardDetection, b: BoardDetection) -> float:
        key = (id(a), id(b))
        hit = cache.get(key)
        if hit is None or hit[0] is not a or hit[1] is not b:
            hit = (a, b, _median_disp(a, b))       # holding a and b keeps their ids unique
            cache[key] = hit
        return hit[2]
    return disp


def _still_intervals(frames: Sequence[tuple], still_px: float, max_gap_ns: int,
                     disp: Callable[[BoardDetection, BoardDetection], float] = _median_disp) -> list[tuple[int, int]]:
    """Per frame (sorted by time) the interval during which the board was still in this camera.

    Consecutive frames are linked when they are at most ``max_gap_ns`` apart and the shared corners
    moved less than ``still_px`` (median); a chain is broken when it drifts more than
    ``2 * still_px`` from its first frame. Frames not in a chain get a zero-length interval.
    """
    n = len(frames)
    out = [(f[0], f[0]) for f in frames]
    i = 0
    while i < n:
        j = i
        while (j + 1 < n and frames[j + 1][0] - frames[j][0] <= max_gap_ns
               and disp(frames[j][1], frames[j + 1][1]) < still_px
               and disp(frames[i][1], frames[j + 1][1]) < 2.0 * still_px):
            j += 1
        if j > i:
            for k in range(i, j + 1):
                out[k] = (frames[i][0], frames[j][0])
        i = j + 1
    return out


class _Unused:
    """The not yet used indices of ``0..n-1``: nearest one at or after / at or before an index.

    Union-find with path halving, so repeated searches never rescan used frames.
    """

    def __init__(self, free: Sequence[bool]):
        n = len(free)
        self._next = [k if f else k + 1 for k, f in enumerate(free)] + [n]       # index n: "none"
        self._prev = [0] + [k + 1 if f else k for k, f in enumerate(free)]       # shifted by one; 0: "none"

    def next(self, k: int) -> int:
        """Smallest unused index ``>= k`` (``n`` if none)."""
        nxt = self._next
        k = min(max(k, 0), len(nxt) - 1)
        while nxt[k] != k:
            nxt[k] = nxt[nxt[k]]
            k = nxt[k]
        return k

    def prev(self, k: int) -> int:
        """Largest unused index ``<= k`` (``-1`` if none)."""
        prv = self._prev
        i = min(max(k + 1, 0), len(prv) - 1)
        while prv[i] != i:
            prv[i] = prv[prv[i]]
            i = prv[i]
        return i - 1

    def use(self, k: int) -> None:
        self._next[k] = k + 1
        self._prev[k + 1] = k


def _slot_members(items: list[tuple[int, str, int]], tolerance_ns: int) -> dict[str, int]:
    """Uploads of one slot ``[(t, device, index), ...]``: the largest set of devices whose capture
    times all lie within ``tolerance_ns`` (one frame per device; ties: the tighter set)."""
    items = sorted(items)
    best_key, best = None, {}
    for i, (t0, _, _) in enumerate(items):
        sel: dict[str, tuple[int, int]] = {}
        for t, d, k in items[i:]:
            if t - t0 > tolerance_ns:
                break
            sel.setdefault(d, (t, k))
        key = (len(sel), t0 - max(t for t, _ in sel.values()))
        if best_key is None or key > best_key:
            best_key, best = key, {d: k for d, (_, k) in sel.items()}
    return best


def group_synchronised(frames: Mapping[str, Sequence[tuple]], tolerance_ns: int = GROUP_TOLERANCE_NS,
                       use_still: bool = True, still_px: float = 0.6, max_still_gap_ns: int = 600_000_000,
                       min_cams: int = 2, slot_tolerance_ns: int = SLOT_TOLERANCE_NS, slot_motion_px: float = 0.2,
                       cache: dict | None = None) -> list[SyncGroup]:
    """Group detections ``{device_id: [(t_hub_ns, detection[, slot]), ...]}`` into synchronised board poses.

    1. **Slots**: uploads of different devices with the same slot whose hub capture times are
       within ``slot_tolerance_ns`` form a group. A member is left out when the board moved fast
       enough in its camera that the capture time difference to the group's median time shifts
       it by more than ``slot_motion_px`` (image speed from the device's neighbouring uploads), so
       held boards (hand tremor) always group but a board swept between phones does not.
    2. The remaining frames, greedy in time order: each unused frame anchors a group; every other
       device contributes its unused frame closest in time that is within ``tolerance_ns`` of the
       anchor, or (``use_still``) whose still interval overlaps the anchor's still interval (both
       non-degenerate, padded by the tolerance).

    Groups with fewer than ``min_cams`` devices are discarded. Each frame is used at most once.
    Groups are returned in time order. ``cache``: a dict kept by the caller between calls to
    memoise corner displacements. Cost ``O(N log N)`` in the number of frames, also when the
    board rests still for minutes.
    """
    disp = _displacement(cache)
    devs = [d for d in frames if len(frames[d]) > 0]
    per: dict[str, list[tuple[int, BoardDetection, int | None]]] = {
        d: sorted(((int(f[0]), f[1], f[2] if len(f) > 2 else None) for f in frames[d]), key=lambda x: x[0])
        for d in devs}
    times = {d: [f[0] for f in per[d]] for d in devs}
    still = {d: (_still_intervals(per[d], still_px, max_still_gap_ns, disp) if use_still
                 else [(t, t) for t in times[d]]) for d in devs}
    used = {d: [False] * len(per[d]) for d in devs}
    groups: list[SyncGroup] = []

    def speed(d: str, k: int) -> float:
        """Image speed (px/s) of the board around frame ``k`` of ``d``: the slower of the displacements
        to the neighbouring uploads (0 without a neighbour within ``max_still_gap_ns``)."""
        ts, v = times[d], []
        for j in (k - 1, k + 1):
            if 0 <= j < len(ts) and 0 < abs(ts[j] - ts[k]) <= max_still_gap_ns:
                v.append(disp(per[d][min(j, k)][1], per[d][max(j, k)][1]) * 1e9 / abs(ts[j] - ts[k]))
        return min(v) if v else 0.0

    by_slot: dict[int, list[tuple[int, str, int]]] = {}
    for d in devs:
        for k, (t, _, s) in enumerate(per[d]):
            if s is not None:
                by_slot.setdefault(int(s), []).append((t, d, k))
    for s in sorted(by_slot):
        members = _slot_members(by_slot[s], slot_tolerance_ns)
        if len(members) < min_cams:
            continue
        t_mid = float(np.median([times[d][k] for d, k in members.items()]))
        moving = [d for d, k in members.items() if speed(d, k) * abs(times[d][k] - t_mid) / 1e9 > slot_motion_px]
        for d in moving:                     # captured at another instant of a moving board: unusable
            used[d][members.pop(d)] = True
        if len(members) < min_cams:
            continue
        t0 = min(times[d][k] for d, k in members.items())
        for d, k in members.items():
            used[d][k] = True
        groups.append(SyncGroup(t_ns=t0, dets={d: per[d][k][1] for d, k in members.items()}, slot=s,
                                max_dt_ns=max(times[d][k] for d, k in members.items()) - t0))

    # Candidates of a still anchor [lo_a, hi_a]: frames whose still interval overlaps it (padded by
    # the tolerance). Still intervals of one device are disjoint chains in time order, so their lo
    # and hi bounds are non-decreasing and the candidates form one index range [k0, k1).
    lo = {d: [a for a, _ in still[d]] for d in devs}
    hi = {d: [b for _, b in still[d]] for d in devs}
    free = {d: _Unused([not u for u in used[d]]) for d in devs}
    free_still = {d: _Unused([not u and b > a for u, (a, b) in zip(used[d], still[d])]) for d in devs}
    order = sorted(((t, d, i) for d in devs for i, t in enumerate(times[d]) if not used[d][i]),
                   key=lambda x: (x[0], x[1]))
    for t_a, d_a, i_a in order:
        if used[d_a][i_a]:
            continue
        lo_a, hi_a = still[d_a][i_a]
        a_still = use_still and hi_a > lo_a
        members = {d_a: (i_a, 0)}
        is_static = False
        for d in devs:
            if d == d_a:
                continue
            ts = times[d]
            p = bisect.bisect_left(ts, t_a)
            best, best_dt, via_still = None, None, False
            for k in (free[d].prev(p - 1), free[d].next(p)):        # the nearest unused frame
                if 0 <= k < len(ts):
                    dt = abs(ts[k] - t_a)
                    if dt <= tolerance_ns and (best_dt is None or dt < best_dt):
                        best, best_dt = k, dt
            if best is None and a_still:
                k0 = bisect.bisect_left(hi[d], lo_a - tolerance_ns)
                k1 = bisect.bisect_right(lo[d], hi_a + tolerance_ns)
                for k in (free_still[d].prev(min(p, k1) - 1), free_still[d].next(max(p, k0))):
                    if k0 <= k < k1:
                        dt = abs(ts[k] - t_a)
                        if best_dt is None or dt < best_dt:
                            best, best_dt, via_still = k, dt, True
            if best is not None:
                members[d] = (best, best_dt)
                is_static |= via_still
        if len(members) < min_cams:
            continue
        for d, (k, _) in members.items():
            used[d][k] = True
            free[d].use(k)
            free_still[d].use(k)
        groups.append(SyncGroup(t_ns=int(t_a), dets={d: per[d][k][1] for d, (k, _) in members.items()},
                                static=is_static, max_dt_ns=int(max(dt for _, dt in members.values()))))
    groups.sort(key=lambda g: g.t_ns)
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
    info: dict = field(default_factory=dict)     # also: per_camera_views {id: [used, total]},
                                                 # views_inconsistent, cameras_reinitialised, warnings

    @property
    def ref_device(self) -> str:
        return self.device_ids[self.ref_index]

    @property
    def warnings(self) -> list[str]:
        return list(self.info.get("warnings", []))

    def to_json(self) -> dict:
        return {
            "device_ids": list(self.device_ids), "ref_device": self.ref_device, "rms_px": float(self.rms_px),
            "init_rms_px": float(self.init_rms_px),
            "per_camera_rms_px": {k: float(v) for k, v in self.per_camera_rms_px.items()},
            "per_camera_obs": {k: int(v) for k, v in self.per_camera_obs.items()},
            "per_camera_views": {k: [int(a), int(b)] for k, (a, b) in self.info.get("per_camera_views", {}).items()},
            "groups_used": len(self.groups_used), "groups_rejected": len(self.groups_rejected),
            "outliers": int(self.outliers), "pair_counts": self.pair_counts.astype(int).tolist(),
            "cameras_reinitialised": list(self.info.get("cameras_reinitialised", [])),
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


def _spanning_tree(rel: dict, count: np.ndarray, ref: int, labels: Sequence[str] | None = None,
                   filtered: bool = False) -> list[np.ndarray]:
    C = count.shape[0]
    W = np.where(count > 0, 1.0 / np.maximum(count, 1e-9), 0.0)
    mst = minimum_spanning_tree(csr_matrix(W))
    mst = mst + mst.T
    order, pred = breadth_first_order(mst, ref, directed=False, return_predecessors=True)
    if len(order) < C:
        missing = sorted(set(range(C)) - set(order.tolist()))
        names = ", ".join(str(c) if labels is None else labels[c] for c in missing)
        raise ExtrinsicsError(f"camera graph not connected: cameras {names} share no board views with the reference "
                              "camera, directly or through other cameras"
                              + (" (once views that disagree with their group are left out)" if filtered else ""))
    T = [None] * C
    T[ref] = np.eye(4)
    for c in order[1:]:
        p = pred[c]
        T[c] = rel[(p, c)] @ T[p]              # T_c_ref = T_c_p * T_p_ref
    return T


def _global_average(T_init: list[np.ndarray], rel: dict, count: np.ndarray, ref: int, iters: int = 10,
                    rot_delta_deg: float = 2.0, trans_delta_m: float = 0.05) -> list[np.ndarray]:
    """Refine spanning-tree poses over all edges: IRLS chordal rotation averaging, then robust
    linear least squares for translations (``t_c = R_cp t_p + t_cp`` per edge, ``t_ref = 0``).

    Both start from the tree poses ``T_init`` and weight each edge by its inlier count times the
    Cauchy weight ``1 / (1 + (residual / delta)^2)`` of its disagreement with the current estimate,
    so an edge that contradicts the well-supported edges (e.g. a pair whose only shared groups are
    mis-grouped frames of different boards) gets almost no weight from the first iteration on.
    The averaged poses are returned only if their robust cost over all edges (count-weighted
    Cauchy losses of the rotation and translation residuals) is below that of the tree poses."""
    C = len(T_init)
    edges = [(p, c) for (p, c) in rel if count[p, c] > 0]
    if len(edges) <= 2 * (C - 1):                 # a tree (each edge appears twice): nothing to average
        return T_init
    w = np.array([count[p, c] for (p, c) in edges], dtype=np.float64)

    def cauchy_w(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.square(x))

    def cost(Ts: list[np.ndarray]) -> float:
        s = 0.0
        for e, (p, c) in enumerate(edges):
            T_pred = rel[(p, c)] @ Ts[p]
            a = rot_angle_deg(Ts[c][:3, :3], T_pred[:3, :3]) / rot_delta_deg
            d = float(np.linalg.norm(Ts[c][:3, 3] - T_pred[:3, 3])) / trans_delta_m
            s += w[e] * (math.log1p(a * a) + math.log1p(d * d))
        return s

    R = [T[:3, :3].copy() for T in T_init]
    for _ in range(iters):
        for c in range(C):
            if c == ref:
                continue
            M = np.zeros((3, 3))
            for e, (p, cc) in enumerate(edges):
                if cc != c:
                    continue
                Rc_p = rel[(p, c)][:3, :3] @ R[p]
                M += w[e] * cauchy_w(rot_angle_deg(R[c], Rc_p) / rot_delta_deg) * Rc_p
            if np.any(M):
                R[c] = project_to_so3(M)
    # Translations: unknowns t_c for c != ref; the first robust weights come from the tree poses.
    idx = {c: k for k, c in enumerate([c for c in range(C) if c != ref])}
    t = np.array([np.asarray(T, np.float64)[:3, 3] for T in T_init])
    for _ in range(5):
        res = np.array([np.linalg.norm(t[c] - rel[(p, c)][:3, :3] @ t[p] - rel[(p, c)][:3, 3]) for (p, c) in edges])
        robust = cauchy_w(res / trans_delta_m)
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
        t = np.zeros((C, 3))
        for c, k in idx.items():
            t[c] = sol[3 * k:3 * k + 3]
    out = [np.eye(4) if c == ref else make_T(R[c], t[c]) for c in range(C)]
    return out if cost(out) <= cost(T_init) else T_init


# =============================================================================== view consistency
def _ref_board_candidates(p: BoardPose, T_ref_cam: np.ndarray) -> list[np.ndarray]:
    """Board pose(s) ``T_ref_board`` of one view: the PnP solution and, for an ambiguous view, the
    other IPPE solution."""
    out = [T_ref_cam @ p.T]
    if p.ambiguous and p.alt_T is not None:
        out.append(T_ref_cam @ p.alt_T)
    return out


def _agreement(views: Sequence[tuple[BoardPose, np.ndarray]], rot_tol_deg: float, trans_tol_m: float,
               trans_tol_rel: float) -> np.ndarray:
    """``(n, n)`` bool: which views ``[(pose, T_ref_cam), ...]`` of one group put the board at the
    same pose in the reference frame (any IPPE solution; see :data:`CONSISTENCY_ROT_DEG`)."""
    n = len(views)
    cand = [_ref_board_candidates(p, Tr) for p, Tr in views]
    dist = [float(np.linalg.norm(p.T[:3, 3])) for p, _ in views]
    A = np.eye(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            tol = trans_tol_m + trans_tol_rel * max(dist[i], dist[j])
            A[i, j] = A[j, i] = any(rot_angle_deg(a[:3, :3], b[:3, :3]) < rot_tol_deg
                                    and float(np.linalg.norm(a[:3, 3] - b[:3, 3])) < tol
                                    for a in cand[i] for b in cand[j])
    return A


def _consensus(A: np.ndarray) -> list[int]:
    """The largest set of mutually agreeing views (greedy cliques of the agreement matrix ``A``
    from every seed). ``[]`` when no two views agree, or when another set of that size shares no
    view with it (two consistent stories: it is unknown which one shows the board)."""
    n = A.shape[0]
    deg = A.sum(axis=1)
    cliques: list[list[int]] = []
    for s in sorted(range(n), key=lambda i: -deg[i]):
        members = [s]
        for j in sorted(np.flatnonzero(A[s]).tolist(), key=lambda j: -deg[j]):
            if j != s and all(A[j, m] for m in members):
                members.append(j)
        cliques.append(sorted(members))
    best = max(cliques, key=len)
    if len(best) < 2 or any(len(q) == len(best) and not set(q) & set(best) for q in cliques):
        return []
    return best


def _consistent_views(poses: list[list[BoardPose | None]], T_c_ref: Sequence[np.ndarray],
                      tol: tuple[float, float, float]) -> np.ndarray:
    """``(C, F)`` bool: the views that belong to their group's consensus (:func:`_consensus`)
    given the camera poses ``T_c_ref``. Views of groups seen by one camera are ``False``."""
    C, F = len(poses), len(poses[0]) if poses else 0
    keep = np.zeros((C, F), dtype=bool)
    T_rc = [inv_T(T) for T in T_c_ref]
    for f in range(F):
        cams = [c for c in range(C) if poses[c][f] is not None]
        if len(cams) < 2:
            continue
        for i in _consensus(_agreement([(poses[c][f], T_rc[c]) for c in cams], *tol)):
            keep[cams[i], f] = True
    return keep


def _resect(c: int, poses: list[list[BoardPose | None]], T_c_ref: Sequence[np.ndarray],
            tol: tuple[float, float, float]) -> np.ndarray | None:
    """Pose ``T_c_ref`` of camera ``c`` from its board views and the board poses the *other*
    cameras (poses fixed) see in the same groups: robust mean of ``T_c_board * inv(T_ref_board)``
    over the groups (unambiguous views of ``c`` first; the board pose of a group from the
    consensus of the other cameras' views). ``None`` without such groups."""
    C, F = len(poses), len(poses[0]) if poses else 0
    T_rc = [inv_T(T) for T in T_c_ref]
    firm, loose = [], []
    for f in range(F):
        p = poses[c][f]
        if p is None:
            continue
        views = [(poses[o][f], T_rc[o]) for o in range(C) if o != c and poses[o][f] is not None]
        if not views:
            continue
        if len(views) > 1:
            sel = _consensus(_agreement(views, *tol))
            if not sel:
                continue
            views = [views[i] for i in sel]
        T_rb = _init_board_pose(views)
        if p.ambiguous:
            loose += [T @ inv_T(T_rb) for T in (p.T, p.alt_T) if T is not None]
        else:
            firm.append(p.T @ inv_T(T_rb))
    cands = firm if len(firm) >= 2 or not loose else firm + loose
    if not cands:
        return None
    return robust_mean_T(cands)[0]


def _no_consistent_views_message(lost: Sequence[int], multi: np.ndarray, labels: Sequence[str],
                                 tol: tuple[float, float, float]) -> str:
    """Error text for cameras none of whose views agrees with another camera's: the camera that
    disagrees with the most other cameras is named as the likely culprit; cameras that shared
    board poses only with lost cameras are mentioned as following from it."""
    partners = {c: [o for o in range(multi.shape[0]) if o != c and (multi[c] & multi[o]).any()] for c in lost}
    culprit = max(lost, key=lambda c: (len(partners[c]), int(multi[c].sum())))
    msg = (f"camera {labels[culprit]}: none of its {int(multi[culprit].sum())} board views in synchronised groups "
           f"agrees with the board pose seen by {', '.join(labels[o] for o in partners[culprit])} in the same group "
           f"(they differ by more than {tol[0]:.0f} deg or {100 * tol[1]:.0f} cm + {100 * tol[2]:.0f} % of the "
           f"distance) - likely causes: {_CAUSES}. To fix: {_ACTION}")
    others = [c for c in lost if c != culprit]
    if others:
        msg += ("; without its views " + " and ".join(f"camera {labels[c]}" for c in others)
                + " cannot be placed either (no consistent view shared with another camera)")
    return msg


def _initial_poses(poses: list[list[BoardPose | None]], ref: int, tol: tuple[float, float, float],
                   labels: Sequence[str], max_rounds: int = 4
                   ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[int]]:
    """Initial camera poses from the consistent views: pairwise poses -> spanning tree -> averaging
    -> view consistency (with resection of cameras that agree with fewer than half of their
    groups), repeated without the inconsistent views until the kept set is stable.

    Returns ``(T_c_ref, pair_counts, keep (C, F), resected cameras)``. Raises
    :class:`ExtrinsicsError` naming a camera none of whose views agrees with another camera."""
    C, F = len(poses), len(poses[0]) if poses else 0
    has = np.array([[poses[c][f] is not None for f in range(F)] for c in range(C)], dtype=bool).reshape(C, F)
    multi = has & (has.sum(axis=0) >= 2)[None, :]          # views in groups with another camera
    active, keep_prev, resected = poses, None, []
    for rnd in range(max_rounds):
        rel, count = _pairwise(active)
        T = _global_average(_spanning_tree(rel, count, ref, labels, filtered=rnd > 0), rel, count, ref)
        keep = _consistent_views(poses, T, tol)
        for c in range(C):
            n_c = int(multi[c].sum())
            if c == ref or n_c == 0 or keep[c].sum() >= 0.5 * n_c:
                continue
            # Most views of c disagree: its initial pose may come from a pair supported only by
            # mis-grouped views. Place it from its own views against the other cameras' boards.
            T_alt = _resect(c, poses, T, tol)
            if T_alt is None:
                continue
            T2 = list(T)
            T2[c] = T_alt
            keep2 = _consistent_views(poses, T2, tol)
            # one view always fits a pose resected from it: adopt only a pose that two views confirm
            if keep2.sum() > keep.sum() and keep2[c].sum() >= min(2, n_c):
                T, keep = T2, keep2
                if c not in resected:
                    resected.append(c)
        lost = [c for c in range(C) if multi[c].any() and not keep[c].any()]
        if lost:
            raise ExtrinsicsError(_no_consistent_views_message(lost, multi, labels, tol))
        if keep_prev is not None and np.array_equal(keep, keep_prev):
            break
        keep_prev = keep
        active = [[poses[c][f] if keep[c, f] else None for f in range(F)] for c in range(C)]
    return T, count, keep, resected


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


# =============================================================================== outlier rejection
@dataclass
class _Selection:
    """Observations kept after a bundle-adjustment pass (see :func:`_select_observations`)."""

    obs: list[list[BoardDetection | None]]
    views: np.ndarray                  # (C,) views per camera in the pass
    kept: np.ndarray                   # (C,) views per camera kept
    view_rms: dict[tuple[int, int], float]
    corner_thr: np.ndarray             # (C,) px
    view_thr: np.ndarray               # (C,) px
    corners_out: int
    groups_rejected: list[int]


def _select_observations(obs: list[list[BoardDetection | None]], info: dict, frames: Sequence[int],
                         k_sigma: float, floor_px: float, view_factor: float, view_floor_px: float,
                         cap: float = 3.0) -> _Selection:
    """Corner and view outliers of a bundle-adjustment pass, judged per camera.

    Corner threshold of camera ``c``: ``max(floor_px, k_sigma * 1.4826 * m_c)`` with ``m_c`` the
    median ``|r|`` of its own corners, capped at ``cap`` times the median over all corners. View
    threshold: ``max(view_floor_px, view_factor * v_c)`` with ``v_c`` the median RMS of its own
    views (over their inlier corners; a board that moved or a mis-synchronised frame makes all
    corners of a view wrong), capped likewise. Per-camera thresholds keep a camera with larger
    residuals (farther board, coarser image) from being judged against a residual distribution
    dominated by the other cameras; the cap keeps a camera whose views do not fit at all (wrong
    pose or intrinsics) from passing on its own terms. A view keeps its inlier corners if it has
    at least 4; a group needs views of at least two cameras."""
    C = len(obs)
    r = info["r"]
    rn = np.linalg.norm(r, axis=1)
    cam = info["cam"]
    med_all = float(np.median(rn)) if rn.size else 0.0
    thr = np.full(C, float(floor_px))
    for c in range(C):
        m = cam == c
        if m.any():
            thr[c] = max(floor_px, k_sigma * 1.4826 * min(float(np.median(rn[m])), cap * med_all))
    # The rows of a view are contiguous, cameras outer and frames inner (see _collect).
    spans: dict[tuple[int, int], slice] = {}
    k = 0
    for c in range(C):
        for f in frames:
            o = obs[c][f]
            if o is None or len(o) == 0:
                continue
            spans[(c, f)] = slice(k, k + len(o))
            k += len(o)
    view_rms, good = {}, {}
    for (c, f), sl in spans.items():
        g = rn[sl] < thr[c]
        good[(c, f)] = g
        view_rms[(c, f)] = _rms(r[sl][g]) if g.sum() >= 4 else _rms(r[sl])
    vmed_all = float(np.median(list(view_rms.values()))) if view_rms else 0.0
    vthr = np.full(C, float(view_floor_px))
    for c in range(C):
        vals = [v for (cc, _), v in view_rms.items() if cc == c]
        if vals:
            vthr[c] = max(view_floor_px, view_factor * min(float(np.median(vals)), cap * vmed_all))
    F = len(obs[0]) if obs else 0
    out: list[list[BoardDetection | None]] = [[None] * F for _ in range(C)]
    n_out = 0
    for (c, f), g in good.items():
        n_out += int((~g).sum())
        if view_rms[(c, f)] > vthr[c] or g.sum() < 4:
            continue
        o = obs[c][f]
        out[c][f] = o if g.all() else o.subset(g)
    rejected = []
    for f in frames:
        if sum(out[c][f] is not None for c in range(C)) < 2:
            for c in range(C):
                out[c][f] = None
            rejected.append(f)
    views = np.array([sum(obs[c][f] is not None for f in frames) for c in range(C)])
    kept = np.array([sum(out[c][f] is not None for f in frames) for c in range(C)])
    return _Selection(out, views, kept, view_rms, thr, vthr, n_out, rejected)


def _min_keep(n_views: int, fraction: float) -> int:
    """Fewest views a camera with ``n_views`` views must keep after outlier rejection before it is
    considered to have lost (nearly) all of them."""
    return min(n_views, max(1, math.ceil(fraction * n_views)))


# =============================================================================== main entry
def calibrate_extrinsics(groups: Sequence[SyncGroup | Mapping[str, BoardDetection]],
                         intrinsics: Mapping[str, tuple[np.ndarray, np.ndarray]],
                         device_ids: Sequence[str] | None = None, ref: str | int | None = None,
                         min_corners: int = 6, max_pnp_rms_px: float = 2.0, refine_intrinsics: bool = False,
                         loss: str = "huber", f_scale_px: float = 1.0, max_nfev: int = 200,
                         reject_k_sigma: float = 3.0, reject_floor_px: float = 2.0,
                         group_reject_factor: float = 4.0, group_reject_floor_px: float = 3.0,
                         consistency_rot_deg: float = CONSISTENCY_ROT_DEG,
                         consistency_trans_m: float = CONSISTENCY_TRANS_M,
                         consistency_trans_rel: float = CONSISTENCY_TRANS_REL,
                         min_keep_fraction: float = 0.25, warn_keep_fraction: float = 0.5,
                         names: Mapping[str, str] | None = None) -> ExtrinsicsResult:
    """Calibrate camera poses from synchronised board groups (see the module docstring).

    ``groups``: :class:`SyncGroup` or plain ``{device_id: BoardDetection}`` mappings.
    ``intrinsics``: ``{device_id: (K, dist)}`` for every device. ``device_ids`` fixes the camera
    order (default: order of first appearance); ``ref`` (id or index, default the first camera) is
    the gauge camera (identity pose). ``consistency_*``: tolerances of the view consistency test;
    ``min_keep_fraction``: a camera keeping fewer of its views after outlier rejection is
    re-initialised and the first pass repeated; one that then keeps none is an error, one that
    keeps fewer than ``warn_keep_fraction`` gets a warning (``info["warnings"]``). ``names``: phone
    names for messages.

    Raises :class:`ExtrinsicsError` with a message naming the camera when a camera cannot be
    placed (no usable views, no view consistent with another camera, disconnected camera graph).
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
    labels = [d if not names or not names.get(d) or names[d] == d else f"{names[d]} ({d})" for d in device_ids]
    ref_i = 0 if ref is None else (device_ids.index(ref) if isinstance(ref, str) else int(ref))
    K = [np.asarray(intrinsics[d][0], np.float64).reshape(3, 3) for d in device_ids]
    D = [np.asarray(intrinsics[d][1], np.float64).reshape(-1)[:5] for d in device_ids]
    tol = (float(consistency_rot_deg), float(consistency_trans_m), float(consistency_trans_rel))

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
        raise ExtrinsicsError("no usable board views for " + ", ".join(lbl for lbl, n in zip(labels, n_views) if n == 0))

    # Initial poses from the views that agree with their groups; the others are left out.
    T_c_ref, count, keep, resected = _initial_poses(poses, ref_i, tol, labels)
    multi = [sum(poses[c][f] is not None for c in range(C)) >= 2 for f in range(F)]
    inconsistent = np.zeros(C, dtype=int)
    groups_rejected: list[int] = []
    for f in range(F):
        if multi[f] and keep[:, f].sum() < 2:
            groups_rejected.append(f)
        for c in range(C):
            if poses[c][f] is not None and not keep[c, f]:
                inconsistent[c] += int(multi[f])
                obs[c][f] = poses[c][f] = None

    T_ref_b: dict[int, np.ndarray] = {}
    for f in range(F):
        cands = [(poses[c][f], inv_T(T_c_ref[c])) for c in range(C) if poses[c][f] is not None]
        if len(cands) >= 2:
            T_ref_b[f] = _init_board_pose(cands)
    if not T_ref_b:
        raise ExtrinsicsError("no board pose was seen by two cameras")

    # Pass 1: robust BA on the consistent views. If a camera would lose (nearly) all of its views
    # to the outlier tests, its pose is probably in a wrong minimum: re-initialise it by resection
    # from its views and repeat the pass once.
    reinit: list[int] = []
    nfev = 0
    for attempt in range(2):
        T_c, T_b, info1 = _bundle_adjust(obs, K, D, T_c_ref, T_ref_b, ref_i, loss, f_scale_px, refine_intrinsics,
                                         max_nfev)
        nfev += info1["nfev"]
        if attempt == 0:
            init_rms = _rms(info1["r0"])
        sel = _select_observations(obs, info1, sorted(T_b), reject_k_sigma, reject_floor_px, group_reject_factor,
                                   group_reject_floor_px)
        weak = [c for c in range(C) if sel.views[c] and sel.kept[c] < _min_keep(int(sel.views[c]), min_keep_fraction)]
        if not weak or attempt == 1:
            break
        T_new = list(T_c)
        for c in weak:
            if c == ref_i:
                continue
            T_alt = _resect(c, poses, T_c, tol)
            if T_alt is not None:
                T_new[c] = T_alt
                reinit.append(c)
        if not reinit:
            break
        T_c_ref = T_new
        T_ref_b = {f: _init_board_pose([(poses[c][f], inv_T(T_c_ref[c])) for c in range(C) if poses[c][f] is not None])
                   for f in T_ref_b}

    warnings = []
    for c in range(C):
        if not sel.views[c] or sel.kept[c] >= _min_keep(int(sel.views[c]), warn_keep_fraction):
            continue
        mine = [v for (cc, _), v in sel.view_rms.items() if cc == c]
        others = [v for (cc, _), v in sel.view_rms.items() if cc != c]
        detail = (f"median view RMS {float(np.median(mine)):.1f} px against a {sel.view_thr[c]:.1f} px threshold, "
                  f"the other cameras {float(np.median(others)) if others else 0.0:.1f} px"
                  + ("; re-initialising its pose from its own views did not help" if c in reinit else ""))
        if sel.kept[c] == 0:
            raise ExtrinsicsError(f"camera {labels[c]}: none of its {int(sel.views[c])} board views fits the solution "
                                  f"({detail}) - likely causes: wrong intrinsics of this phone, {_CAUSES}. "
                                  f"To fix: {_ACTION}")
        warnings.append(f"camera {labels[c]}: only {int(sel.kept[c])} of its {int(sel.views[c])} board views fit "
                        f"the solution ({detail})")
    for c in range(C):
        if inconsistent[c]:
            warnings.append(f"camera {labels[c]}: {int(inconsistent[c])} of its {int(inconsistent[c] + keep[c].sum())} "
                            "board views left out: they disagree with the other cameras' views of the same "
                            "synchronised board pose (another board, or a board moving during the upload slot)")
    groups_rejected += [f for f in sel.groups_rejected if f not in groups_rejected]
    if not any(sel.obs[c][f] is not None for c in range(C) for f in T_b):
        raise ExtrinsicsError("all board groups were rejected as outliers")

    # Pass 2 on the inliers.
    T_b2 = {f: T for f, T in T_b.items() if any(sel.obs[c][f] is not None for c in range(C))}
    K2 = info1["K"] if refine_intrinsics else K
    D2 = info1["D"] if refine_intrinsics else D
    T_c, T_b, info2 = _bundle_adjust(sel.obs, K2, D2, T_c, T_b2, ref_i, loss, f_scale_px, refine_intrinsics, max_nfev)
    seen_after = set(info2["cam"].tolist())
    lost = [c for c in range(C) if c not in seen_after]
    if lost:                                       # cannot happen: every camera keeps a view above
        raise ExtrinsicsError(f"camera {labels[lost[0]]}: no observations left after outlier rejection - likely "
                              f"causes: {_CAUSES}. To fix: {_ACTION}")

    r = info2["r"]
    per_rms = {device_ids[c]: _rms(r[info2["cam"] == c]) for c in range(C)}
    per_n = {device_ids[c]: int(np.count_nonzero(info2["cam"] == c)) for c in range(C)}
    per_views = {device_ids[c]: [int(sel.kept[c]), int(n_views[c])] for c in range(C)}
    return ExtrinsicsResult(
        device_ids=device_ids, ref_index=ref_i, T_cam_ref=T_c, K=list(info2["K"]), dist=list(info2["D"]),
        rms_px=_rms(r), per_camera_rms_px=per_rms, per_camera_obs=per_n, board_poses=T_b,
        groups_used=sorted(T_b), groups_rejected=sorted(groups_rejected), pair_counts=count, init_rms_px=init_rms,
        outliers=n_pnp_out + sel.corners_out,
        info={"nfev": nfev + info2["nfev"], "outliers_pnp": n_pnp_out, "outliers_ba": sel.corners_out,
              "n_params": info2["n_params"], "n_obs": info2["n_obs"],
              "corner_threshold_px": float(sel.corner_thr.max()), "group_threshold_px": float(sel.view_thr.max()),
              "corner_threshold_per_camera_px": {device_ids[c]: float(sel.corner_thr[c]) for c in range(C)},
              "view_threshold_per_camera_px": {device_ids[c]: float(sel.view_thr[c]) for c in range(C)},
              "rms_pass1_px": _rms(info1["r"]), "refined_intrinsics": bool(refine_intrinsics),
              "views_inconsistent": int(inconsistent.sum()), "per_camera_views": per_views,
              "cameras_reinitialised": [device_ids[c] for c in sorted(set(resected) | set(reinit))],
              "warnings": warnings},
    )


# =============================================================================== static board (floor)
def _placements(cands: list[tuple[BoardPose, np.ndarray]], rot_deg: float, trans_m: float) -> list[list[int]]:
    """Cluster views of a board lying still (``[(pose, T_ref_cam), ...]``) into placements: views
    whose poses agree within ``rot_deg`` / ``trans_m`` (either IPPE solution of the other view).
    Greedy: the (preferably unambiguous) view that most remaining views agree with seeds the next
    cluster."""
    prim = [Tr @ p.T for p, Tr in cands]
    alt = [Tr @ p.alt_T if p.alt_T is not None else T for (p, Tr), T in zip(cands, prim)]
    R, t = np.asarray([T[:3, :3] for T in prim]), np.asarray([T[:3, 3] for T in prim])
    cos_min = np.cos(np.radians(rot_deg))

    def close(Rb: np.ndarray, tb: np.ndarray) -> np.ndarray:
        cos = (np.einsum("iab,jab->ij", R, Rb) - 1.0) / 2.0
        return (cos >= cos_min) & (np.linalg.norm(t[:, None] - tb[None], axis=2) < trans_m)

    agree = close(R, t) | close(np.asarray([T[:3, :3] for T in alt]), np.asarray([T[:3, 3] for T in alt]))
    firm = np.array([not p.ambiguous for p, _ in cands])
    left = np.ones(len(cands), dtype=bool)
    clusters = []
    while left.any():
        seeds = np.flatnonzero(left & firm) if (left & firm).any() else np.flatnonzero(left)
        s = seeds[int(np.argmax(agree[seeds][:, left].sum(axis=1)))]
        members = np.flatnonzero(left & agree[s])
        clusters.append(members.tolist())
        left[members] = False
    return clusters


def estimate_static_board_pose(observations: Sequence[tuple[int, BoardDetection]], K: Sequence[np.ndarray],
                               D: Sequence[np.ndarray], T_cam_ref: Sequence[np.ndarray], min_corners: int = 6,
                               max_pnp_rms_px: float = 2.0, f_scale_px: float = 1.0,
                               times: Sequence[int] | None = None, min_rest_ns: int = 500_000_000
                               ) -> tuple[np.ndarray, dict]:
    """Pose ``T_ref_board`` of a board that did not move, from any number of detections per camera
    (``observations = [(camera_index, detection), ...]``) with fixed, calibrated cameras.

    With ``times`` (hub capture time per observation) the views are first clustered into board
    placements (poses within 5 deg / 10 cm) and only the most recent placement is used: the largest
    cluster, or a later one with at least 3 views over ``min_rest_ns`` (a board laid down again
    elsewhere, as opposed to views of the board being carried).
    Initialisation: robust mean of the per-view PnP poses mapped to the reference frame (views that
    disagree, e.g. because the board was moved, are dropped). Refinement: Huber least squares of
    the 6 board-pose parameters over the reprojection errors of all consistent views.
    Returns ``(T_ref_board, info)`` with per-camera RMS, the number of views used and the number of
    ``placements`` seen.
    """
    cands, views, when = [], [], []
    for k, (c, det) in enumerate(observations):
        if det is None or len(det) < min_corners:
            continue
        p = solve_board_pose(det, K[c], D[c], min_corners=min_corners)
        if p is None or p.rms_px > max_pnp_rms_px:
            continue
        cands.append((p, inv_T(T_cam_ref[c])))
        views.append((c, det if p.inliers is None else det.subset(p.inliers)))
        when.append(0 if times is None else int(times[k]))
    if not cands:
        raise ExtrinsicsError("the board was not detected by any calibrated camera")
    n_views, n_places = len(views), 1
    if times is not None and len(cands) > 1:
        clusters = _placements(cands, 5.0, 0.10)
        largest = max(clusters, key=len)
        places = [m for m in clusters if m is largest
                  or (len(m) >= 3 and max(when[i] for i in m) - min(when[i] for i in m) >= min_rest_ns)]
        latest = max(places, key=lambda m: max(when[i] for i in m))
        cands, views = [cands[i] for i in latest], [views[i] for i in latest]
        n_places = len(places)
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
    return T, {"rms_px": _rms(r), "per_camera_rms_px": per_cam, "views_used": len(keep), "views_total": n_views,
               "placements": n_places, "cameras": sorted({int(c) for c, _ in keep})}
