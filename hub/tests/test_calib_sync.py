"""Grouping calibration uploads into synchronised board views (SPEC 9 step 2).

* Slot-synchronised uploads (``X-KF-Slot``: one upload per 250 ms hub-time slot, the frame
  nearest the slot time) of a board held by hand: every hold yields groups and the camera poses
  stay accurate whatever the hand tremor (a still-board test between unsynchronised uploads
  found almost no groups at a few mm of sway).
* The slot rules, the 15 ms / still-board fallbacks and how they interact.
* ``group_synchronised`` returns exactly the groups of the original window-scan algorithm (kept
  here as the reference) and stays fast when the board rests for minutes.
"""

from __future__ import annotations

import bisect
import math
import time

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation, Slerp

from kifive_hub.calibration import synth as S
from kifive_hub.calibration.detect import BoardDetection, board_object_points
from kifive_hub.calibration.extrinsics import (
    GROUP_TOLERANCE_NS,
    SyncGroup,
    _still_intervals,
    calibrate_extrinsics,
    group_synchronised,
)
from kifive_hub.calibration.geometry import make_T, rot_angle_deg
from kifive_hub.calibration.store import BoardConfig

CFG = BoardConfig()
SLOT_S = 0.25
T0_NS = 1_000_000_000_000


# ----------------------------------------------------------------------------------- hand-held capture
def _hand_held_capture(cams, seed: int, n_stations: int = 15, hold_s: float = 1.2, move_s: float = 1.0,
                       tremor_mm: float = 1.5, tremor_deg: float = 0.2) -> dict:
    """Slot-synchronised calibration uploads of a board held by hand at ``n_stations`` places in
    turn (``hold_s`` each, swept to the next place in ``move_s``).

    Hand motion: Ornstein-Uhlenbeck sway (``tremor_mm`` / ``tremor_deg`` standard deviation,
    tau 0.4 s) plus a 9 Hz tremor of 0.3 mm. Each phone runs at 30 or 60 fps with its own frame
    phase, estimates hub time with an error of up to 4 ms, and uploads the first frame of each
    250 ms hub-time slot whose effective time lies within half a frame period of the slot time
    (skipping slots while its uploader is busy and 5 % at random). The hub knows the capture times
    to 0.3 ms. Corners: projection + 0.1 px noise.
    """
    rng = np.random.default_rng(seed)
    stations = S.room_board_poses(CFG, cams, n=n_stations, seed=seed + 5)
    dt = 1e-3
    total = n_stations * (hold_s + move_s)
    ts = np.arange(0.0, total + 1.0, dt)
    a = math.exp(-dt / 0.4)

    def ou(sigma: float) -> np.ndarray:
        return lfilter([1.0], [1.0, -a], rng.normal(0.0, sigma * math.sqrt(1 - a * a), (len(ts), 3)), axis=0)

    sway = ou(tremor_mm / 1000.0) + 0.0003 * np.sin(2 * np.pi * 9 * ts)[:, None] * rng.standard_normal(3)
    turn = ou(math.radians(tremor_deg))

    def board_at(t: float) -> np.ndarray:
        k = min(int(t // (hold_s + move_s)), n_stations - 1)
        u = t - k * (hold_s + move_s)
        T = stations[k][0].copy()
        if u > hold_s and k < n_stations - 1:
            T1 = stations[k + 1][0]
            s = 0.5 - 0.5 * math.cos(math.pi * (u - hold_s) / move_s)
            R = Slerp([0, 1], Rotation.from_matrix(np.stack([T[:3, :3], T1[:3, :3]])))([s]).as_matrix()[0]
            T = make_T(R, (1 - s) * T[:3, 3] + s * T1[:3, 3])
        i = min(int(t / dt), len(ts) - 1)
        T[:3, :3] = Rotation.from_rotvec(turn[i]).as_matrix() @ T[:3, :3]
        T[:3, 3] += sway[i]
        return T

    frames = {c.device_id: [] for c in cams}
    for c in cams:
        period = 1.0 / rng.choice([30.0, 60.0])
        t_frame = rng.uniform(0.0, period)
        clock_err = rng.uniform(-0.004, 0.004)
        last_slot, busy_until = None, -1.0
        while t_frame < total:
            t_eff = t_frame + 0.004                                     # start + exposure/2 + skew/2
            est = t_eff + clock_err                                     # the phone's idea of hub time
            k = math.floor(est / SLOT_S + 0.5)
            if k != last_slot and abs(est - k * SLOT_S) <= period / 2:
                last_slot = k
                if t_frame >= busy_until and rng.random() > 0.05:
                    busy_until = t_frame + rng.uniform(0.08, 0.2)       # JPEG encode + HTTP upload
                    T_cb = make_T(c.R, c.t) @ board_at(t_eff)
                    ids, uv, obj = S.board_corners_px(CFG, c.K, c.dist, T_cb[:3, :3], T_cb[:3, 3], c.image_size, 8.0)
                    q = S.board_view_quality(CFG, c, T_cb)
                    if q.printed_side and q.angle_deg < 65 and q.min_px_per_square >= 18 and len(ids) >= 6:
                        det = BoardDetection(ids.astype(np.int32), uv + rng.normal(0, 0.1, uv.shape), obj, c.image_size)
                        frames[c.device_id].append((T0_NS + int(t_eff * 1e9 + rng.normal(0, 3e5)), det, k))
            t_frame += period + rng.normal(0, 2e-5)
    return frames


def _pose_errors(cams, ext) -> np.ndarray:
    """(camera centre error m, rotation error deg) per camera, in the ground-truth world."""
    T_ref_w = make_T(cams[ext.ref_index].R, cams[ext.ref_index].t)
    out = []
    for i, c in enumerate(cams):
        T_cw = ext.T_cam_ref[i] @ T_ref_w
        out.append((np.linalg.norm(-T_cw[:3, :3].T @ T_cw[:3, 3] - c.center_w), rot_angle_deg(T_cw[:3, :3], c.R)))
    return np.array(out)


@pytest.mark.parametrize("tremor_mm, tremor_deg, max_err_m", [(1.5, 0.2, 0.005), (4.0, 0.6, 0.007)])
def test_slot_uploads_group_every_hold_of_a_hand_held_board(tremor_mm, tremor_deg, max_err_m):
    cams = S.make_rig(4, seed=7)
    n_st, hold_s, move_s = 15, 1.2, 1.0
    frames = _hand_held_capture(cams, seed=1, n_stations=n_st, hold_s=hold_s, move_s=move_s,
                                tremor_mm=tremor_mm, tremor_deg=tremor_deg)
    groups = group_synchronised(frames)
    assert groups and all(g.slot is not None and not g.static for g in groups)
    assert all(g.max_dt_ns <= 40_000_000 for g in groups)
    # every hold yields groups (about hold_s / 250 ms each), whatever the sway
    per_hold = np.bincount([int((g.t_ns - T0_NS) / 1e9 // (hold_s + move_s)) for g in groups], minlength=n_st)
    assert len(groups) >= 4 * n_st and np.count_nonzero(per_hold >= 2) >= 0.9 * n_st, per_hold
    ids = [c.device_id for c in cams]
    ext = calibrate_extrinsics(groups, {c.device_id: (c.K, c.dist) for c in cams}, device_ids=ids)
    err = _pose_errors(cams, ext)
    assert err[:, 0].max() < max_err_m and err[:, 1].max() < 0.1, err
    assert ext.rms_px < 0.3


# ----------------------------------------------------------------------------------- slot rules
def _det(shift=(0.0, 0.0), n: int = 24) -> BoardDetection:
    obj = board_object_points(CFG)[:n]
    return BoardDetection(np.arange(n, dtype=np.int32), obj[:, :2] * 1000 + 100 + np.asarray(shift), obj, (1280, 720))


def test_slot_grouping_rules():
    ms = 1_000_000
    # same slot, capture times within 40 ms (c is 30 ms after a: beyond the 15 ms tolerance)
    groups = group_synchronised({"a": [(1000 * ms, _det(), 4)], "b": [(1012 * ms, _det(), 4)],
                                 "c": [(1030 * ms, _det(), 4)]})
    assert [(g.slot, sorted(g.dets), g.max_dt_ns, g.static) for g in groups] == [(4, ["a", "b", "c"], 30 * ms, False)]
    # same slot 45 ms apart, or a far-off time with the same slot number: no group
    assert group_synchronised({"a": [(1000 * ms, _det(), 5)], "b": [(1045 * ms, _det(), 5)]}) == []
    assert group_synchronised({"a": [(0, _det(), 7)], "b": [(500 * ms, _det(), 7)]}) == []
    # the largest set of phones within 40 ms wins
    groups = group_synchronised({"a": [(1000 * ms, _det(), 8)], "b": [(1035 * ms, _det(), 8)],
                                 "c": [(1060 * ms, _det(), 8)], "d": [(1070 * ms, _det(), 8)]})
    assert [sorted(g.dets) for g in groups] == [["b", "c", "d"]]
    # board swept through a's view (120 px/s): 5 ms from the group's median time is 0.6 px of
    # motion, so a is left out, and the 15 ms fallback does not pair the same frames again
    a = [(750 * ms, _det((-30, 0))), (1000 * ms, _det(), 6), (1250 * ms, _det((30, 0)))]
    b = [(1010 * ms, _det(), 6)]
    assert group_synchronised({"a": a, "b": b}) == []
    assert [g.slot for g in group_synchronised({"a": a, "b": b}, slot_motion_px=1.0)] == [6]
    # uploads without a slot still use the 15 ms fallback, also next to slot frames
    groups = group_synchronised({"a": [(1000 * ms, _det(), 5)], "b": [(1045 * ms, _det(), 5)],
                                 "d": [(1005 * ms, _det())]})
    assert [(g.slot, sorted(g.dets)) for g in groups] == [(None, ["a", "d"])]


# ----------------------------------------------------------------------------------- reference + speed
def _reference_groups(frames, tolerance_ns=GROUP_TOLERANCE_NS, use_still=True, still_px=0.6,
                      max_still_gap_ns=600_000_000, min_cams=2) -> list[SyncGroup]:
    """The original grouping (every anchor scans a window padded by the longest still interval)."""
    devs = [d for d in frames if len(frames[d]) > 0]
    per = {d: sorted(frames[d], key=lambda x: x[0]) for d in devs}
    times = {d: [t for t, _ in per[d]] for d in devs}
    still = {d: (_still_intervals(per[d], still_px, max_still_gap_ns) if use_still else [(t, t) for t in times[d]])
             for d in devs}
    max_len = {d: max([hi - lo for lo, hi in still[d]] + [0]) for d in devs}
    used = {d: np.zeros(len(per[d]), dtype=bool) for d in devs}
    order = sorted(((t, d, i) for d in devs for i, t in enumerate(times[d])), key=lambda x: (x[0], x[1]))
    groups = []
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
            best, best_dt, best_static = None, None, False
            for k in range(bisect.bisect_left(times[d], t_a - span), bisect.bisect_right(times[d], t_a + span)):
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


def _key(groups):
    return [(g.t_ns, sorted((d, id(x)) for d, x in g.dets.items()), g.static, g.max_dt_ns) for g in groups]


def test_grouping_matches_reference_on_random_uploads():
    for seed in range(120):
        rng = np.random.default_rng(seed)
        frames = {}
        for d in range(int(rng.integers(2, 6))):
            t, pos, lst = int(rng.integers(0, 300_000_000)), 0.0, []
            for _ in range(int(rng.integers(1, 50))):
                t += int(rng.choice([rng.integers(1, 30_000_000), rng.integers(100_000_000, 400_000_000),
                                     rng.integers(500_000_000, 900_000_000)]))
                pos += float(rng.choice([0.0, rng.normal(0, 0.3), rng.normal(0, 5)], p=[0.4, 0.4, 0.2]))
                lst.append((t, _det((pos, 0.5 * pos))))
            frames[f"d{d}"] = lst
        tol = int(rng.choice([5_000_000, 15_000_000, 40_000_000]))
        use_still = bool(rng.random() < 0.8)
        assert _key(group_synchronised(frames, tol, use_still=use_still)) == \
            _key(_reference_groups(frames, tol, use_still=use_still)), seed


def test_grouping_stays_fast_when_the_board_rests():
    """4 phones, 120 s of a waved board then 60 s with the board resting in view (left on a chair
    while the step is still "extrinsics"): the reference scans almost every frame per anchor."""
    cams = S.make_rig(4, seed=7)
    stations = S.room_board_poses(CFG, cams, n=120, seed=3)
    rng = np.random.default_rng(0)
    frames = {c.device_id: [] for c in cams}
    for c in cams:
        t = rng.uniform(0, 0.25)
        while t < 180.0:
            T_cb = make_T(c.R, c.t) @ stations[int(t / 0.5) % len(stations) if t < 120.0 else 0][0]
            ids, uv, obj = S.board_corners_px(CFG, c.K, c.dist, T_cb[:3, :3], T_cb[:3, 3], c.image_size, 8.0)
            if len(ids) >= 6:
                det = BoardDetection(ids.astype(np.int32), uv + rng.normal(0, 0.05, uv.shape), obj, c.image_size)
                frames[c.device_id].append((int(t * 1e9), det))
            t += 0.2583
    t0 = time.perf_counter()
    ref = _reference_groups(frames)
    t_ref = time.perf_counter() - t0
    cache: dict = {}
    assert _key(group_synchronised(frames, cache=cache)) == _key(ref)
    # what the dashboard recount costs; best of 3, so one GC pause or busy CI core cannot decide it
    t_new = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        again = group_synchronised(frames, cache=cache)
        t_new = min(t_new, time.perf_counter() - t0)
    assert _key(again) == _key(ref)
    assert t_new * 5 < t_ref, (t_new, t_ref)
