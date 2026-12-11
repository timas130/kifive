"""Extrinsics robustness against views that the grouping cannot tell apart (SPEC 9 step 2).

Regression for an intermittent CI failure of ``test_calibration_wizard_via_api``::

    {'ok': False, 'error': "cameras ['5135000000020002'] lost all observations to outlier rejection"}

The simulated operator follows the hub's wizard step by polling it every 0.3 s, so the first
slots of the extrinsics capture still show every phone *its own* close-up intrinsics board (how
many depends on the polling phase and CPU load: 2-6 slots were seen in recorded runs). These
uploads share slots and capture times, so they form synchronised groups of three views of three
different boards. Sim C sees only two room poses (with Sim A), so the bad groups were a large part
of its data: the pair Sim B - Sim C was supported *only* by them (127 deg / 5 m off), the robust
translation averaging (unweighted first iteration) moved Sim C 80 cm, the first bundle adjustment
(Huber: every bad residual still pulls with 1 px) ran into its iteration limit with Sim C 10-14 deg
and 60-90 cm off, and the global corner / group thresholds (set by Sim A and Sim B's residuals)
then removed every view of Sim C. Recorded frame sets of real simulator runs replay the failure
offline. A real-world equivalent: several printed boards in view (e.g. a parallel intrinsics
session), a board moving within a slot, a phone with a wrong clock.

The captures here are projected detections (no rendering) of the integration test's rig.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from kifive_hub.calibration import extrinsics as X
from kifive_hub.calibration import synth as S
from kifive_hub.calibration.detect import BoardDetection
from kifive_hub.calibration.extrinsics import ExtrinsicsError, calibrate_extrinsics, group_synchronised
from kifive_hub.calibration.geometry import inv_T, make_T, rot_angle_deg, to_T
from kifive_hub.calibration.session import CalibrationSession
from kifive_hub.calibration.store import BoardConfig, Calibration
from kifive_hub.sim import make_sim_rig

CFG = BoardConfig()
T0_NS = 1_000_000_000_000
SLOT_NS = 100_000_000                       # calib_interval_ms = 100, as in the integration test
OFFSET_NS = (0, 2_000_000, 9_000_000)       # each phone's capture time relative to the slot time
SLOT0 = 5000                                # first slot of the room poses


def _det(cam, T_cb: np.ndarray, rng: np.random.Generator, noise: float) -> BoardDetection:
    ids, uv, obj = S.board_corners_px(CFG, cam.K, cam.dist, T_cb[:3, :3], T_cb[:3, 3], cam.image_size, 5.0)
    return BoardDetection(ids.astype(np.int32), uv + rng.normal(0, noise, uv.shape), obj, tuple(cam.image_size))


def _wizard_capture(left_over_slots: int, seed: int = 0, noise: float = 0.25):
    """Extrinsics slot uploads of the integration test's wizard run (the 3 portrait phones of
    ``make_sim_rig(seed=2)``, the simulator's room poses): the capture starts with
    ``left_over_slots`` slots in which every phone still sees its own close-up intrinsics board (a
    new pose every 3 slots), then the board is held at 6 room poses for 6 slots each (4 slots to
    carry it on; the capture ends 3 slots into the last hold). Sim C sees only two of the poses.
    The room detections have their own random stream: they are the same whatever the left-over.
    Returns ``(cams, frames for group_synchronised)``."""
    cams = make_sim_rig(3, seed=2)
    room = S.room_board_poses(CFG, cams, n=6, seed=2 + 4242, volume=((-0.9, 0.9), (-0.9, 0.9), (0.6, 1.7)))
    close = [S.intrinsics_board_poses(CFG, c, n=10, seed=200 + k) for k, c in enumerate(cams)]
    rng_room, rng_left = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    frames = {c.device_id: [] for c in cams}
    for s in range(left_over_slots):
        slot = SLOT0 - left_over_slots + s
        for k, c in enumerate(cams):
            frames[c.device_id].append((T0_NS + slot * SLOT_NS + OFFSET_NS[k],
                                        _det(c, close[k][(s // 3) % len(close[k])], rng_left, noise), slot))
    slot = SLOT0
    for i, (T_wb, seen) in enumerate(room):
        for _ in range(3 if i == len(room) - 1 else 6):
            for k in seen:
                c = cams[k]
                frames[c.device_id].append((T0_NS + slot * SLOT_NS + OFFSET_NS[k],
                                            _det(c, make_T(c.R, c.t) @ T_wb, rng_room, noise), slot))
            slot += 1
        slot += 4
    return cams, frames


def _errors(cams, res) -> np.ndarray:
    """(rotation deg, centre m) error per camera relative to the reference camera."""
    T0 = make_T(cams[res.ref_index].R, cams[res.ref_index].t)
    out = []
    for i, c in enumerate(cams):
        T_gt = make_T(c.R, c.t) @ inv_T(T0)
        T = res.T_cam_ref[i]
        out.append((rot_angle_deg(T[:3, :3], T_gt[:3, :3]), np.linalg.norm(inv_T(T)[:3, 3] - inv_T(T_gt)[:3, 3])))
    return np.array(out)


def _solve(cams, frames, **kw):
    return calibrate_extrinsics(group_synchronised(frames), {c.device_id: (c.K, c.dist) for c in cams},
                                device_ids=[c.device_id for c in cams], names={c.device_id: c.name for c in cams}, **kw)


# ----------------------------------------------------------------------------------- the CI failure
@pytest.mark.parametrize("left_over", [3, 8, 12])
def test_boards_left_over_from_the_intrinsics_step_are_left_out(left_over):
    cams, frames = _wizard_capture(left_over, seed=0)
    groups = group_synchronised(frames)
    mixed = [f for f, g in enumerate(groups) if g.slot < SLOT0]
    assert len(mixed) >= left_over // 2                 # the close-up boards do form groups
    res = _solve(cams, frames)                          # was: "cameras [...] lost all observations"
    err = _errors(cams, res)
    assert err[:, 0].max() < 0.3 and err[:, 1].max() < 0.01, err
    cams, clean = _wizard_capture(0)
    ref = _solve(cams, clean)
    assert ref.info["views_inconsistent"] == 0 and ref.warnings == []
    # every view of the left-over boards is left out before the bundle adjustment, so the result is
    # the one without them and the first pass is not dragged off (it hit max_nfev before)
    for T, T_ref in zip(res.T_cam_ref, ref.T_cam_ref):
        assert rot_angle_deg(T[:3, :3], T_ref[:3, :3]) < 1e-4 and np.linalg.norm(T[:3, 3] - T_ref[:3, 3]) < 1e-6
    assert set(mixed) <= set(res.groups_rejected)
    assert res.info["views_inconsistent"] == sum(len(groups[f]) for f in mixed)
    assert res.info["rms_pass1_px"] < 1.0 and res.rms_px < 0.5
    assert res.per_camera_obs[cams[2].device_id] == ref.per_camera_obs[cams[2].device_id]
    # ... and reported per phone
    for c in cams:
        assert any(w.startswith(f"camera {c.name} ({c.device_id}): ") and "left out" in w for w in res.warnings), \
            res.warnings
    j = res.to_json()
    assert j["views_inconsistent"] == res.info["views_inconsistent"]
    assert j["per_camera_views"][cams[2].device_id][0] == 9
    # with 12 left-over slots the bad pair Sim B - Sim C has more "inliers" (12) than the good pair
    # Sim A - Sim C (9), so the spanning tree starts Sim C 131 deg / 5.6 m off: none of its views
    # agrees, it is placed by resection from its own views instead, and the bad pair is gone in
    # the next round
    assert j["cameras_reinitialised"] == ([cams[2].device_id] if left_over >= 12 else [])


def test_outlier_tests_alone_recover_a_camera_dragged_into_a_wrong_minimum():
    """With the view consistency test switched off, the mis-grouped views reach the bundle
    adjustment as before and drag Sim C off; the per-camera outlier tests then find that it keeps
    too few of its views, re-initialise it by resection from its views against the other cameras'
    board poses and repeat the first pass instead of removing all of its observations."""
    cams, frames = _wizard_capture(12, seed=0)
    res = _solve(cams, frames, consistency_rot_deg=360.0, consistency_trans_m=1e3)
    err = _errors(cams, res)
    assert res.info["cameras_reinitialised"] == [cams[2].device_id]
    assert err[:, 0].max() < 0.3 and err[:, 1].max() < 0.01, err
    assert res.rms_px < 0.6


def test_global_average_ignores_an_edge_supported_only_by_mis_grouped_views():
    """The pair B-C of the CI failure: its only shared groups were mis-grouped, so its relative
    pose was 127 deg / 5 m off. The tree (A-B, A-C) is right; averaging over all edges must not
    move C (the translation solve used to start unweighted and moved it 1.8 m here, 80 cm in a
    recorded run)."""
    cams = make_sim_rig(3, seed=2)
    T_cw = [make_T(c.R, c.t) for c in cams]
    T_gt = [T @ inv_T(T_cw[0]) for T in T_cw]                      # T_c_ref, ref = camera 0
    rel = {(a, b): T_gt[b] @ inv_T(T_gt[a]) for a in range(3) for b in range(3) if a != b}
    bad = to_T(np.radians(127.0) * np.array([0.0, 0.6, 0.8]), np.array([4.0, -3.0, 1.0])) @ rel[(1, 2)]
    rel[(1, 2)], rel[(2, 1)] = bad, inv_T(bad)
    count = np.array([[0.0, 24.0, 9.0], [24.0, 0.0, 6.0], [9.0, 6.0, 0.0]])
    T_tree = X._spanning_tree(rel, count, 0)
    T = X._global_average(T_tree, rel, count, 0)
    for c in range(3):
        assert rot_angle_deg(T[c][:3, :3], T_gt[c][:3, :3]) < 0.05
        assert np.linalg.norm(inv_T(T[c])[:3, 3] - inv_T(T_gt[c])[:3, 3]) < 0.005


# ----------------------------------------------------------------------------------- errors, thresholds
def _other_board_groups(seed: int):
    """Cameras A and B see the room board; camera C sees a different, close-up board in every
    group (e.g. a second board held in front of it)."""
    cams = S.make_rig(3, seed=seed)
    rng = np.random.default_rng(seed)
    close = S.intrinsics_board_poses(CFG, cams[2], n=40, seed=seed)
    groups = []
    for k, (T_wb, seen) in enumerate(S.room_board_poses(CFG, cams, n=25, seed=seed)):
        g = {cams[i].device_id: _det(cams[i], make_T(cams[i].R, cams[i].t) @ T_wb, rng, 0.2) for i in seen if i != 2}
        g[cams[2].device_id] = _det(cams[2], close[k], rng, 0.2)
        groups.append(g)
    return cams, groups


@pytest.mark.parametrize("seed", [1, 3])
def test_camera_that_never_agrees_is_named_with_the_reason(seed):
    """Used to return a "successful" calibration with 70-890 px RMS."""
    cams, groups = _other_board_groups(seed)
    with pytest.raises(ExtrinsicsError) as e:
        calibrate_extrinsics(groups, {c.device_id: (c.K, c.dist) for c in cams}, device_ids=[c.device_id for c in cams],
                             names={c.device_id: c.name for c in cams})
    msg = str(e.value)
    c = cams[2]
    assert msg.startswith(f"camera {c.name} ({c.device_id}): none of its 25 board views in synchronised groups agrees "
                          f"with the board pose seen by {cams[0].name} ({cams[0].device_id}), {cams[1].name}"), msg
    assert "lost all observations" not in msg and "several boards in view" in msg and "compute again" in msg


def test_a_noisier_camera_is_judged_against_its_own_residuals():
    """Camera C's corners are 8x noisier than A's and B's (a farther board, a coarser image):
    with one corner threshold set by all residuals it lost a fifth of its corners as "outliers"."""
    cams = S.make_rig(3, seed=4)
    rng = np.random.default_rng(1)
    groups = [{cams[i].device_id: _det(cams[i], make_T(cams[i].R, cams[i].t) @ T_wb, rng, 1.2 if i == 2 else 0.15)
               for i in seen} for T_wb, seen in S.room_board_poses(CFG, cams, n=30, seed=4)]
    n_c = sum(len(g[cams[2].device_id]) for g in groups if cams[2].device_id in g)
    res = calibrate_extrinsics(groups, {c.device_id: (c.K, c.dist) for c in cams}, device_ids=[c.device_id for c in cams])
    assert res.per_camera_obs[cams[2].device_id] >= 0.98 * n_c                 # was 469 of 598
    thr = res.info["corner_threshold_per_camera_px"]
    assert thr[cams[2].device_id] > thr[cams[0].device_id] == pytest.approx(2.0)
    assert _errors(cams, res)[:, 1].max() < 0.01


# ----------------------------------------------------------------------------------- session
class _Uploads:
    """Session uploads whose "detection" is a given :class:`BoardDetection` (no JPEG decoding)."""

    def __init__(self, session: CalibrationSession, monkeypatch: pytest.MonkeyPatch) -> None:
        self.session, self.dets = session, {}
        monkeypatch.setattr(session, "_detector", self)

    def detect(self, img: np.ndarray) -> BoardDetection | None:
        return self.dets.get(int.from_bytes(img[0, :4].tobytes(), "little"))

    def add(self, device_id: str, t_ns: int, det: BoardDetection, slot: int | None) -> None:
        key = len(self.dets) + 1
        self.dets[key] = det
        img = np.zeros((det.image_size[1], det.image_size[0]), np.uint8)
        img[0, :4] = np.frombuffer(key.to_bytes(4, "little"), np.uint8)
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok
        self.session.add_frame(device_id, t_ns, buf.tobytes(), det.image_size, slot=slot)


def test_session_names_the_phones_in_warnings_and_errors(tmp_path, monkeypatch):
    cams, frames = _wizard_capture(8, seed=1)
    calib = Calibration(cameras=cams, board=CFG, world={"method": "board_floor", "floor_z": 0.0})
    s = CalibrationSession(CFG, tmp_path, initial=calib, max_pending=100_000)
    try:
        up = _Uploads(s, monkeypatch)
        s.set_step("extrinsics")
        for did, lst in frames.items():
            for t, det, slot in lst:
                up.add(did, t, det, slot)
        assert s.flush(timeout=120)
        r = s.compute_extrinsics(merge=False)
        assert r["ok"] and r["rms_px"] < 0.5, r
        assert all(f"camera {c.name} ({c.device_id}): " in r["warning"] for c in cams), r["warning"]
        used, total = r["per_camera_views"][cams[2].device_id]
        assert used == 9 and total > 9                      # its 9 room views; the close-up ones left out
        assert s.status()["extrinsics"]["views_inconsistent"] == r["views_inconsistent"] > 0
    finally:
        s.close()

    # a phone that only ever saw another board: the error names it (by its name)
    cams, groups = _other_board_groups(3)
    calib = Calibration(cameras=cams, board=CFG, world={"method": "board_floor", "floor_z": 0.0})
    s = CalibrationSession(CFG, tmp_path, initial=calib, max_pending=100_000)
    try:
        up = _Uploads(s, monkeypatch)
        s.set_step("extrinsics")
        for k, g in enumerate(groups):
            for i, c in enumerate(cams):
                if c.device_id in g:
                    up.add(c.device_id, T0_NS + k * 1_000_000_000, g[c.device_id], 7000 + 10 * k)
        assert s.flush(timeout=120)
        r = s.compute_extrinsics(merge=False)
        assert not r["ok"] and r["error"].startswith(f"camera {cams[2].name} ({cams[2].device_id}): none of its"), r
        assert s.status()["error"].startswith("extrinsics: camera ")
    finally:
        s.close()
