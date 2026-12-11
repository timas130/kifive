"""Calibration wizard workflows of :class:`CalibrationSession` beyond the first full calibration:
slot-synchronised uploads from portrait phones (provisional world), recalibrating after a phone
moved, intrinsics recomputed on top of a loaded calibration, a second floor placement, floor from
feet with all phones on one side, and a dashboard status that never groups on the caller's thread.

Uploads carry projected board detections (no rendering): a blank 1280x720 PNG whose first pixels
hold a key, and the session's detector is replaced by a lookup of that key.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from kifive_hub.calibration import offline
from kifive_hub.calibration import session as session_mod
from kifive_hub.calibration import synth as S
from kifive_hub.calibration.detect import BoardDetection
from kifive_hub.calibration.geometry import inv_T, make_T, rot_angle_deg
from kifive_hub.calibration.session import CalibrationSession
from kifive_hub.calibration.store import BoardConfig, Calibration, CameraCalib
from kifive_hub.calibration.world import transform_calibration, world_from_floor_board

CFG = BoardConfig()
T0_NS = 1_000_000_000_000
SLOT_NS = 250_000_000


class _Uploads:
    """Feeds a session uploads whose "detection" is a given :class:`BoardDetection` (or ``None``)."""

    def __init__(self, session: CalibrationSession, monkeypatch: pytest.MonkeyPatch, size=(1280, 720)):
        self.session = session
        self.dets: dict[int, BoardDetection | None] = {}
        self.blank = np.zeros((size[1], size[0]), np.uint8)
        monkeypatch.setattr(session, "_detector", self)

    def detect(self, img: np.ndarray) -> BoardDetection | None:
        return self.dets.get(int.from_bytes(img[0, :4].tobytes(), "little"))

    def add(self, device_id: str, t_hub_ns: int, det: BoardDetection | None, **kw) -> None:
        key = len(self.dets) + 1
        self.dets[key] = det
        img = self.blank.copy()
        img[0, :4] = np.frombuffer(key.to_bytes(4, "little"), np.uint8)
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok
        self.session.add_frame(device_id, t_hub_ns, buf.tobytes(), (img.shape[1], img.shape[0]), **kw)

    def feed(self, step: str, uploads, **kw) -> None:
        self.session.set_step(step)
        for did, t, det, slot in uploads:
            self.add(did, t, det, slot=slot, **kw)
        assert self.session.flush(timeout=120)


def _project(cam: CameraCalib, T_wb: np.ndarray, rng: np.random.Generator, noise: float = 0.1,
             margin: float = 8.0) -> BoardDetection | None:
    T_cb = make_T(cam.R, cam.t) @ T_wb
    ids, uv, obj = S.board_corners_px(CFG, cam.K, cam.dist, T_cb[:3, :3], T_cb[:3, 3], cam.image_size, margin)
    if len(ids) < 6:
        return None
    return BoardDetection(ids.astype(np.int32), uv + rng.normal(0, noise, uv.shape), obj, tuple(cam.image_size))


def _room_uploads(cams, n: int, seed: int, hold_slots: int = 2, slot0: int = 4000, jitter_ms: float = 18.0):
    """Slot-synchronised extrinsics uploads: the board is held at ``n`` poses for ``hold_slots``
    250 ms slots each (one more slot to move on); every phone that sees a pose uploads it in each
    of those slots, with its own capture-time offset of up to ``jitter_ms``."""
    rng = np.random.default_rng(seed)
    out = []
    for k, (T_wb, seen) in enumerate(S.room_board_poses(CFG, cams, n=n, seed=seed)):
        for slot in range(slot0 + (hold_slots + 1) * k, slot0 + (hold_slots + 1) * k + hold_slots):
            for i in seen:
                det = _project(cams[i], T_wb, rng)
                if det is not None:
                    t = T0_NS + slot * SLOT_NS + int(rng.uniform(-jitter_ms, jitter_ms) * 1e6)
                    out.append((cams[i].device_id, t, det, slot))
    return out


def _floor_uploads(cams, T_wb: np.ndarray, rounds: int, t0_ns: int, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for r in range(rounds):
        for i, c in enumerate(cams):
            det = _project(c, T_wb, rng, noise=0.15, margin=0.0)
            if det is not None:
                out.append((c.device_id, t0_ns + r * SLOT_NS + i * 1_000_000, det, None))
    return out


def _rolled(cams, roll_deg: float):
    """The same cameras rolled about their optical axes (``roll_deg = -90``: phones held in portrait,
    upright rotation 90)."""
    a = math.radians(roll_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    out = []
    for c in cams:
        c = copy.deepcopy(c)
        c.R, c.t = Rz @ c.R, Rz @ c.t
        out.append(c)
    return out


def _moved(cam: CameraCalib, yaw_deg: float, shift) -> CameraCalib:
    """``cam`` turned about the world vertical by ``yaw_deg`` and shifted by ``shift`` metres."""
    a = math.radians(yaw_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    c = copy.deepcopy(cam)
    c.R = cam.R @ Rz.T
    c.t = -c.R @ (cam.center_w + np.asarray(shift, np.float64))
    return c


def _floor_calibration(cams) -> Calibration:
    return Calibration(cameras=copy.deepcopy(cams), board=CFG, world={"method": "board_floor", "floor_z": 0.0})


def _centre_errors(calib: Calibration, cams) -> dict[str, float]:
    return {c.device_id: float(np.linalg.norm(calib.by_device(c.device_id).center_w - c.center_w)) for c in cams}


# ----------------------------------------------------------------------------------- slots + upright
def test_slot_uploads_and_upright_provisional_world(tmp_path: Path, monkeypatch):
    cams = _rolled(S.make_rig(3, seed=4, span_deg=150, start_deg=-150), -90.0)       # portrait phones
    s = CalibrationSession(CFG, tmp_path, initial=_floor_calibration(cams), max_pending=10_000,
                           record_dir=tmp_path / "rec")
    try:
        up = _Uploads(s, monkeypatch)
        room = _room_uploads(cams, n=30, seed=2)
        up.feed("extrinsics", room, upright_deg=90.0)
        st = s.status()
        n_slots = len({slot for _, _, _, slot in room})
        assert st["extrinsics"]["slot_groups"] == st["extrinsics"]["groups_available"] >= n_slots - 2
        assert all(c["upright_deg"] == 90.0 for c in st["cameras"].values())
        ext = s.compute_extrinsics(merge=False)          # intrinsics from the initial calibration, new world
        assert ext["ok"] and ext["slot_groups"] == ext["groups"] and ext["rms_px"] < 0.3, ext
        calib = s.result()
        assert calib.world["method"] == "camera0" and calib.world["camera0_upright_deg"] == 90.0
        # the true vertical, seen in the provisional world, is only tilted by camera 0's pitch
        c0 = cams[0]
        up_prov = calib.cameras[0].R.T @ c0.R @ np.array([0.0, 0.0, 1.0])
        pitch = math.degrees(math.asin(abs(c0.R[2] @ np.array([0.0, 0.0, 1.0]))))
        assert math.degrees(math.acos(np.clip(up_prov[2], -1, 1))) < pitch + 2.0
        assert calib.cameras[0].center_w[2] == pytest.approx(1.5)
        # recorded uploads keep their slots (offline re-runs group them the same way)
        files, meta = offline.scan_frames_dir(tmp_path / "rec")
        assert sorted((f.device_id, f.t_hub_ns, f.slot) for f in files) == sorted((d, t, k) for d, t, _, k in room)
        assert all(v["upright_deg"] == 90.0 for v in meta["cameras"].values())
    finally:
        s.close()


def test_status_never_groups_on_the_callers_thread(tmp_path: Path, monkeypatch):
    cams = S.make_rig(3, seed=4, span_deg=150, start_deg=-150)
    s = CalibrationSession(CFG, tmp_path, max_pending=10_000)
    threads, real = [], session_mod.group_synchronised

    def slow_grouping(*args, **kw):
        threads.append(threading.get_ident())
        time.sleep(0.5)
        return real(*args, **kw)

    monkeypatch.setattr(session_mod, "group_synchronised", slow_grouping)
    try:
        up = _Uploads(s, monkeypatch)
        room = _room_uploads(cams, n=12, seed=3)
        up.feed("extrinsics", room[:-6])
        counted = s.status()["extrinsics"]["groups_available"]
        assert counted > 0
        for did, t, det, slot in room[-6:]:
            up.add(did, t, det, slot=slot)
        t0 = time.perf_counter()
        st = s.status()                                  # while a slow count may be running
        assert time.perf_counter() - t0 < 0.25
        assert st["extrinsics"]["groups_available"] in (counted, counted + 1, counted + 2, counted + 3)
        assert s.flush(timeout=30)
        assert s.status()["extrinsics"]["groups_available"] > counted
        assert threads and threading.get_ident() not in threads
    finally:
        s.close()


# ----------------------------------------------------------------------------------- recalibration
def test_recalibration_keeps_the_floor_world_and_carries_over_phones(tmp_path: Path, monkeypatch):
    cams = S.make_rig(4, seed=7)
    gt = _floor_calibration(cams)
    A, B, C, D = (c.device_id for c in cams)

    # nothing moved, the board shown to A and B only: C and D are carried over, world kept
    s = CalibrationSession(CFG, tmp_path, initial=gt, max_pending=10_000)
    try:
        up = _Uploads(s, monkeypatch)
        up.feed("extrinsics", _room_uploads(cams[:2], n=20, seed=5))
        res = s.compute_extrinsics()
        assert res["ok"] and not res["needs_confirm"], res
        assert res["aligned_on"] == [A, B] and res["cameras_carried_over"] == [C, D]
        assert res["cameras_moved"] == [] and res["cameras_dropped"] == [] and res["world_kept"]
        calib = s.result()
        assert calib.device_ids == [A, B, C, D] and calib.world["method"] == "board_floor"
        assert max(_centre_errors(calib, cams).values()) < 0.003
        # a new extrinsics capture after the solve starts from scratch; the result stays
        s.set_step("floor")
        s.set_step("extrinsics")
        assert all(v["frames"]["extrinsics"] == 0 for v in s.status()["cameras"].values())
        assert s.result().device_ids == [A, B, C, D]
    finally:
        s.close()

    # B was bumped (3 deg, 10 cm); the board shown to A, B and C: B is re-posed in the old world
    now = [cams[0], _moved(cams[1], 3.0, (0.1, 0.0, 0.0)), cams[2], cams[3]]
    s = CalibrationSession(CFG, tmp_path, initial=gt, max_pending=10_000)
    try:
        up = _Uploads(s, monkeypatch)
        up.feed("extrinsics", _room_uploads(now[:3], n=30, seed=6))
        res = s.compute_extrinsics()
        assert res["ok"] and not res["needs_confirm"], res
        assert res["cameras_moved"] == [B] and res["aligned_on"] == [A, C] and res["cameras_carried_over"] == [D]
        assert "moved" in res["warning"]
        calib = s.result()
        assert calib.world["method"] == "board_floor"
        assert max(_centre_errors(calib, now).values()) < 0.003
        assert rot_angle_deg(calib.by_device(B).R, now[1].R) < 0.05
    finally:
        s.close()

    # only A and B (B moved): which one moved is unknown -> provisional world, needs confirmation
    s = CalibrationSession(CFG, tmp_path, initial=gt, max_pending=10_000)
    try:
        up = _Uploads(s, monkeypatch)
        up.feed("extrinsics", _room_uploads(now[:2], n=20, seed=7))
        res = s.compute_extrinsics()
        assert res["ok"] and res["needs_confirm"] and not res["world_kept"], res
        assert res["cameras_dropped"] == [C, D] and "unknown which phones moved" in res["warning"]
        assert s.result().world["method"] == "camera0" and s.result().device_ids == [A, B]
    finally:
        s.close()


# ----------------------------------------------------------------------------------- intrinsics only
def test_recomputed_intrinsics_are_not_saved_silently(tmp_path: Path, monkeypatch):
    cams = S.make_rig(3, seed=4, span_deg=150, start_deg=-150)
    old = _floor_calibration(cams)
    old.cameras[0].K = old.cameras[0].K * np.array([[1.04, 1, 1], [1, 1.04, 1], [1, 1, 1]])   # stale focal length
    A = cams[0].device_id
    rng = np.random.default_rng(8)
    T_wc = inv_T(make_T(cams[0].R, cams[0].t))
    intr = [(A, T0_NS + k * SLOT_NS, _project(cams[0], T_wc @ T_cb, rng, margin=5.0), None)
            for k, T_cb in enumerate(S.intrinsics_board_poses(CFG, cams[0], n=25, seed=8))]
    s = CalibrationSession(CFG, tmp_path, initial=old, max_pending=10_000)
    try:
        up = _Uploads(s, monkeypatch)
        up.feed("intrinsics", intr)
        r = s.compute_intrinsics(A)
        assert r["ok"] and abs(r["cameras"][A]["fx"] / cams[0].K[0, 0] - 1) < 0.003
        st = s.status()
        assert st["extrinsics"]["stale"] and st["cameras"][A]["intrinsics_not_in_result"]
        with pytest.raises(RuntimeError, match="compute the extrinsics again"):
            s.save()
        assert not (tmp_path / "calibration.json").exists()
        s.reset("intrinsics")                                # keep the old intrinsics after all
        assert not s.status()["extrinsics"]["stale"]
        up.feed("intrinsics", intr)
        assert s.compute_intrinsics(A)["ok"]
        up.feed("extrinsics", _room_uploads(cams, n=25, seed=9))
        res = s.compute_extrinsics()
        assert res["ok"] and res["cameras_carried_over"] == [], res
        assert not s.status()["extrinsics"]["stale"]
        saved = Calibration.load(s.save())
        assert abs(saved.by_device(A).K[0, 0] / cams[0].K[0, 0] - 1) < 0.003
        assert saved.world["method"] == "board_floor"
    finally:
        s.close()


# ----------------------------------------------------------------------------------- floor twice
def test_floor_uses_the_most_recent_board_placement(tmp_path: Path, monkeypatch):
    cams = S.make_rig(4, seed=7)
    s = CalibrationSession(CFG, tmp_path, initial=_floor_calibration(cams), max_pending=10_000)
    try:
        up = _Uploads(s, monkeypatch)
        first = S.floor_board_pose((0.0, 0.0, 0.0), 0.0)
        up.feed("floor", _floor_uploads(cams, first, rounds=8, t0_ns=T0_NS, seed=10))
        r1 = s.set_floor_from_board()
        assert r1["ok"] and r1["placements"] == 1 and "warning" not in r1, r1
        assert max(_centre_errors(s.result(), cams).values()) < 0.005
        # the board is moved and turned (fewer views than the first placement), same capture
        second = S.floor_board_pose((-0.6, 0.4, 0.0), 90.0)
        up.feed("floor", _floor_uploads(cams, second, rounds=5, t0_ns=T0_NS + 10**10, seed=11))
        r2 = s.set_floor_from_board()
        assert r2["ok"] and r2["placements"] == 2 and r2["views_used"] < r2["views_total"], r2
        assert "most recent" in r2["warning"]
        expected = transform_calibration(_floor_calibration(cams), world_from_floor_board(second, CFG))
        assert max(_centre_errors(s.result(), expected.cameras).values()) < 0.005
        # a new floor capture starts empty
        s.set_step("idle")
        s.set_step("floor")
        assert all(v["frames"]["floor"] == 0 for v in s.status()["cameras"].values())
    finally:
        s.close()


# ----------------------------------------------------------------------------------- floor from feet
def _front_rig(angles_deg, roll_deg: float = -90.0, radius: float = 3.0, height: float = 1.3, seed: int = 0):
    """Phones on an arc in front of the actor (portrait, a few degrees of roll error)."""
    rng = np.random.default_rng(seed)
    cams = []
    for i, a in enumerate(angles_deg):
        a = math.radians(a - 90.0)
        centre = np.array([radius * math.cos(a), radius * math.sin(a), height])
        R, t = S.look_at(centre, np.array([0.0, 0.0, 0.9]), roll_deg=roll_deg + rng.uniform(-3, 3))
        cams.append(CameraCalib(f"{0xF00D00 + i:016x}", f"Front {i}", (1280, 720), np.diag([1000.0, 1000.0, 1.0]),
                                np.zeros(5), R, t))
    return cams


def _walking_feet(rng: np.random.Generator, steps: int = 60) -> np.ndarray:
    """Heel/toe points of a person walking around: 60 % stance (2.5 cm above the floor), swing
    lifted up to 20 cm, 1.2 cm noise."""
    pts, pos, heading = [], np.zeros(2), 0.0
    for _ in range(steps):
        heading += rng.normal(0, 0.6)
        pos = np.clip(pos + 0.6 * np.array([math.cos(heading), math.sin(heading)]), -1.2, 1.2)
        for k in range(15):
            z = 0.025 + (0.0 if k < 9 else rng.uniform(0.02, 0.2))
            for _ in range(3):
                pts.append(np.r_[pos + rng.normal(0, 0.1, 2), z] + rng.normal(0, 0.012, 3))
    return np.array(pts)


@pytest.mark.parametrize("angles", [(-30, 30), (-60, 0, 60), (-45, 0, 45)])
def test_floor_from_feet_with_all_phones_in_front(tmp_path: Path, angles):
    cams = _front_rig(angles, seed=len(angles))
    feet = _walking_feet(np.random.default_rng(11))
    # a provisional world (any rigid frame: e.g. camera 0 before a floor step)
    T_prov = make_T(S.look_at(np.zeros(3), np.array([0.3, 1.0, 0.4]))[0], np.array([0.3, -0.2, 1.1]))
    prov = transform_calibration(_floor_calibration(cams), T_prov, {"method": "camera0", "floor_z": 0.0})
    feet_prov = feet @ T_prov[:3, :3].T + T_prov[:3, 3]
    upright = {c.device_id: 90.0 for c in cams}

    s = CalibrationSession(CFG, tmp_path, initial=prov)
    try:
        res = s.set_floor_from_points(feet_prov, 0.02, upright_deg=upright)
        assert res["ok"] and res["up_hint"] == "upright", res
        new = s.result()
        up_new = new.cameras[0].R.T @ cams[0].R @ np.array([0.0, 0.0, 1.0])     # true vertical in the new world
        assert math.degrees(math.acos(np.clip(up_new[2], -1, 1))) < 1.0
        assert all(abs(new.by_device(c.device_id).center_w[2] - 1.3) < 0.03 for c in cams)
        s.reset()
        # without the phones' upright rotations the fit is refused instead of tilting the world
        res = s.set_floor_from_points(feet_prov, 0.02)
        assert not res["ok"] and s.result().world["method"] == "camera0"
        # points that are not walking feet (no floor plane holds a quarter of them)
        blob = np.random.default_rng(1).uniform(-1, 1, (900, 3)) @ T_prov[:3, :3].T + T_prov[:3, 3]
        assert not s.set_floor_from_points(blob, 0.02, upright_deg=upright)["ok"]
    finally:
        s.close()

    # floor from feet after a board floor: the board's vertical is kept
    s = CalibrationSession(CFG, tmp_path, initial=_floor_calibration(cams))
    try:
        res = s.set_floor_from_points(feet, 0.02)
        assert res["ok"] and res["up_hint"] == "world", res
        assert rot_angle_deg(s.result().cameras[0].R, cams[0].R) < 1.0
    finally:
        s.close()
