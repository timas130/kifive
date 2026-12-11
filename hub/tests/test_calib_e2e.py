"""End-to-end calibration on rendered board views: the dashboard session (JPEG uploads ->
intrinsics -> extrinsics -> floor -> save) and the offline ``calibrate --frames`` path.

Ground truth: 4 phone-like cameras (1280x720, f ~ 1000 px, real distortion) around a 3 m
circle, 2 m high. 30 intrinsics views per camera, 40 room board poses, a board lying on the floor
at the world origin. Requirements: fx within 0.5 %, camera centres within 1 cm, rotations within
0.3 deg, in the floor-defined world frame.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kifive_hub.calibration import offline
from kifive_hub.calibration import synth as S
from kifive_hub.calibration.geometry import rot_angle_deg, to_T
from kifive_hub.calibration.session import BACKUP_DIR_NAME, CalibrationSession
from kifive_hub.calibration.store import BoardConfig, Calibration
from kifive_hub.calibration.world import transform_calibration


@pytest.fixture(scope="module")
def capture():
    cfg = BoardConfig()
    cams = S.make_rig(4, seed=7)
    frames = S.synthetic_calibration_capture(cfg, cams, n_intrinsics=30, n_room=40, n_floor=2, seed=1)
    jpegs = []
    for f in frames:
        ok, buf = cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok
        jpegs.append((f.step, f.device_id, f.t_hub_ns, buf.tobytes()))
    return cfg, cams, jpegs


def _check(calib: Calibration, cams, fx_tol=0.005, centre_tol=0.01, rot_tol=0.3, intr_rms=True) -> dict:
    assert sorted(c.device_id for c in calib.cameras) == sorted(c.device_id for c in cams)
    errs = {}
    for g in cams:
        c = calib.by_device(g.device_id)
        fx = abs(c.K[0, 0] / g.K[0, 0] - 1)
        cen = float(np.linalg.norm(c.center_w - g.center_w))
        rot = rot_angle_deg(c.R, g.R)
        errs[c.device_id] = (fx, cen, rot)
        assert fx < fx_tol, (c.device_id, fx)
        assert cen < centre_tol, (c.device_id, cen)
        assert rot < rot_tol, (c.device_id, rot)
        assert tuple(c.image_size) == tuple(g.image_size)
        if intr_rms:                       # computed here (a ground-truth initial calibration has no RMS)
            assert 0 < c.intrinsics_rms_px < 0.5 and 0 < c.extrinsics_rms_px < 0.5
    return errs


def _feed(session: CalibrationSession, jpegs, step: str, names: bool = True) -> None:
    session.set_step(step)
    for st, did, t, data in jpegs:
        if st == step:
            session.add_frame(did, t, data, (1280, 720), name=f"Phone {did[-1]}" if names else None)
    assert session.flush(timeout=120)


def test_session_end_to_end(capture, tmp_path: Path):
    cfg, cams, jpegs = capture
    session = CalibrationSession(cfg, tmp_path, max_pending=100_000, record_dir=tmp_path / "rec")
    try:
        # idle: uploads are counted but ignored
        session.add_frame(cams[0].device_id, 1, jpegs[0][3])
        assert session.status()["cameras"][cams[0].device_id]["detected"] == 0
        with pytest.raises(ValueError):
            session.set_step("bogus")

        _feed(session, jpegs, "intrinsics")
        st = session.status()
        json.dumps(st)
        assert st["step"] == "intrinsics" and st["pending"] == 0
        for c in cams:
            s = st["cameras"][c.device_id]
            assert s["detected"] >= 25 and s["views_selected"] >= 20 and s["coverage"] > 0.7
            assert len(s["coverage_grid"]) == 6 and len(s["coverage_grid"][0]) == 8
            assert s["name"] == f"Phone {c.device_id[-1]}"
        intr = session.compute_intrinsics()
        assert intr["ok"], intr
        for c in cams:
            r = intr["cameras"][c.device_id]
            assert abs(r["fx"] / c.K[0, 0] - 1) < 0.002 and r["rms_px"] < 0.3

        _feed(session, jpegs, "extrinsics")
        assert session.status()["extrinsics"]["groups_available"] >= 35
        _feed(session, jpegs, "floor")
        ext = session.compute_extrinsics()
        assert ext["ok"], ext
        assert ext["groups_used"] >= 35 and ext["rms_px"] < 0.3
        assert ext["floor"]["ok"] and ext["floor"]["method"] == "board_floor"
        assert len(ext["floor"]["cameras"]) == 4

        calib = session.result()
        assert calib.world["method"] == "board_floor" and calib.world["floor_z"] == 0.0
        errs = _check(calib, cams)
        print("session errors (fx rel, centre m, rot deg):", errs)
        overlay = session.overlay(cams[0].device_id)
        assert overlay["image_size"] == [1280, 720]

        # save + timestamped backup
        p1 = session.save()
        assert p1 == tmp_path / "calibration.json"
        loaded = Calibration.load(p1)
        _check(loaded, cams)
        p2 = session.save()
        assert p2 == p1
        backups = list((tmp_path / BACKUP_DIR_NAME).glob("calibration-*.json"))
        assert len(backups) == 1 and Calibration.load(backups[0]).cameras[0].device_id == cams[0].device_id
        st = session.status()
        json.dumps(st)
        assert st["ready"] and st["saved_path"] == str(p1)
        assert st["cameras"][cams[1].device_id]["extrinsics_rms_px"] < 0.3

        # floor from feet: points on the true floor (expressed in the current world) re-level the frame
        rng = np.random.default_rng(0)
        feet = np.column_stack([rng.uniform(-1, 1, 500), rng.uniform(-1, 1, 500), rng.normal(0, 0.003, 500)])
        res = session.set_floor_from_points(feet)
        assert res["ok"] and session.result().world["method"] == "feet"
        _check(session.result(), cams, centre_tol=0.02, rot_tol=0.4)

        # recorded uploads can be re-run offline
        rec = sorted(p.relative_to(tmp_path / "rec").parts[0] for p in (tmp_path / "rec").glob("*/*/*.jpg"))
        assert set(rec) == {"intrinsics", "extrinsics", "floor"}
        assert json.loads((tmp_path / "rec" / "cameras.json").read_text())[cams[0].device_id]["name"] == "Phone 0"
        assert BoardConfig.from_json(json.loads((tmp_path / "rec" / "board.json").read_text())) == cfg

        session.reset("floor")
        assert all(v["frames"]["floor"] == 0 for v in session.status()["cameras"].values())
        session.reset()
        assert session.result() is None and session.status()["cameras"] == {}
    finally:
        session.close()


def test_offline_calibration_from_jpeg_folder(capture, tmp_path: Path, capsys):
    cfg, cams, jpegs = capture
    root = tmp_path / "frames"
    for step, did, t, data in jpegs:
        d = root / step / did
        d.mkdir(parents=True, exist_ok=True)
        (d / f"frame_{t}.jpg").write_bytes(data)
    (root / "board.json").write_text(json.dumps(cfg.to_json()))
    files, meta = offline.scan_frames_dir(root)
    assert len(files) == len(jpegs) and meta["board"] == cfg.to_json()
    out = tmp_path / "data" / "calibration.json"
    rc = offline.cli_main(["--frames", str(root), "--out", str(out), "--report", str(tmp_path / "report.json")])
    assert rc == 0
    text = capsys.readouterr().out
    assert "extrinsics: rms" in text and "world: board_floor" in text
    calib = Calibration.load(out)
    errs = _check(calib, cams)
    print("offline errors (fx rel, centre m, rot deg):", errs)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["extrinsics"]["ok"] and report["floor"]["ok"]
    assert offline.cli_main(["--frames", str(tmp_path / "missing"), "-q"]) == 1


def test_offline_flat_layout_and_initial_intrinsics(capture, tmp_path: Path):
    """Flat ``<frames>/<device>/<t>.jpg`` folder with only room-scale views, intrinsics from an
    existing calibration (``--initial``); no floor frames -> provisional camera-0 world."""
    cfg, cams, jpegs = capture
    root = tmp_path / "flat"
    for step, did, t, data in jpegs:
        if step == "extrinsics":
            (root / did).mkdir(parents=True, exist_ok=True)
            (root / did / f"{t}.jpg").write_bytes(data)
    init = Calibration(cameras=copy.deepcopy(cams), board=cfg, world={"method": "board_floor", "floor_z": 0.0})
    calib, report = offline.calibrate_frames_dir(root, cfg, initial=init)
    assert report["extrinsics"]["ok"] and calib.world["method"] == "camera0"
    # compare the rig shape (relative poses) with the ground truth: align camera 0 frames
    assert [c.device_id for c in calib.cameras] == [c.device_id for c in cams]   # initial calibration's order
    T0_gt = to_T(cv2.Rodrigues(cams[0].R)[0].ravel(), cams[0].t)
    T0 = to_T(cv2.Rodrigues(calib.cameras[0].R)[0].ravel(), calib.cameras[0].t)
    aligned = transform_calibration(calib, np.linalg.inv(T0_gt) @ T0)      # world := ground-truth world
    _check(aligned, cams, centre_tol=0.01, rot_tol=0.3, intr_rms=False)
    assert all(0 < c.extrinsics_rms_px < 0.5 for c in calib.cameras)
    # camera 0 is level in the provisional frame: its optical axis has no X component sign flip, Z-up
    assert calib.cameras[0].center_w[2] == pytest.approx(1.5)


def test_session_floor_on_initial_calibration(capture, tmp_path: Path):
    """An existing calibration in a wrong world frame + one floor capture -> the true world."""
    cfg, cams, jpegs = capture
    gt = Calibration(cameras=copy.deepcopy(cams), board=cfg, world={"method": "board_floor", "floor_z": 0.0})
    wrong = transform_calibration(gt, to_T([0.2, -0.1, 0.5], [0.3, 1.0, -0.4]), {"method": "camera0", "floor_z": 0.0})
    session = CalibrationSession(cfg, tmp_path, initial=wrong, max_pending=10_000)
    try:
        assert session.set_floor_from_board()["ok"] is False             # no floor frames yet
        _feed(session, jpegs, "floor", names=False)
        res = session.set_floor_from_board()
        assert res["ok"] and res["views_used"] >= 6
        _check(session.result(), cams, centre_tol=0.005, rot_tol=0.1, intr_rms=False)
        assert session.result().cameras[0].name == cams[0].name          # names from the initial calibration
    finally:
        session.close()
