"""Unit tests: quaternions, layouts, skeleton / FK / proportions, filters, buffers, calibration store."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from kifive_hub import __version__
from kifive_hub import layouts as L
from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.buffer import DelayController, FrameBuffer, SyncBuffers
from kifive_hub.calibration import BoardConfig, Calibration, CameraCalib
from kifive_hub.filters import OneEuroFilter

import synth_helpers as H


# ------------------------------------------------------------------------------- quaternions
def test_quat_matrix_roundtrip_and_products():
    rng = np.random.default_rng(0)
    q = Q.normalize(rng.normal(size=(500, 4)))
    R = Q.to_matrix(q)
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), np.tile(np.eye(3), (500, 1, 1)), atol=1e-12)
    q2 = Q.from_matrix(R)
    np.testing.assert_allclose(Q.canonical(q), q2, atol=1e-12)
    # near-180 degree rotations
    for ax in np.eye(3):
        qq = Q.from_axis_angle(ax, math.pi)
        np.testing.assert_allclose(Q.to_matrix(Q.from_matrix(Q.to_matrix(qq))), Q.to_matrix(qq), atol=1e-12)
    a, b = q[:250], q[250:]
    np.testing.assert_allclose(Q.to_matrix(Q.mul(a, b)), Q.to_matrix(a) @ Q.to_matrix(b), atol=1e-12)
    v = rng.normal(size=(250, 3))
    np.testing.assert_allclose(Q.rotate(a, v), np.einsum("nij,nj->ni", Q.to_matrix(a), v), atol=1e-12)
    np.testing.assert_allclose(Q.mul(a, Q.conj(a)), Q.identity(250), atol=1e-12)
    np.testing.assert_allclose(Q.cross3(v, v[::-1]), np.cross(v, v[::-1]), atol=1e-12)


def test_quat_rotvec_slerp_two_vectors_swing_twist():
    rng = np.random.default_rng(1)
    rv = rng.normal(size=(100, 3))
    rv *= (rng.uniform(0, math.pi - 1e-3, 100) / np.linalg.norm(rv, axis=1))[:, None]
    np.testing.assert_allclose(Q.to_rotvec(Q.from_rotvec(rv)), rv, atol=1e-9)
    np.testing.assert_allclose(Q.angle(Q.from_rotvec(rv)), np.linalg.norm(rv, axis=1), atol=1e-9)
    a = Q.normalize(rng.normal(size=(100, 4)))
    b = Q.normalize(rng.normal(size=(100, 4)))
    np.testing.assert_allclose(Q.slerp(a, b, 0.0), Q.canonical(a) * np.sign(Q.canonical(a)[:, :1]) * np.sign(a[:, :1]), atol=1e-12)
    mid = Q.slerp(a, b, 0.5)
    np.testing.assert_allclose(Q.angle_between(a, mid), Q.angle_between(mid, b), atol=1e-9)
    np.testing.assert_allclose(Q.angle_between(a, mid) * 2, Q.angle_between(a, b), atol=1e-9)
    u = rng.normal(size=(100, 3))
    w = rng.normal(size=(100, 3))
    q = Q.from_two_vectors(u, w)
    np.testing.assert_allclose(Q.rotate(q, u / np.linalg.norm(u, axis=1, keepdims=True)),
                               w / np.linalg.norm(w, axis=1, keepdims=True), atol=1e-12)
    q = Q.from_two_vectors([1.0, 0, 0], [-1.0, 0, 0])
    np.testing.assert_allclose(Q.rotate(q, [1.0, 0, 0]), [-1.0, 0, 0], atol=1e-12)
    axis = np.array([0.0, 0.0, 1.0])
    qt = Q.mul(Q.from_axis_angle([1.0, 0, 0], 0.4), Q.from_axis_angle(axis, 0.9))
    swing, twist = Q.swing_twist(qt, axis)
    np.testing.assert_allclose(Q.mul(swing, twist), qt, atol=1e-12)
    assert Q.angle(twist) == pytest.approx(0.9)
    np.testing.assert_allclose(Q.rotate(swing, [0, 0, 0.0]), 0)
    np.testing.assert_allclose(Q.to_xyzw([1.0, 2, 3, 4]), [2, 3, 4, 1])
    np.testing.assert_allclose(Q.from_xyzw([2, 3, 4, 1.0]), [1, 2, 3, 4])


# ------------------------------------------------------------------------------- layouts
def test_coco_wholebody_layout():
    lay = L.get_layout(1)
    assert lay is L.COCO_WHOLEBODY and lay.num_kpts == 133 and len(lay.names) == 133
    assert len(lay.flip_pairs) == 61
    perm = np.array(lay.flip_perm)
    assert (perm[perm] == np.arange(133)).all()
    assert sorted(set(range(133)) - {a for p in lay.flip_pairs for a in p}) == list(L.COCO_WB_CENTER_POINTS)
    assert lay.body_indices == tuple(range(23))
    assert lay.idx("nose") == 0 and lay.idx("right_heel") == 22
    assert lay.idx("face_0") == 23 and lay.idx("face_67") == 90 and lay.idx("face-8") == 31
    assert lay.idx("left_hand_0") == 91 and lay.idx("right_hand_20") == 132
    assert lay.idx("left_wrist_h") == 91 and lay.idx("right_thumb_cmc") == 113
    assert lay.idx("left_index_mcp") == 96 and lay.idx("left_middle_mcp") == 100
    assert lay.idx("left_pinky_tip") == 111 and lay.idx("right_ring_pip") == 112 + 14
    assert lay.idx("left_forefinger1") == 96 and lay.idx("right_hand_root") == 112
    assert lay.idx("head") is None
    with pytest.raises(KeyError):
        lay.require("hip")
    # every flip pair maps left <-> right names
    for a, b in lay.flip_pairs[:11] + lay.flip_pairs[-21:]:
        assert lay.names[a].replace("left", "X") == lay.names[b].replace("right", "X")
    assert L.FACE_CHIN == 31 and L.FACE_NASION == 50 and L.FACE_NOSE_TIP == 53 and L.FACE_SUBNASALE == 56
    assert L.LEYE_LIDS == ((67, 69), (66, 70)) and L.REYE_CORNERS == (59, 62)
    assert len(L.COCO_WB_SIGMAS) == 133
    assert lay.group("left_hand") == tuple(range(91, 112)) and lay.group("face") == tuple(range(23, 91))


def test_halpe26_layout():
    lay = L.get_layout(2)
    assert lay.num_kpts == 26 and lay.idx("head") == 17 and lay.idx("neck") == 18 and lay.idx("hip") == 19
    assert lay.idx("left_big_toe") == 20 and lay.idx("right_big_toe") == 21 and lay.idx("right_heel") == 25
    assert len(lay.flip_pairs) == 11 and lay.body_indices == tuple(range(26))
    perm = np.array(lay.flip_perm)
    assert (perm[perm] == np.arange(26)).all()
    with pytest.raises(KeyError):
        L.get_layout(9)


# ------------------------------------------------------------------------------- skeleton
def test_skeleton_tables():
    assert len(S.BONES) == 64 and S.BONES[0] == "root" and S.PARENTS[0] == -1
    assert all(p < i for i, p in enumerate(S.PARENTS))
    assert len(set(S.BONES)) == 64
    B = S.BONE_INDEX
    assert S.PARENTS[B["neck_01"]] == B["spine_05"] and S.PARENTS[B["clavicle_r"]] == B["spine_05"]
    assert S.PARENTS[B["thigh_l"]] == B["pelvis"] and S.PARENTS[B["thumb_01_l"]] == B["hand_l"]
    assert S.PARENTS[B["index_01_l"]] == B["index_metacarpal_l"]
    np.testing.assert_allclose(S.REST_POS_W[B["hand_l"]], [0.72, 0, 1.42])
    np.testing.assert_allclose(S.REST_POS_W[B["ball_r"]], [-0.09, -0.13, 0.02])
    for i, n in enumerate(S.BONES):          # mirror symmetry
        if n.endswith("_l"):
            j = B[n[:-2] + "_r"]
            np.testing.assert_allclose(S.REST_POS_W[j], S.REST_POS_W[i] * [-1, 1, 1])
            assert S.BONES[S.PARENTS[j]] == S.BONES[S.PARENTS[i]].replace("_l", "_r")
    gr, gp = S.fk(Q.identity(64), S.REST_OFFSETS)
    np.testing.assert_allclose(gp, S.REST_POS_W, atol=1e-12)
    assert S.CURVE_NAMES[:19] == S.FACE_CURVE_NAMES and S.CURVE_NAMES[19:] == ("kf_contact_l", "kf_contact_r", "kf_confidence")
    assert S.FACE_CURVE_NAMES[0] == "JawOpen" and "EyeBlinkLeft" in S.FACE_CURVE_NAMES


def test_fk_batched_and_matrices_and_local_from_global():
    rng = np.random.default_rng(2)
    lr = Q.normalize(rng.normal(size=(5, 64, 4)))
    off = S.rest_local_offsets()
    gr, gp = S.fk(lr, off)
    assert gr.shape == (5, 64, 4) and gp.shape == (5, 64, 3)
    gR, gP = S.fk_matrices(Q.to_matrix(lr[2]), off)
    np.testing.assert_allclose(gR, Q.to_matrix(gr[2]), atol=1e-10)
    np.testing.assert_allclose(gP, gp[2], atol=1e-10)
    loc = S.local_from_global(gr)
    np.testing.assert_allclose(Q.to_matrix(loc), Q.to_matrix(lr), atol=1e-9)


def test_keypoint_model_and_proportions():
    km = S.keypoint_model(L.COCO_WHOLEBODY)
    assert km.bone.shape == (133,) and km.rest_w.shape == (133, 3)
    B = S.BONE_INDEX
    assert km.bone[L.COCO_WHOLEBODY.idx("left_wrist")] == B["hand_l"]
    assert km.bone[L.COCO_WHOLEBODY.idx("face_30")] == B["head"]
    np.testing.assert_allclose(km.rest_w[L.COCO_WHOLEBODY.idx("left_index_tip")], [0.895, -0.025, 1.42])
    # face faces -Y: nose tip in front of the ears, subject's left eye at +X
    assert km.rest_w[0, 1] < km.rest_w[3, 1] and km.rest_w[1, 0] > 0
    S.keypoint_model(L.HALPE26)
    seg = S.measure_segments(km.rest_w, np.ones(133, bool), L.COCO_WHOLEBODY)
    for k, v in S.REST_SEGMENTS.items():
        assert seg[k] == pytest.approx(v)
    valid = np.ones(133, bool)
    valid[L.COCO_WHOLEBODY.idx("left_knee")] = False
    seg2 = S.measure_segments(km.rest_w * 1.0, valid, L.COCO_WHOLEBODY)
    assert seg2["thigh"] == pytest.approx(0.43)                # right side only
    off = S.rest_local_offsets({"upperarm": 0.30, "torso": 0.47 * 1.1})
    assert np.linalg.norm(off[B["lowerarm_l"]]) == pytest.approx(0.30)
    assert off[B["spine_02"], 2] == pytest.approx(0.08 * 1.1)
    assert S.leg_length(None) == pytest.approx(0.86)
    est = S.ProportionsEstimator(L.COCO_WHOLEBODY, max_frames=20)
    rng = np.random.default_rng(3)
    for i in range(25):
        est.update(i * 16_666_667, km.rest_w * 1.08 + rng.normal(0, 0.002, km.rest_w.shape), np.ones(133, bool))
    assert est.frozen and est.good_frames == 20
    assert est.proportions["thigh"] == pytest.approx(0.43 * 1.08, abs=0.005)
    est.capture(1_000_000_000)
    assert est.capturing and not est.frozen and est.proportions == {}
    for i in range(10):
        est.update(1_000_000_000 + i * 400_000_000, km.rest_w, np.ones(133, bool))
    assert est.frozen and est.proportions["thigh"] == pytest.approx(0.43, abs=1e-6)


# ------------------------------------------------------------------------------- filters
def test_one_euro_filter():
    f = OneEuroFilter(3, 1, min_cutoff=1.0, beta=0.0, hold_ns=150_000_000)
    rng = np.random.default_rng(4)
    out = []
    for k in range(300):
        y, v, h = f(k * 16_666_667, 1.0 + rng.normal(0, 0.1, (3, 1)))
        out.append(y[:, 0])
    out = np.array(out)
    assert np.std(out[100:]) < 0.03 and abs(out[100:].mean() - 1.0) < 0.02     # smoothed
    # step response: with a large beta the filter follows fast motion with little lag
    f2 = OneEuroFilter(1, 1, min_cutoff=1.0, beta=1.0)
    f3 = OneEuroFilter(1, 1, min_cutoff=1.0, beta=0.0)
    for k in range(60):
        x = np.array([[k * 0.05]])
        a, _, _ = f2(k * 16_666_667, x)
        b, _, _ = f3(k * 16_666_667, x)
    assert abs(a[0, 0] - 59 * 0.05) < abs(b[0, 0] - 59 * 0.05) / 3
    # hold <= 150 ms, then invalid, then restart from the new value
    f4 = OneEuroFilter(2, 3, min_cutoff=1.0)
    f4(0, np.ones((2, 3)))
    y, v, h = f4(100_000_000, np.array([[np.nan] * 3, [2.0] * 3]))
    assert v.all() and h[0] and not h[1] and np.allclose(y[0], 1.0)
    y, v, h = f4(200_000_000, np.full((2, 3), np.nan))
    assert not v[0] and v[1] and np.isnan(y[0]).all()
    y, v, h = f4(300_000_000, np.array([[5.0] * 3, [np.nan] * 3]))
    assert v[0] and np.allclose(y[0], 5.0) and not v[1]


# ------------------------------------------------------------------------------- buffers
def test_frame_buffer_interpolation_hold_and_order():
    b = FrameBuffer(2, capacity=8)
    t0 = 1_000_000_000
    for k in (0, 2, 1, 3):                                  # out of order arrival
        kp = np.array([[k * 10.0, 0.0, 0.9], [0.0, k * 10.0, 0.5 + 0.1 * k]], np.float32)
        b.push(t0 + k * 16_666_667, kp, t0 + k * 16_666_667 + 20_000_000)
    assert len(b) == 4 and b.fps == pytest.approx(60.0, rel=1e-3)
    out, info = b.sample(t0 + int(1.5 * 16_666_667))
    assert info.mode == "interp"
    np.testing.assert_allclose(out[:, :2], [[15.0, 0.0], [0.0, 15.0]], atol=1e-4)
    np.testing.assert_allclose(out[:, 2], [0.9, 0.6], atol=1e-6)    # min(conf0, conf1)
    out, info = b.sample(t0 + 3 * 16_666_667 + 10_000_000)          # after the newest: hold
    assert info.mode == "hold" and not info.stale
    np.testing.assert_allclose(out[:, 2], np.array([0.9, 0.8]) * 0.7, atol=1e-6)
    # beyond one frame: a stale hold whose confidence decays (x 0.7 -> x 0.35 at 2.5 frames)
    out, info = b.sample(t0 + 3 * 16_666_667 + 20_000_000)
    a = (20_000_000 - 16_666_667) / (2.5 * 16_666_667 - 16_666_667)
    assert info.mode == "hold" and info.stale and info.conf_factor == pytest.approx(0.7 * (1 - 0.5 * a))
    np.testing.assert_allclose(out[:, 2], np.array([0.9, 0.8]) * 0.7 * (1 - 0.5 * a), atol=1e-6)
    out, info = b.sample(t0 + 3 * 16_666_667 + 42_000_000)          # > 2.5 frames after: nothing
    assert out is None and info.mode == "none"
    out, info = b.sample(t0 - 1)                                     # before the oldest
    assert out is None
    # a regular phone: interpolation across up to 3.5 frames (two lost frames), not across 4
    b2 = FrameBuffer(1)
    for k in list(range(40)) + [43, 46]:                             # frames 40..42 and 44, 45 lost
        b2.push(16_666_667 * k, np.array([[k, 0, 1]], np.float32), 0)
    assert b2.fps == pytest.approx(60.0, rel=1e-3) and b2.interval_hi_ns == pytest.approx(16_666_667, rel=1e-3)
    out, info = b2.sample(16_666_667 * 45)                           # gap 43 -> 46 of 3 frames
    assert info.mode == "interp" and out[0, 0] == pytest.approx(45.0, abs=1e-3)
    out, info = b2.sample(16_666_667 * 41)                           # gap 39 -> 43 of 4 frames > 3.5
    assert info.mode == "hold" and info.stale                        # 2 frames after frame 39: held
    assert b2.sample(16_666_667 * 42)[0] is None                     # 3 frames after frame 39: nothing
    assert b2.sample(16_666_667 * 39 + 5_000_000)[1].mode == "hold"
    out, info = b2.sample(16_666_667 * 6 + 8_333_333)
    assert info.mode == "interp" and out[0, 0] == pytest.approx(6.5, abs=1e-3)
    assert b2.latency_percentile(90) is not None


def test_ring_trims_horizon_and_capacity():
    b = FrameBuffer(1, capacity=16, horizon_ns=200_000_000)
    for k in range(100):
        b.push(k * 16_666_667, np.zeros((1, 3), np.float32), k * 16_666_667)
    assert len(b) <= 16 and b.latest_ns == 99 * 16_666_667
    b.push(10 * 16_666_667, np.zeros((1, 3), np.float32), 0)         # far too late
    assert b.frames_dropped_late >= 1


def test_delay_controller_adapts_with_bounds():
    d = DelayController(min_ms=15, max_ms=150, margin_ms=5, initial_ms=40, rise_tau_s=0.25, fall_tau_s=3.0)
    t = 0
    for _ in range(120):                   # 2 s at 60 Hz with 30 ms latency
        t += 16_666_667
        d.update(t, [30e6, 12e6])
    assert d.delay_ns / 1e6 == pytest.approx(35.0, abs=0.5)
    for _ in range(60):                    # 1 s of 100 ms latency: rises quickly
        t += 16_666_667
        d.update(t, [100e6])
    assert d.delay_ns / 1e6 > 100.0
    for _ in range(60):                    # latency back to 5 ms: falls slowly
        t += 16_666_667
        d.update(t, [5e6])
    assert 60.0 < d.delay_ns / 1e6 < 105.0
    for _ in range(3000):
        t += 16_666_667
        d.update(t, [1e6])
    assert d.delay_ns / 1e6 == pytest.approx(15.0, abs=0.1)        # clamped at the minimum
    d.update(t + 16_666_667, [500e6])
    for _ in range(600):
        t += 16_666_667
        d.update(t, [500e6])
    assert d.delay_ns / 1e6 == pytest.approx(150.0, abs=0.1)       # clamped at the maximum


def test_sync_buffers_and_stats():
    sb = SyncBuffers(2)
    sb.push("a", 1_000, np.zeros((2, 3), np.float32), 21_000_000)
    sb.push("b", 2_000, np.zeros((2, 3), np.float32), 32_000_000)
    assert set(sb.stats(40_000_000)) == {"a", "b"}
    delay = sb.update_delay(40_000_000)
    assert 15_000_000 <= delay <= 150_000_000
    assert sb.sample("zz", 0)[0] is None
    sb.remove("a")
    assert set(sb.buffers) == {"b"}


# ------------------------------------------------------------------------------- calibration
def test_calibration_store_roundtrip(tmp_path):
    cams = H.make_cameras(3, seed=4)
    cal = H.make_calibration(cams)
    p = tmp_path / "calibration.json"
    cal.save(p)
    d = json.loads(p.read_text())
    assert d["version"] == 1 and d["board"] == {"cols": 7, "rows": 5, "square_m": 0.11, "marker_m": 0.082,
                                                "dictionary": "DICT_4X4_50"}
    assert set(d["cameras"][0]) == {"device_id", "name", "image_size", "K", "dist", "R", "t",
                                    "intrinsics_rms_px", "extrinsics_rms_px"}
    assert d["world"] == {"method": "board_floor", "floor_z": 0.0}
    back = Calibration.load(p)
    assert back.created == cal.created and back.board == BoardConfig()
    for a, b in zip(cams, back.cameras):
        np.testing.assert_allclose(a.K, b.K)
        np.testing.assert_allclose(a.R, b.R)
        np.testing.assert_allclose(a.t, b.t)
        np.testing.assert_allclose(a.dist, b.dist)
        assert b.image_size == (1280, 720)
    assert back.by_device(cams[1].device_id.upper()).name == "Cam 1"
    assert back.by_device("nope") is None
    bad = dict(d)
    bad["cameras"] = [dict(d["cameras"][0], R=[[1, 0, 0], [0, 1, 0], [0, 0, 2]])]
    with pytest.raises(ValueError):
        Calibration.from_json(bad)
    with pytest.raises(ValueError):
        Calibration.from_json({**d, "cameras": d["cameras"] + d["cameras"][:1]})


def test_camera_project_undistort_center():
    import cv2
    cam = H.make_cameras(1, seed=6)[0]
    rng = np.random.default_rng(7)
    X = rng.uniform([-1, -1, 0], [1, 1, 2], (200, 3))
    uv = cam.project(X)
    ref, _ = cv2.projectPoints(X, cv2.Rodrigues(cam.R)[0], cam.t, cam.K, cam.dist)
    np.testing.assert_allclose(uv, ref.reshape(-1, 2), atol=1e-6)
    xn = cam.undistort_norm(uv)
    Xc = cam.to_camera(X)
    np.testing.assert_allclose(xn, Xc[:, :2] / Xc[:, 2:], atol=1e-9)
    np.testing.assert_allclose(cam.center_w @ cam.R.T + cam.t, 0, atol=1e-12)
    assert np.isnan(cam.project(np.array([cam.center_w - 2 * cam.R[2]]))).all()   # behind the camera
    c2 = CameraCalib("ab", "x", (10, 10), np.eye(3), [0.1], np.eye(3), np.zeros(3))
    assert c2.dist.shape == (5,) and c2.dist[0] == 0.1


def test_package_version():
    assert __version__ == "0.1.0"
