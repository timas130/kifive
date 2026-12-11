"""Calibration building blocks: OpenCV compatibility, detection, synthetic rendering, intrinsics,
extrinsics, grouping, world frame and keypoint refinement (fast: mostly projected detections)."""

from __future__ import annotations

import copy
import math

import cv2
import numpy as np
import pytest

from kifive_hub.calibration import cvcompat
from kifive_hub.calibration import synth as S
from kifive_hub.calibration.detect import (
    BoardDetection,
    board_object_points,
    detect_board,
    solve_board_pose,
)
from kifive_hub.calibration.extrinsics import (
    ExtrinsicsError,
    SyncGroup,
    calibrate_extrinsics,
    estimate_static_board_pose,
    group_synchronised,
)
from kifive_hub.calibration.geometry import (
    inv_T,
    make_T,
    robust_mean_T,
    rot_angle_deg,
    to_T,
)
from kifive_hub.calibration.intrinsics import (
    IntrinsicsError,
    ViewSelector,
    calibrate_intrinsics,
    camera_matrix_from_hint,
    coverage_grid,
)
from kifive_hub.calibration.refine import (
    baseline_length,
    refine_with_keypoints,
    triangulate_dlt_batch,
)
from kifive_hub.calibration.store import BoardConfig, Calibration, CameraCalib
from kifive_hub.calibration.world import (
    WorldFrameError,
    fit_floor_plane,
    transform_calibration,
    up_hint_from_upright,
    world_from_camera0,
    world_from_floor_board,
    world_from_floor_points,
)

CFG = BoardConfig()


def _det(cam, T_cb, rng, noise=0.1, dropout=0.0, margin=5.0):
    ids, uv, obj = S.board_corners_px(CFG, cam.K, cam.dist, T_cb[:3, :3], T_cb[:3, 3], cam.image_size, margin)
    keep = rng.random(len(ids)) >= dropout
    uv = uv + rng.normal(0, noise, uv.shape)
    return BoardDetection(ids[keep], uv[keep], obj[keep], tuple(cam.image_size))


# ----------------------------------------------------------------------------------- cvcompat
def test_cvcompat_versions_and_bias():
    assert cvcompat.cv_version("4.14.0") == (4, 14, 0)
    assert cvcompat.cv_version("5.1.0-dev") == (5, 1, 0)
    assert cvcompat.charuco_bias_px((4, 13, 0)) == 0.5
    assert cvcompat.charuco_bias_px((4, 10, 0)) == 0.5
    assert cvcompat.charuco_bias_px((4, 14, 0)) == 0.0
    assert cvcompat.charuco_bias_px((5, 1, 0)) == 0.0
    assert cvcompat.CV_VERSION >= (4, 14, 0)


def test_cvcompat_shapes_and_undistort():
    c, i = cvcompat.normalize_charuco(np.zeros((5, 1, 2), np.float32), np.arange(5).reshape(5, 1))
    assert c.shape == (5, 2) and i.shape == (5,) and i.dtype == np.int32
    c, i = cvcompat.normalize_charuco(None, None)
    assert c.shape == (0, 2) and i.shape == (0,)
    assert cvcompat.count_markers(None) == 0 and cvcompat.count_markers([]) == 0
    assert cvcompat.count_markers(np.arange(3).reshape(3, 1)) == 3
    with pytest.raises(ValueError):
        cvcompat.get_dictionary("DICT_1X1_1")
    assert cvcompat.get_dictionary("4x4_50") is not None
    cam = S.make_rig(1, seed=3)[0]
    rng = np.random.default_rng(0)
    xn = rng.uniform(-0.6, 0.6, (200, 2))
    uv, _ = cv2.projectPoints(np.hstack([xn, np.ones((200, 1))]), np.zeros(3), np.zeros(3), cam.K, cam.dist)
    np.testing.assert_allclose(cvcompat.undistort_points(uv.reshape(-1, 2), cam.K, cam.dist), xn, atol=1e-9)
    np.testing.assert_allclose(cam.undistort_norm(uv.reshape(-1, 2)), xn, atol=1e-9)     # store.py uses it too


def test_robust_mean_rejects_outliers():
    rng = np.random.default_rng(1)
    T = to_T([0.3, -0.2, 0.1], [0.5, 0.2, 2.0])
    Ts = [T @ to_T(rng.normal(0, 0.002, 3), rng.normal(0, 0.002, 3)) for _ in range(20)]
    Ts += [to_T([2.0, 0, 0], [3, 3, 3]), to_T([0.3, -0.2, 1.2], [0.5, 0.2, 2.0])]
    Tm, inl = robust_mean_T(Ts)
    assert inl[:20].all() and not inl[20:].any()
    assert rot_angle_deg(Tm[:3, :3], T[:3, :3]) < 0.1 and np.linalg.norm(Tm[:3, 3] - T[:3, 3]) < 0.002


# ----------------------------------------------------------------------------------- detection + synth
def test_rendered_detection_matches_ground_truth_subpixel():
    cam = S.make_rig(1, seed=11)[0]
    errs = []
    for k, T in enumerate(S.intrinsics_board_poses(CFG, cam, n=6, seed=4)):
        img = S.render_board_view(CFG, cam.K, cam.dist, cam.image_size, T[:3, :3], T[:3, 3],
                                  rng=np.random.default_rng(k))
        det = detect_board(img, CFG)
        assert det is not None and len(det) >= 6
        assert det.corners.shape == (len(det), 2) and det.ids.dtype == np.int32
        ids, uv, obj = S.board_corners_px(CFG, cam.K, cam.dist, T[:3, :3], T[:3, 3])
        gt = dict(zip(ids.tolist(), uv))
        errs += [np.linalg.norm(c - gt[i]) for i, c in zip(det.ids.tolist(), det.corners)]
        np.testing.assert_allclose(det.obj_points, board_object_points(CFG, det.ids))
        pose = solve_board_pose(det, cam.K, cam.dist)
        assert rot_angle_deg(pose.T[:3, :3], T[:3, :3]) < 0.2
        assert np.linalg.norm(pose.T[:3, 3] - T[:3, 3]) < 0.003
    assert np.mean(errs) < 0.08 and np.max(errs) < 0.4


def test_detect_none_and_cv_board_and_json():
    assert detect_board(np.full((480, 640), 128, np.uint8), CFG) is None
    assert detect_board(np.zeros((0, 0), np.uint8), CFG) is None
    from kifive_hub.calibration.board import board_image, make_board
    img = cv2.copyMakeBorder(board_image(CFG, 60), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    d1 = detect_board(img, make_board(CFG))                 # raw cv2.aruco.CharucoBoard accepted
    d2 = detect_board(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), CFG)
    assert d1 is not None and d2 is not None and len(d1) == len(d2) == 24
    rt = BoardDetection.from_json(d2.to_json())
    np.testing.assert_array_equal(rt.ids, d2.ids)
    np.testing.assert_allclose(rt.corners, d2.corners)
    assert rt.image_size == d2.image_size


def test_solve_board_pose_drops_outlier_corners():
    cam = S.make_rig(1, seed=12)[0]
    rng = np.random.default_rng(3)
    T = S.intrinsics_board_poses(CFG, cam, n=1, seed=9)[0]
    det = _det(cam, T, rng, noise=0.05)
    det.corners[3] += [12.0, -9.0]
    pose = solve_board_pose(det, cam.K, cam.dist)
    assert pose.inliers is not None and not pose.inliers[3] and pose.inliers.sum() == len(det) - 1
    assert pose.rms_px < 0.2
    assert rot_angle_deg(pose.T[:3, :3], T[:3, :3]) < 0.1


def test_render_back_side_and_floor_pose():
    cam = S.make_rig(1, seed=2)[0]
    T_wb = S.floor_board_pose((0.1, -0.2, 0.0), 30.0)
    np.testing.assert_allclose(T_wb[:3, :3] @ [0, 0, -1.0], [0, 0, 1.0], atol=1e-12)     # printed face up
    # a board facing away from the camera renders no detectable pattern
    T_cb = make_T(cam.R, cam.t) @ S.board_pose_facing(CFG, [0, 0, 1.0], -(cam.center_w - [0, 0, 1.0]))
    img = S.render_board_view(CFG, cam.K, cam.dist, cam.image_size, T_cb[:3, :3], T_cb[:3, 3], noise_sigma=0)
    assert detect_board(img, CFG) is None


# ----------------------------------------------------------------------------------- intrinsics
def _intrinsics_views(cam, n=30, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    return [_det(cam, T, rng, noise=noise) for T in S.intrinsics_board_poses(CFG, cam, n=n, seed=seed)]


def test_intrinsics_from_views_with_outlier_rejection():
    cam = S.make_rig(1, seed=21)[0]
    views = _intrinsics_views(cam, n=30, seed=2)
    rng = np.random.default_rng(7)
    bad = [copy.deepcopy(views[0]), copy.deepcopy(views[1])]
    for b in bad:
        b.corners = b.corners + rng.normal(0, 6.0, b.corners.shape)
    res = calibrate_intrinsics(views + bad + [None], cam.image_size)
    assert set(res.rejected) >= {30, 31}
    assert res.n_views >= 28 and res.rms_px < 0.2
    assert abs(res.K[0, 0] / cam.K[0, 0] - 1) < 0.002 and abs(res.K[1, 1] / cam.K[1, 1] - 1) < 0.002
    assert abs(res.K[0, 2] - cam.K[0, 2]) < 1.5 and abs(res.K[1, 2] - cam.K[1, 2]) < 1.5
    assert abs(res.dist[0] - cam.dist[0]) < 0.01
    assert not res.fix_k3 and res.coverage > 0.8
    j = res.to_json()
    assert j["views_used"] == res.n_views and "std" in j


def test_intrinsics_guess_fix_k3_and_errors():
    cam = S.make_rig(1, seed=22)[0]
    w, h = cam.image_size
    # views only in the image centre -> k3 fixed automatically
    views = [v for v in _intrinsics_views(cam, n=60, seed=3)
             if np.all(np.abs(v.corners - [w / 2, h / 2]) < [0.42 * w, 0.42 * h])]
    assert len(views) >= 8
    hint = [cam.K[0, 0] * 1.03, cam.K[1, 1] * 1.03, w / 2, h / 2, 0.0]
    res = calibrate_intrinsics(views, cam.image_size, K_guess=camera_matrix_from_hint(hint, cam.image_size))
    assert res.fix_k3 and res.dist[4] == 0.0
    assert abs(res.K[0, 0] / cam.K[0, 0] - 1) < 0.01
    with pytest.raises(IntrinsicsError):
        calibrate_intrinsics(views[:3], cam.image_size)
    assert camera_matrix_from_hint(None) is None
    assert camera_matrix_from_hint([0, 0, 1, 1]) is None
    assert camera_matrix_from_hint([1000, 1000, 5000, 360], (1280, 720)) is None
    K = camera_matrix_from_hint([1000, 1001, 640, 360, 0.5])
    assert K[0, 1] == 0.0 and K[1, 1] == 1001


def test_view_selector_duplicates_coverage_and_pose_diversity():
    cam = S.make_rig(1, seed=23)[0]
    rng = np.random.default_rng(0)
    sel = ViewSelector(cam.image_size, K_guess=cam.K)
    T = S.board_pose_facing(CFG, [0.0, 0.0, 1.4], [0, 0, -1.0])            # fronto-parallel, centred
    v1 = _det(cam, T, rng)
    assert sel.consider(v1) == (True, "kept")
    v2 = _det(cam, T @ to_T([0, 0, 0], [0.003, 0.002, 0.0]), rng)          # moved by a few millimetres
    assert sel.consider(v2)[0] is False and sel.rejected["duplicate"] == 1
    centre = np.array([CFG.cols * CFG.square_m / 2, CFG.rows * CFG.square_m / 2, 0])
    Rt = cv2.Rodrigues(np.array([math.radians(25), 0, 0]))[0]
    T_tilt = T @ make_T(np.eye(3), centre) @ make_T(Rt, [0, 0, 0]) @ make_T(np.eye(3), -centre)
    v3 = _det(cam, T_tilt, rng)                                            # same place, tilted 25 deg
    assert np.median(np.linalg.norm(v3.corners[:5] - v1.corners[:5], axis=1)) < sel.dup_px
    assert sel.consider(v3)[0] is True
    few = v1.subset(np.arange(len(v1)) < 8)
    assert sel.consider(few)[0] is False and sel.rejected["few_corners"] == 1
    other = BoardDetection(v1.ids, v1.corners, v1.obj_points, (640, 480))
    assert sel.consider(other)[0] is False
    assert len(sel) == 2
    grid = sel.coverage_counts()
    assert grid.shape == (6, 8) and grid.sum() == len(v1) + len(v3)
    assert 0 < sel.coverage() < 1
    np.testing.assert_array_equal(coverage_grid(sel.views, cam.image_size), grid)


def test_view_selector_max_views_requires_new_coverage():
    cam = S.make_rig(1, seed=24)[0]
    views = _intrinsics_views(cam, n=40, seed=5)
    sel = ViewSelector(cam.image_size, max_views=10)
    for v in views:
        sel.consider(v)
    assert len(sel) == 10
    assert sel.rejected["full"] > 0


# ----------------------------------------------------------------------------------- grouping
def _still_det(shift=0.0, ids=24):
    obj = board_object_points(CFG)[:ids]
    uv = obj[:, :2] * 1000 + 100 + shift
    return BoardDetection(np.arange(ids, dtype=np.int32), uv, obj, (1280, 720))


def test_group_synchronised_tolerance():
    d = _still_det()
    frames = {"a": [(0, d), (250_000_000, _still_det(50)), (500_000_000, _still_det(100))],
              "b": [(5_000_000, d), (300_000_000, _still_det(55)), (510_000_000, _still_det(105))],
              "c": [(14_000_000, d)]}
    groups = group_synchronised(frames, use_still=False)
    assert [sorted(g.dets) for g in groups] == [["a", "b", "c"], ["a", "b"]]
    assert groups[0].max_dt_ns == 14_000_000 and not groups[0].static
    assert group_synchronised(frames, tolerance_ns=4_000_000, use_still=False) == []


def test_group_synchronised_still_board():
    # Board held still: phone a uploads at 0/250/500 ms, phone b at 100/350 ms (never within 15 ms).
    frames = {"a": [(0, _still_det()), (250_000_000, _still_det(0.1)), (500_000_000, _still_det(0.2)),
                    (2_000_000_000, _still_det(80))],
              "b": [(100_000_000, _still_det(3)), (350_000_000, _still_det(3.1)), (1_900_000_000, _still_det(40))]}
    assert group_synchronised(frames, use_still=False) == []
    groups = group_synchronised(frames)
    assert len(groups) == 2 and all(g.static for g in groups)
    # the moving frames (2.0 s / 1.9 s) are not grouped with anything
    assert all(t < 600_000_000 for g in groups for t in [g.t_ns])
    # moving board in b: no still interval -> no static grouping
    frames["b"] = [(100_000_000, _still_det(3)), (350_000_000, _still_det(30))]
    assert group_synchronised(frames) == []


# ----------------------------------------------------------------------------------- extrinsics
def _room_groups(cams, n=40, seed=3, noise=0.3, outlier_frac=0.02):
    rng = np.random.default_rng(seed)
    groups = []
    for T_wb, seen in S.room_board_poses(CFG, cams, n=n, seed=seed):
        g = {}
        for k in seen:
            det = _det(cams[k], make_T(cams[k].R, cams[k].t) @ T_wb, rng, noise=noise, dropout=0.1)
            out = rng.random(len(det)) < outlier_frac
            det.corners[out] += rng.uniform(-15, 15, (int(out.sum()), 2))
            g[cams[k].device_id] = det
        groups.append(g)
    return groups


def _rel_errors(cams, res):
    T0 = make_T(cams[res.ref_index].R, cams[res.ref_index].t)
    out = []
    for i, c in enumerate(cams):
        T_gt = make_T(c.R, c.t) @ inv_T(T0)
        T = res.T_cam_ref[i]
        out.append((rot_angle_deg(T[:3, :3], T_gt[:3, :3]), np.linalg.norm(inv_T(T)[:3, 3] - inv_T(T_gt)[:3, 3])))
    return np.array(out)


def test_extrinsics_four_cameras_robust():
    cams = S.make_rig(4, seed=1)
    groups = _room_groups(cams)
    intr = {c.device_id: (c.K, c.dist) for c in cams}
    ids = [c.device_id for c in cams]
    res = calibrate_extrinsics(groups, intr, device_ids=ids)
    err = _rel_errors(cams, res)
    assert err[:, 0].max() < 0.1 and err[:, 1].max() < 0.005, err
    assert res.rms_px < 0.6 and res.outliers > 0
    assert set(res.per_camera_rms_px) == set(ids) and all(v < 0.6 for v in res.per_camera_rms_px.values())
    assert res.init_rms_px > res.rms_px
    j = res.to_json()
    assert j["ref_device"] == ids[0] and len(j["pair_counts"]) == 4
    # another reference camera gives the same geometry
    res2 = calibrate_extrinsics([SyncGroup(0, g) for g in groups], intr, device_ids=ids, ref=ids[2])
    assert _rel_errors(cams, res2)[:, 1].max() < 0.005


def test_extrinsics_refine_intrinsics_recovers_focal_error():
    cams = S.make_rig(3, seed=4, span_deg=150, start_deg=-150)
    groups = _room_groups(cams, n=30, seed=4, outlier_frac=0.0)
    intr = {c.device_id: (c.K * np.array([[1.01, 1, 1], [1, 1.01, 1], [1, 1, 1]]), c.dist) for c in cams}
    bad = calibrate_extrinsics(groups, intr)
    good = calibrate_extrinsics(groups, intr, refine_intrinsics=True, max_nfev=100)
    assert good.rms_px < bad.rms_px
    for i, c in enumerate(cams):
        assert abs(good.K[i][0, 0] / c.K[0, 0] - 1) < abs(intr[c.device_id][0][0, 0] / c.K[0, 0] - 1)


def test_extrinsics_errors():
    cams = S.make_rig(4, seed=1)
    groups = _room_groups(cams, n=40)
    intr = {c.device_id: (c.K, c.dist) for c in cams}
    ids = list(intr)
    with pytest.raises(ExtrinsicsError, match="no intrinsics"):
        calibrate_extrinsics(groups, {k: v for k, v in list(intr.items())[:2]}, device_ids=ids)
    with pytest.raises(ExtrinsicsError, match="two cameras"):
        calibrate_extrinsics(groups, intr, device_ids=ids[:1])
    # cameras 0/1 and 2/3 never share a board -> disconnected graph
    def only(g, keep):
        return {k: v for k, v in g.items() if k in keep}
    split = [only(g, ids[:2]) for g in groups if set(ids[:2]) <= set(g)] + \
            [only(g, ids[2:]) for g in groups if set(ids[2:]) <= set(g)]
    assert len(split) >= 4
    with pytest.raises(ExtrinsicsError, match="not connected"):
        calibrate_extrinsics(split, intr, device_ids=ids)


def test_static_board_pose_and_world_from_floor():
    cams = S.make_rig(4, seed=5)
    rng = np.random.default_rng(2)
    T_wb = S.floor_board_pose((0.2, -0.1, 0.0), 0.0)
    obs = []
    for k, c in enumerate(cams):
        for _ in range(2):
            det = _det(c, make_T(c.R, c.t) @ T_wb, rng, noise=0.15, margin=0.0)
            if len(det) >= 6:
                obs.append((k, det))
    # a stray detection from a moved board is ignored
    obs.append((0, _det(cams[0], make_T(cams[0].R, cams[0].t) @ T_wb @ to_T([0, 0, 0.3], [0.2, 0, 0]), rng)))
    T_ref_world = [make_T(c.R, c.t) for c in cams]                  # "ref" frame = the true world here
    T_est, info = estimate_static_board_pose(obs, [c.K for c in cams], [c.dist for c in cams], T_ref_world)
    assert info["views_used"] == len(obs) - 1
    assert rot_angle_deg(T_est[:3, :3], T_wb[:3, :3]) < 0.05 and np.linalg.norm(T_est[:3, 3] - T_wb[:3, 3]) < 0.002
    T_new_old = world_from_floor_board(T_est, CFG)
    # board origin -> world origin, board +X -> +X, printed-face normal -> +Z
    np.testing.assert_allclose(T_new_old @ np.r_[0.2, -0.1, 0, 1], [0, 0, 0, 1], atol=2e-3)
    np.testing.assert_allclose(T_new_old[:3, :3] @ [1, 0, 0], [1, 0, 0], atol=1e-3)
    np.testing.assert_allclose(T_new_old[:3, :3] @ [0, 0, 1], [0, 0, 1], atol=1e-3)
    centre = world_from_floor_board(T_wb, CFG, origin="board_center", board_thickness_m=0.01)
    c_w = (T_wb @ np.r_[CFG.cols * CFG.square_m / 2, CFG.rows * CFG.square_m / 2, 0, 1])
    np.testing.assert_allclose(centre @ c_w, [0, 0, 0.01, 1], atol=1e-12)


# ----------------------------------------------------------------------------------- world
def test_world_from_camera0_is_level_z_up():
    T = world_from_camera0(np.eye(4), 1.5)
    np.testing.assert_allclose(T @ [0, 0, 0, 1.0], [0, 0, 1.5, 1])        # camera centre 1.5 m up
    np.testing.assert_allclose(T[:3, :3] @ [0, 0, 1.0], [0, 1, 0])        # optical axis -> +Y
    np.testing.assert_allclose(T[:3, :3] @ [0, -1.0, 0], [0, 0, 1])       # image up -> +Z
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize("theta", [0.0, 90.0, 180.0, 270.0])
def test_world_from_camera0_follows_the_upright_rotation(theta):
    # a level phone whose raw image is turned by its upright rotation (portrait back camera: 90)
    R, _ = S.look_at(np.array([0.0, -3.0, 1.5]), np.array([0.0, 0.0, 1.5]), roll_deg=-theta)
    T = world_from_camera0(np.eye(4), 1.5, upright_deg=theta)
    np.testing.assert_allclose(T[:3, :3] @ R @ [0, 0, 1.0], [0, 0, 1], atol=1e-12)      # true up -> +Z
    np.testing.assert_allclose(T[:3, :3] @ [0, 0, 1.0], [0, 1, 0], atol=1e-12)          # optical axis -> +Y
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    # pitched phones on one side of the volume: "up" from their upright image axes is exact
    cams = [CameraCalib(f"{i:016x}", "", (1280, 720), np.eye(3), np.zeros(5),
                        *S.look_at(np.array([3 * math.sin(a), -3 * math.cos(a), 2.2]), np.zeros(3), roll_deg=-theta))
            for i, a in enumerate(np.radians([-40.0, 0.0, 35.0]))]
    up = up_hint_from_upright(cams, {c.device_id: theta for c in cams})
    np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)
    assert up_hint_from_upright(cams, {}) is None
    # parallel phones: the mean upright "up" (tilted by the pitch, but on the right side)
    up = up_hint_from_upright(cams[1:2] * 2, {cams[1].device_id: theta})
    assert 30.0 < np.degrees(np.arccos(up[2])) < 40.0


def test_floor_from_walking_feet():
    rng = np.random.default_rng(4)
    n = 3000
    xy = rng.uniform(-1.5, 1.5, (n, 2))
    lift = np.where(rng.random(n) < 0.55, 0.0, rng.uniform(0.03, 0.25, n))   # 55 % stance, rest swing
    P = np.column_stack([xy, 0.04 + lift + rng.normal(0, 0.004, n)])        # heel points ~4 cm above the floor
    T_true = to_T([0.05, -0.03, 0.8], [0.3, -0.2, 1.1])                        # some old, tilted frame
    P_old = (P @ T_true[:3, :3].T) + T_true[:3, 3]
    up_old = T_true[:3, :3] @ [0, 0, 1.0]
    n_fit, d, info = fit_floor_plane(P_old, up_old + [0.2, 0, 0])
    assert np.degrees(np.arccos(n_fit @ up_old)) < 0.3 and info["inliers"] > 0.4 * n
    T, info = world_from_floor_points(P_old, up_old, origin="centroid", foot_height_m=0.04)
    Pn = (P_old @ T[:3, :3].T) + T[:3, 3]
    stance = lift == 0
    assert abs(np.median(Pn[stance, 2]) - 0.04) < 0.002     # stance heels 4 cm above the new floor z = 0
    assert abs(np.mean(Pn[stance, 0])) < 0.1 and abs(np.mean(Pn[stance, 1])) < 0.1
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    np.testing.assert_allclose(np.linalg.norm(Pn[1] - Pn[0]), np.linalg.norm(P[1] - P[0]), rtol=1e-9)   # scale kept
    # a fit that explains few points (no floor in the data, or a wrong "up") is an error, not a world
    with pytest.raises(WorldFrameError, match="foot points"):
        fit_floor_plane(rng.uniform(-1, 1, (900, 3)))
    with pytest.raises(WorldFrameError):
        fit_floor_plane(P_old, T_true[:3, :3] @ [1.0, 0, 0])


def test_transform_calibration_preserves_projections():
    cams = S.make_rig(3, seed=6)
    cal = Calibration(cameras=cams, board=CFG, world={"method": "board_floor", "floor_z": 0.0})
    T = to_T([0.1, 0.2, -0.3], [1.0, -2.0, 0.5])
    new = transform_calibration(cal, T, {"method": "feet", "floor_z": 0.0})
    X_old = np.random.default_rng(0).uniform(-1, 1, (50, 3)) + [0, 0, 1]
    X_new = X_old @ T[:3, :3].T + T[:3, 3]
    for a, b in zip(cal.cameras, new.cameras):
        np.testing.assert_allclose(a.project(X_old), b.project(X_new), atol=1e-9)
    assert new.world["method"] == "feet" and cal.world["method"] == "board_floor"


# ----------------------------------------------------------------------------------- refinement
def test_keypoint_refinement_improves_and_keeps_scale():
    rng = np.random.default_rng(5)
    cams = S.make_rig(3, seed=2, radius=3.0, height=1.6)
    gt = Calibration(cameras=cams, board=CFG, world={"method": "board_floor", "floor_z": 0.0})
    F, J = 300, 24
    root = np.clip(np.cumsum(rng.normal(0, 0.02, (F, 3)), 0) * [1, 1, 0], -1, 1)
    X = root[:, None, :] + rng.uniform([-0.3, -0.3, 0.0], [0.3, 0.3, 1.8], (J, 3))[None] + rng.normal(0, 0.05, (F, J, 3))
    kp = np.zeros((3, F, J, 3))
    for c, cam in enumerate(cams):
        p = cam.project(X.reshape(-1, 3)).reshape(F, J, 2)
        conf = np.clip(rng.normal(0.85, 0.12, (F, J)), 0, 1)
        uv = p + rng.normal(0, 1, p.shape) * (1.0 + 4.0 * (1 - conf))[..., None]
        swap = rng.random((F, J)) < 0.03
        uv[swap] += rng.uniform(-60, 60, (int(swap.sum()), 2))
        kp[c, ..., :2], kp[c, ..., 2] = uv, conf
    pert = copy.deepcopy(gt)
    for c in (1, 2):
        cam = pert.cameras[c]
        cen = cam.center_w + rng.normal(0, 0.015, 3)
        cam.R = cv2.Rodrigues(rng.normal(0, math.radians(0.4), 3))[0] @ cam.R
        cam.t = -cam.R @ cen
    L0 = baseline_length([make_T(c.R, c.t) for c in pert.cameras])
    before = max(rot_angle_deg(a.R, b.R) for a, b in zip(pert.cameras, gt.cameras))
    res = refine_with_keypoints(pert, kp)
    after = max(rot_angle_deg(a.R, b.R) for a, b in zip(res.calibration.cameras, gt.cameras))
    assert after < 0.1 and after < before / 10
    assert baseline_length([make_T(c.R, c.t) for c in res.calibration.cameras]) == pytest.approx(L0, rel=1e-9)
    np.testing.assert_allclose(res.calibration.cameras[0].R, pert.cameras[0].R)          # reference camera fixed
    assert res.rms_after_px < res.rms_before_px and len(res.passes) == 4
    # remaining centre error is dominated by the (locked) scale of the perturbed start
    assert max(np.linalg.norm(a.center_w - b.center_w) for a, b in zip(res.calibration.cameras, gt.cameras)) < 0.025


def test_triangulate_dlt_batch():
    cams = S.make_rig(3, seed=8, distort=False)
    X = np.random.default_rng(0).uniform(-0.5, 0.5, (40, 3)) + [0, 0, 1]
    xn = np.stack([((X @ c.R.T + c.t)[:, :2] / (X @ c.R.T + c.t)[:, 2:]) for c in cams])
    w = np.ones((3, 40))
    w[1:, :5] = 0                                        # single view -> NaN
    Xt = triangulate_dlt_batch(xn, w, np.array([c.P for c in cams]))
    assert np.isnan(Xt[:5]).all()
    np.testing.assert_allclose(Xt[5:], X[5:], atol=1e-9)


def test_blas_limit_and_lazy_exports():
    from kifive_hub.calibration.blas import limit_blas_threads
    a = np.random.default_rng(0).normal(size=(200, 200))
    with limit_blas_threads(1):
        with limit_blas_threads(1):                       # re-entrant
            b = a @ a
    np.testing.assert_allclose(b, a @ a, rtol=1e-10)
    import kifive_hub.calibration as C
    assert C.CalibrationSession.__name__ == "CalibrationSession"
    assert callable(C.detect_board) and callable(C.write_pdf)
    with pytest.raises(AttributeError):
        C.does_not_exist  # noqa: B018
