"""Rotation solver (SPEC 7.6): FK round trip, clamps, decay, proportions, foot contact + IK."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kifive_hub import layouts as Lay
from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.face import deform_face
from kifive_hub.solver import PoseSolver, SolverConfig, frame_from, rot_between

import synth_helpers as H

B = S.BONE_INDEX
NO_IK = SolverConfig(foot_ik=False)


def _child_dir(bone: int) -> np.ndarray | None:
    """Rest direction of a bone toward its (first) child joint / tip, None for leaves w/o tip."""
    name = S.BONES[bone]
    kids = [k for k, p in enumerate(S.PARENTS) if p == bone]
    if name.startswith(("thumb_03", "index_03", "middle_03", "ring_03", "pinky_03")):
        f = name.split("_")[0]
        tip = S.REST_TIPS_W[f"{f}_tip_{name[-1]}"]
        d = tip - S.REST_POS_W[bone]
    elif name.startswith("hand_"):
        d = S.REST_POS_W[B[f"middle_01_{name[-1]}"]] - S.REST_POS_W[bone]
    elif name.startswith("spine_05"):
        d = S.REST_POS_W[B["neck_01"]] - S.REST_POS_W[bone]
    elif name in ("pelvis",):
        d = S.REST_POS_W[B["spine_01"]] - S.REST_POS_W[bone]
    elif kids:
        d = S.REST_POS_W[kids[0]] - S.REST_POS_W[bone]
    else:
        return None
    return d / np.linalg.norm(d)


SOLVED = [b for b in range(64) if S.BONES[b] not in ("root",) and "metacarpal" not in S.BONES[b]
          and not S.BONES[b].startswith("ball_")]


@pytest.mark.parametrize("layout", [Lay.COCO_WHOLEBODY, Lay.HALPE26])
def test_round_trip_random_poses(layout):
    rng = np.random.default_rng(42)
    worst_dir, worst_rot = 0.0, 0.0
    for _trial in range(25):
        L = H.random_locals(rng)
        gr, gp = H.pose_from_locals(L, (rng.uniform(-1, 1), rng.uniform(-1, 1), 1.0))
        kp = H.keypoints(layout, gr, gp)
        sol = PoseSolver(layout, NO_IK)
        res = sol.solve(0, kp, np.ones(len(kp), bool))
        assert res.observed[[B["pelvis"], B["spine_05"], B["upperarm_l"], B["calf_r"], B["foot_l"]]].all()
        for b in SOLVED:
            if layout.id == 2 and any(f in S.BONES[b] for f in ("hand", "thumb", "index", "middle", "ring", "pinky")):
                continue    # no hand keypoints in Halpe-26
            d0 = _child_dir(b)
            if d0 is not None:
                a = math.degrees(np.arccos(np.clip(np.dot(Q.rotate(res.global_rot[b], d0),
                                                          Q.rotate(gr[b], d0)), -1, 1)))
                worst_dir = max(worst_dir, a)
                assert a < 2.0, (S.BONES[b], a)
            if layout.id == 2 and S.BONES[b].startswith("lowerarm"):
                continue    # forearm twist needs hand keypoints (Halpe: elbow-hinge fallback)
            ang = math.degrees(Q.angle_between(res.global_rot[b], gr[b]))
            worst_rot = max(worst_rot, ang)
            assert ang < 10.0, (S.BONES[b], ang)            # twist (and everything else) recovered
        # FK positions agree too (standard proportions, same pelvis translation)
        np.testing.assert_allclose(res.global_pos[B["pelvis"]], gp[B["pelvis"]], atol=1e-9)
        assert np.abs(res.global_pos - gp).max() < 0.01 or layout.id == 2
    print(f"layout {layout.id}: worst direction error {worst_dir:.4f} deg, worst rotation error {worst_rot:.4f} deg")


def test_round_trip_with_noise_is_stable():
    rng = np.random.default_rng(5)
    L = H.random_locals(rng)
    gr, gp = H.pose_from_locals(L)
    kp = H.keypoints(Lay.COCO_WHOLEBODY, gr, gp)
    sol = PoseSolver(Lay.COCO_WHOLEBODY, NO_IK)
    errs = []
    for t in range(30):
        noisy = kp + rng.normal(0, 0.003, kp.shape)
        res = sol.solve(t * 16_666_667, noisy, np.ones(133, bool))
        for b in (B["upperarm_l"], B["lowerarm_r"], B["thigh_l"], B["calf_r"], B["head"], B["pelvis"]):
            errs.append(math.degrees(Q.angle_between(res.global_rot[b], gr[b])))
    assert np.median(errs) < 4.0 and max(errs) < 15.0


def test_rest_pose_gives_identity():
    km = S.keypoint_model(Lay.COCO_WHOLEBODY)
    sol = PoseSolver(Lay.COCO_WHOLEBODY)
    res = sol.solve(0, km.rest_w.copy(), np.ones(133, bool))
    assert np.degrees(Q.angle(res.local_rot)).max() < 1e-4
    np.testing.assert_allclose(res.global_pos, S.REST_POS_W, atol=1e-6)
    assert res.contacts == (True, True)          # standing on the floor


def test_finger_clamps_and_hinges():
    L = Q.identity(64)
    # impossible finger pose: index_02 with twist and sideways bend, index_01 hyper-flexed
    d0, e3, a = H._finger_axes("index_02_l")
    L[B["index_02_l"]] = Q.mul(Q.from_axis_angle(d0, math.radians(40)), Q.from_axis_angle(e3, math.radians(30)))
    d0, e3, a = H._finger_axes("index_01_l")
    L[B["index_01_l"]] = Q.from_axis_angle(a, math.radians(150))
    d0, e3, a = H._finger_axes("thumb_01_r")
    L[B["thumb_01_r"]] = Q.from_axis_angle(e3, math.radians(80))
    gr, gp = H.pose_from_locals(L)
    kp = H.keypoints(Lay.COCO_WHOLEBODY, gr, gp)
    res = PoseSolver(Lay.COCO_WHOLEBODY, NO_IK).solve(0, kp, np.ones(133, bool))
    # index_02 became a pure hinge about the flexion axis
    d0, e3, a = H._finger_axes("index_02_l")
    q = res.local_rot[B["index_02_l"]]
    rv = Q.to_rotvec(q)
    assert np.linalg.norm(rv - np.dot(rv, a) * a) < 1e-6
    assert math.degrees(np.dot(rv, a)) <= 110 + 1e-6
    # index_01 flexion clamped to 100 deg
    d0, e3, a = H._finger_axes("index_01_l")
    v = Q.rotate(res.local_rot[B["index_01_l"]], d0)
    assert math.degrees(math.acos(np.clip(np.dot(v, d0), -1, 1))) == pytest.approx(100.0, abs=0.1)
    # thumb abduction clamped to 45 deg
    d0, e3, a = H._finger_axes("thumb_01_r")
    v = Q.rotate(res.local_rot[B["thumb_01_r"]], d0)
    assert math.degrees(math.acos(np.clip(np.dot(v, d0), -1, 1))) == pytest.approx(45.0, abs=0.1)


def test_missing_inputs_decay_to_rest():
    layout = Lay.COCO_WHOLEBODY
    L = Q.identity(64)
    hinge = np.cross([1.0, 0, 0], [0, -1.0, 0])
    L[B["lowerarm_l"]] = Q.from_axis_angle(hinge, math.radians(90))
    gr, gp = H.pose_from_locals(L)
    kp = H.keypoints(layout, gr, gp)
    sol = PoseSolver(layout, NO_IK)
    valid = np.ones(133, bool)
    r0 = sol.solve(0, kp, valid)
    a0 = math.degrees(Q.angle(r0.local_rot[B["lowerarm_l"]]))
    assert a0 == pytest.approx(90.0, abs=0.5)
    valid2 = valid.copy()
    valid2[layout.idx("left_wrist")] = False
    valid2[layout.idx("left_hand_0")] = False                # wrist fully missing
    angles = []
    for t_ms in [0, 100, 250, 400, 500, 700]:
        r = sol.solve(int((t_ms + 16) * 1e6), kp, valid2)
        assert not r.observed[B["lowerarm_l"]]
        angles.append(math.degrees(Q.angle(r.local_rot[B["lowerarm_l"]])))
    assert angles[0] == pytest.approx(90.0, abs=0.5)
    assert angles[2] == pytest.approx(45.0, abs=3.0)       # halfway at 250 ms
    assert angles[-1] < 1e-3 and angles[-2] < 1e-3
    assert all(x >= y - 1e-9 for x, y in zip(angles, angles[1:]))
    # observation returns -> immediately back
    r = sol.solve(int(800e6), kp, valid)
    assert math.degrees(Q.angle(r.local_rot[B["lowerarm_l"]])) == pytest.approx(90.0, abs=0.5)


def test_ill_conditioned_secondary_keeps_twist():
    """Straight arm: the bend hint is degenerate -> twist from the previous frame."""
    layout = Lay.COCO_WHOLEBODY
    L = Q.identity(64)
    twist = Q.from_axis_angle([1.0, 0, 0], math.radians(60))
    hinge = np.cross([1.0, 0, 0], [0, -1.0, 0])
    L[B["upperarm_l"]] = twist
    L[B["lowerarm_l"]] = Q.from_axis_angle(hinge, math.radians(45))
    gr, gp = H.pose_from_locals(L)
    sol = PoseSolver(layout, NO_IK)
    valid = np.ones(133, bool)
    r1 = sol.solve(0, H.keypoints(layout, gr, gp), valid)
    assert math.degrees(Q.angle_between(r1.global_rot[B["upperarm_l"]], gr[B["upperarm_l"]])) < 0.1
    L[B["lowerarm_l"]] = Q.identity()                      # straighten the elbow
    gr2, gp2 = H.pose_from_locals(L)
    kp2 = H.keypoints(layout, gr2, gp2)
    kp2[[layout.idx("left_hand_5"), layout.idx("left_hand_17"), layout.idx("left_hand_9")]] = np.nan
    v2 = np.all(np.isfinite(kp2), axis=1)
    r2 = sol.solve(16_666_667, kp2, v2)
    # twist of the upper arm is held at 60 deg instead of flipping to an arbitrary value
    assert math.degrees(Q.angle_between(r2.global_rot[B["upperarm_l"]], gr2[B["upperarm_l"]])) < 0.5


def test_standard_and_actor_proportions():
    layout = Lay.COCO_WHOLEBODY
    scale = 1.1
    L = H.random_locals(np.random.default_rng(8), amount=0.3)
    off = S.rest_local_offsets() * scale
    gr, gp = H.pose_from_locals(L, (0.2, 0.4, 0.95 * scale), off)
    kp = S.keypoints_from_pose(gr, gp, layout, marker_scale=scale)
    props = S.measure_segments(kp, np.ones(133, bool), layout)
    assert props["thigh"] == pytest.approx(0.43 * scale, rel=1e-6)
    assert S.leg_length(props) == pytest.approx(0.86 * scale)
    std = PoseSolver(layout, SolverConfig(foot_ik=False, proportions_mode="standard")).solve(0, kp, np.ones(133, bool), props)
    np.testing.assert_allclose(std.global_pos[B["pelvis"]], np.array([0.2, 0.4, 0.95 * scale]) / scale, atol=1e-9)
    np.testing.assert_allclose(std.local_pos[B["calf_l"]], S.REST_OFFSETS[B["calf_l"]])
    assert std.root_scale == pytest.approx(1 / scale)
    act = PoseSolver(layout, SolverConfig(foot_ik=False, proportions_mode="actor")).solve(0, kp, np.ones(133, bool), props)
    np.testing.assert_allclose(act.global_pos[B["pelvis"]], [0.2, 0.4, 0.95 * scale], atol=1e-9)
    np.testing.assert_allclose(act.local_pos[B["calf_l"]], S.REST_OFFSETS[B["calf_l"]] * scale, atol=1e-9)
    # actor mode reproduces the actor's joint positions
    for b in ("hand_l", "foot_r", "head", "calf_l"):
        assert np.linalg.norm(act.global_pos[B[b]] - gp[B[b]]) < 0.02, b
    for b in range(64):
        assert math.degrees(Q.angle_between(std.global_rot[b], act.global_rot[b])) < 1e-6


def test_foot_contact_lock_and_two_bone_ik():
    """A planted foot whose observation slides is held at its touchdown position by IK."""
    layout = Lay.COCO_WHOLEBODY
    sol = PoseSolver(layout, SolverConfig(foot_ik=True))
    L = Q.identity(64)
    gr, gp = H.pose_from_locals(L)
    kp0 = H.keypoints(layout, gr, gp)
    valid = np.ones(133, bool)
    dt = 16_666_667
    res = sol.solve(0, kp0, valid)
    assert res.contacts == (True, True)
    lock_l = res.global_pos[B["foot_l"]].copy()
    contacts, foot_l, err_ik = [], [], []
    for k in range(1, 40):
        kp = kp0.copy()
        # observation drifts slowly (2 cm sideways over 40 frames, below the contact speed)
        drift = np.array([0.0005 * k, 0.0, 0.0])
        left = [layout.idx(n) for n in ("left_knee", "left_ankle", "left_big_toe", "left_small_toe", "left_heel")]
        kp[left] += drift
        res = sol.solve(k * dt, kp, valid)
        contacts.append(res.contacts[0])
        foot_l.append(res.global_pos[B["foot_l"]].copy())
        # leg chain consistency: calf/foot positions follow from the IK rotations and offsets
        G = Q.to_matrix(res.global_rot)
        knee = res.global_pos[B["thigh_l"]] + G[B["thigh_l"]] @ res.local_pos[B["calf_l"]]
        err_ik.append(np.linalg.norm(knee - res.global_pos[B["calf_l"]]))
    assert all(contacts)
    assert np.linalg.norm(foot_l[-1] - lock_l) < 2e-3          # locked despite 2 cm drift
    assert max(err_ik) < 1e-9
    # lift the foot by flexing hip and knee (consistent FK pose): contact released, then the leg
    # follows the observation again (blend-out over 0.15 s)
    t = 40 * dt
    zs = []
    for k in range(30):
        t += dt
        f = min(1.0, (k + 1) / 15.0)
        L2 = Q.identity(64)
        L2[B["thigh_l"]] = Q.from_axis_angle([1.0, 0, 0], math.radians(-40 * f))
        L2[B["calf_l"]] = Q.from_axis_angle([1.0, 0, 0], math.radians(80 * f))
        g2, p2 = H.pose_from_locals(L2)
        res = sol.solve(t, H.keypoints(layout, g2, p2), valid)
        zs.append(res.global_pos[B["foot_l"]][2])
    assert res.contacts[0] is False and res.contacts[1] is True
    np.testing.assert_allclose(res.global_pos[B["foot_l"]], p2[B["foot_l"]], atol=1e-6)
    assert zs[-1] > 0.25


def test_pelvis_lowered_when_leg_cannot_reach():
    layout = Lay.COCO_WHOLEBODY
    sol = PoseSolver(layout, SolverConfig(foot_ik=True))
    gr, gp = H.pose_from_locals(Q.identity(64))
    kp = H.keypoints(layout, gr, gp)
    valid = np.ones(133, bool)
    sol.solve(0, kp, valid)
    # the hips rise by 3 cm (noise) while the feet stay planted
    kp2 = kp.copy()
    upper = [i for i, n in enumerate(layout.names) if not any(s in n for s in ("knee", "ankle", "toe", "heel"))]
    kp2[upper, 2] += 0.03
    res = sol.solve(16_666_667, kp2, valid)
    assert res.contacts == (True, True)
    assert res.global_pos[B["pelvis"], 2] == pytest.approx(0.95, abs=2e-3)   # lowered back so the legs reach
    np.testing.assert_allclose(res.global_pos[B["foot_l"]], S.REST_POS_W[B["foot_l"]], atol=2e-3)


def test_helpers():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 3))
    b = rng.normal(size=(20, 3))
    R = rot_between(a, b)
    ra = np.einsum("nij,nj->ni", R, a / np.linalg.norm(a, axis=1, keepdims=True))
    np.testing.assert_allclose(ra, b / np.linalg.norm(b, axis=1, keepdims=True), atol=1e-12)
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), np.tile(np.eye(3), (20, 1, 1)), atol=1e-12)
    R = rot_between(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]))
    np.testing.assert_allclose(R @ [1.0, 0, 0], [-1.0, 0, 0], atol=1e-12)
    F = frame_from(a, b)
    np.testing.assert_allclose(F @ np.swapaxes(F, 1, 2), np.tile(np.eye(3), (20, 1, 1)), atol=1e-12)
    assert np.allclose(np.linalg.det(F), 1.0)


def test_head_ignores_jaw_opening():
    """The head direction is anchored on the nose base (rigid with the skull), not on the lips: a
    talking actor's head and neck must not nod with the jaw (SPEC 7.6)."""
    layout = Lay.COCO_WHOLEBODY
    gr, gp = H.pose_from_locals(Q.identity(64))
    X0 = H.keypoints(layout, gr, gp)
    f0 = layout.idx("face_0")
    valid = np.ones(layout.num_kpts, bool)
    for jaw in (0.3, 1.0):
        X = X0.copy()
        X[f0:f0 + 68] = deform_face(X0[f0:f0 + 68], jaw_open=jaw, pucker=jaw, smile_l=jaw)
        res = PoseSolver(layout).solve(0, X, valid)
        for b in ("head", "neck_01", "neck_02"):
            assert math.degrees(Q.angle(res.global_rot[B[b]])) < 0.5, (jaw, b)


def test_release_blends_out_the_lock_offset():
    """A planted foot swept away quickly: after the release the IK correction fades from the offset
    at release to zero (it must not lag behind the moving foot by more than that offset)."""
    layout = Lay.COCO_WHOLEBODY
    sol = PoseSolver(layout, SolverConfig(foot_ik=True))
    leg = float(np.linalg.norm(S.REST_POS_W[B["foot_l"]] - S.REST_POS_W[B["thigh_l"]]))
    valid = np.ones(layout.num_kpts, bool)
    contacts, gaps = [], []
    for k in range(60):
        x = 0.0 if k < 20 else min(0.4, 0.025 * (k - 20))            # 1.5 m/s outward from tick 20
        L = Q.identity(64)
        L[B["thigh_l"]] = Q.from_axis_angle([0.0, 1.0, 0.0], -math.asin(x / leg))
        gr, gp = H.pose_from_locals(L)
        res = sol.solve(k * 16_666_667, H.keypoints(layout, gr, gp), valid)
        contacts.append(res.contacts[0])
        gaps.append(float(np.linalg.norm(res.global_pos[B["foot_l"]] - gp[B["foot_l"]])))
    assert contacts[19] and not contacts[-1]
    rel = contacts.index(False, 20)
    blend = gaps[rel:rel + 10]                                        # 0.15 s at 60 Hz
    assert gaps[rel] < 0.06
    assert all(b <= a + 1e-6 for a, b in zip(blend, blend[1:])), np.round(blend, 3)
    assert gaps[rel + 10] < 1e-3
