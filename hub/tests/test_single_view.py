"""Bridging dropouts of single views: single-view continuation (triangulation.py), the stale-view
rule (engine.drop_stale_views) and the debounced bone observed flags (engine)."""

from __future__ import annotations

import numpy as np
import pytest

from kifive_hub import layouts as L
from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.engine import EngineConfig, FusionEngine, drop_stale_views
from kifive_hub.triangulation import SingleViewContinuation, Triangulator

import synth_helpers as H

LAYOUT = L.COCO_WHOLEBODY
MS = 1_000_000


def _scene(n_cams: int = 2, step_deg: float = 60.0):
    cams = H.make_cameras(n_cams, step_deg=step_deg, seed=2)
    gr, gp = H.pose_from_locals(Q.identity(64), (0.0, 0.0, 0.95))
    X = H.keypoints(LAYOUT, gr, gp)
    return cams, X


def _ray_distance(cam, X: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Pixel distance between the projection of ``X`` and ``uv`` (0 = on the camera's ray)."""
    return np.linalg.norm(cam.project(X) - uv, axis=1)


def test_continuation_follows_the_ray_at_the_reference_depth():
    cams, X = _scene()
    tri = Triangulator(cams, LAYOUT)
    sv = SingleViewContinuation(tri, max_ms=500.0, conf_factor=0.3, max_dist_m=0.5)
    kp = H.project(cams, X, conf=0.9)
    res = tri(kp)
    assert res.valid.all()
    sv.set_reference(1000 * MS, res.points, res.valid)
    # the actor moves 10 cm sideways (in camera 0's image plane) while camera 1 is out
    R0 = cams[0].R
    side = R0[0]                                                    # camera 0's x axis in the world
    X2 = X + 0.10 * side
    kp2 = H.project(cams, X2, conf=0.9)
    res2 = tri(kp2, np.array([True, False]))
    assert not res2.valid.any()
    single = sv.apply(1100 * MS, res2)
    assert single.all() and res2.valid.all()
    # on camera 0's ray, at the reference depth in camera 0: here exactly the moved point
    assert np.max(_ray_distance(cams[0], res2.points, kp2[0, :, :2])) < 1e-3
    z_ref = (X @ R0.T + cams[0].t)[:, 2]
    z_new = (res2.points @ R0.T + cams[0].t)[:, 2]
    np.testing.assert_allclose(z_new, z_ref, atol=1e-6)
    np.testing.assert_allclose(res2.points, X2, atol=2e-3)
    assert (res2.views == 1).all() and res2.used[0].all() and not res2.used[1].any()
    np.testing.assert_allclose(res2.conf, 0.9 * 0.3, atol=1e-6)


def test_continuation_picks_the_most_confident_view_and_skips_low_confidence():
    cams, X = _scene(3, step_deg=120.0)
    tri = Triangulator(cams, LAYOUT)
    sv = SingleViewContinuation(tri)
    kp = H.project(cams, X, conf=0.9)
    sv.set_reference(0, tri(kp).points, np.ones(len(X), bool))
    kp[0, :, 2] = 0.5
    kp[1, :, 2] = 0.8
    kp[2, :, 2] = 0.0
    kp[1, :10, 2] = 0.2                                             # below min_conf in camera 1
    # camera 0 out, camera 2 without confident keypoints: every joint has at most one view
    res = tri(kp, np.array([False, True, True]))
    single = sv.apply(100 * MS, res)
    assert single[10:].all() and not single[:10].any()
    assert (res.used[1, 10:]).all() and not res.used[2].any()


def test_continuation_is_bounded_in_time_and_distance_and_resets():
    cams, X = _scene()
    tri = Triangulator(cams, LAYOUT)
    sv = SingleViewContinuation(tri, max_ms=500.0, max_dist_m=0.5)
    kp = H.project(cams, X, conf=0.9)
    t0 = 5000 * MS
    sv.set_reference(t0, tri(kp).points, np.ones(len(X), bool))
    one = np.array([True, False])
    assert sv.apply(t0 + 500 * MS, tri(kp, one)).all()                 # at the limit: continued
    assert not sv.apply(t0 + 501 * MS, tri(kp, one)).any()             # beyond: invalid as before
    # continued points never become the reference: the limit counts from the last multi-view tick
    r = tri(kp, one)
    sv.apply(t0 + 100 * MS, r)
    sv.set_reference(t0 + 100 * MS, r.points, np.zeros(len(X), bool))
    assert (sv.t_ref == t0).all()
    # a jump of more than max_dist (a misdetection in the one remaining view) is not followed
    far = H.project(cams, X + np.array([0.0, 0.0, 0.8]), conf=0.9)
    assert not sv.apply(t0 + 100 * MS, tri(far, one)).any()
    # re-acquisition: a multi-view estimate replaces the reference
    X3 = X + np.array([0.3, 0.0, 0.0])
    kp3 = H.project(cams, X3, conf=0.9)
    r3 = tri(kp3)
    sv.set_reference(t0 + 2000 * MS, r3.points, r3.valid)
    r4 = tri(kp3, one)
    assert sv.apply(t0 + 2100 * MS, r4).all()
    np.testing.assert_allclose(r4.points, X3, atol=2e-3)
    sv.reset()
    assert not sv.apply(t0 + 2100 * MS, tri(kp3, one)).any()
    off = SingleViewContinuation(tri, max_ms=0.0)
    off.set_reference(t0, r3.points, r3.valid)
    assert not off.apply(t0, tri(kp3, one)).any()


def test_stale_views_are_a_fallback_only():
    C, K = 3, 4
    kp = np.zeros((C, K, 3))
    kp[..., 2] = 0.9
    kp[1, 1, 2] = 0.1                                   # joint 1: only camera 0 fresh and confident
    kp[0, 2, 2] = kp[1, 2, 2] = 0.0                     # joint 2: no fresh view
    active = np.array([True, True, True])
    stale = np.array([False, False, True])
    a = kp.copy()
    drop = drop_stale_views(a, active, stale, 0.3)
    # >= 2 fresh views: the stale camera is dropped; 1 fresh view without continuation: kept
    assert drop[2].tolist() == [True, False, False, True]
    assert a[2, 0, 2] == 0.0 and a[2, 1, 2] == 0.9 and a[2, 2, 2] == 0.9
    assert not drop[:2].any()
    # with a single-view reference, a joint with one fresh view follows that view instead
    b = kp.copy()
    drop = drop_stale_views(b, active, stale, 0.3, single_ok=np.array([True, True, True, True]))
    assert drop[2].tolist() == [True, True, False, True]
    assert b[2, 2, 2] == 0.9                            # no fresh view at all: the stale view stays
    # nothing stale: nothing changes
    c = kp.copy()
    assert not drop_stale_views(c, active, np.zeros(C, bool), 0.3).any() and np.array_equal(c, kp)


def test_observed_flags_are_debounced():
    eng = FusionEngine(EngineConfig(observed_debounce_ms=40.0), None)
    n = 64
    on = np.ones(n, bool)
    t = 1_000_000_000
    tick = 16_666_667
    assert eng._debounce_observed(t, on).all()          # the first pose reports the solver's flags
    eng._last_result = object()
    seq = [on] * 3 + [~on] * 2 + [on] * 5 + [~on] * 6 + [on] * 1 + [~on] * 4 + [on] * 6
    out = [bool(eng._debounce_observed(t + (k + 1) * tick, raw)[0]) for k, raw in enumerate(seq)]
    # a 2-tick gray blip is not shown; a 6-tick loss shows from its 3rd tick (> 40 ms) and lasts
    # until the bone has been observed again for 3 ticks (a 1-tick observed blip does not count)
    assert out == [True] * 12 + [False] * 11 + [True] * 4
    off = FusionEngine(EngineConfig(observed_debounce_ms=0.0), None)
    off._last_result = object()
    assert not off._debounce_observed(t, ~on).any()


@pytest.mark.parametrize("step_deg", [30.0, 90.0])
def test_engine_bridges_a_dropout_of_one_of_two_phones(step_deg):
    """Two regular 30 fps phones, still actor; phone 1 sends nothing for 400 ms: the joints follow
    phone 0's rays (single view), no body bone turns gray, the error stays small, and the joints
    are triangulated again as soon as phone 1 is back."""
    cams = H.make_cameras(2, radius=3.0, start_deg=-90.0, step_deg=step_deg, seed=4)
    actor = H.Actor(LAYOUT, seed=3, speed=0.0)
    eng = FusionEngine(EngineConfig(), H.make_calibration(cams))
    rng = np.random.default_rng(0)
    t0 = 1_000_000_000_000
    period = 33_333_333
    results = []
    gap = (t0 + 2_000_000_000, t0 + 2_400_000_000)
    from irregular_sim import frame_packet

    for k in range(120):                                    # 4 s of 30 fps frames
        for i, cam in enumerate(cams):
            tc = t0 + k * period + i * 9_000_000
            if i == 1 and gap[0] <= tc < gap[1]:
                continue
            eng.on_frame(frame_packet(cam, actor, tc, k, rng), tc, tc + 40_000_000)
        for j in range(2):
            now = t0 + k * period + j * 16_666_667 + 45_000_000
            r = eng.step(now)
            if r is not None:
                results.append(r)
    late = [r for r in results if r.timestamp_ns > t0 + 1_000_000_000]
    body = list(range(17))
    single = np.array([r.single_view[body].mean() for r in late])
    assert single.max() > 0.9                                # the dropout was bridged from one view
    in_gap = [r for r in late if gap[0] + 150_000_000 < r.timestamp_ns < gap[1]]
    assert in_gap and all(r.single_view[body].all() for r in in_gap)
    after = [r for r in late if r.timestamp_ns > gap[1] + 150_000_000]
    assert after and not any(r.single_view[body].any() for r in after)
    assert all(r.valid[body].all() for r in late)
    bones = [S.BONE_INDEX[b] for b in ("pelvis", "spine_01", "spine_05", "neck_01", "head", "clavicle_l",
                                       "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "thigh_l",
                                       "thigh_r", "calf_l", "calf_r")]
    assert np.array([r.bone_observed[bones] for r in late]).all()
    err = np.array([np.linalg.norm(r.joints_w[body] - actor.keypoints(r.timestamp_ns / 1e9)[body], axis=1)
                    for r in late])
    assert err.mean() < 0.02 and err.max() < 0.06
    assert all((r.views_used[body][r.single_view[body]] == 1).all() for r in late)
