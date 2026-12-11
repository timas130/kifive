"""Face curves (SPEC 7.7): synthetic landmarks -> JawOpen / EyeBlink / Smile, frontality fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.face import FaceConfig, FaceSolver, FaceView, RAW_NAMES, deform_face, face_raw_signals

import synth_helpers as H

HEAD = S.REST_POS_W[S.BONE_INDEX["head"]]


def _views(cams, pts_w, rng, noise=0.0, conf=0.9):
    out = []
    for c in cams:
        uv = c.project(pts_w)
        if noise:
            uv = uv + rng.normal(0, noise, uv.shape)
        f = np.column_stack((uv, np.full(len(uv), conf)))
        out.append(FaceView(c.device_id, np.nan_to_num(f), c.center_w))
    return out


def _posed(expr: dict, head_rot: np.ndarray | None = None) -> np.ndarray:
    p = deform_face(**expr)
    if head_rot is None:
        return p
    return (p - HEAD) @ head_rot.T + HEAD


@pytest.fixture(scope="module")
def cams():
    return H.make_cameras(3, seed=11)          # camera 0 in front of the actor (-Y), 1/2 behind-ish


def test_jaw_open_rises_monotonically(cams):
    rng = np.random.default_rng(0)
    fs = FaceSolver()
    R = np.eye(3)
    t = 0
    dt = 16_666_667
    for _ in range(90):                                   # 1.5 s neutral
        t += dt
        out = fs.update(t, _views(cams, _posed({}), rng), R, HEAD)
    assert out["JawOpen"] < 0.02
    vals = []
    for k in range(121):                                  # open the jaw over 2 s
        t += dt
        out = fs.update(t, _views(cams, _posed({"jaw_open": k / 120}), rng), R, HEAD)
        vals.append(out["JawOpen"])
    vals = np.array(vals)
    assert np.all(np.diff(vals) >= -1e-9), np.diff(vals).min()
    assert vals[0] < 0.05 and vals[60] > 0.25 and vals[-1] > 0.75
    assert out["EyeBlinkLeft"] < 0.05 and out["EyeBlinkRight"] < 0.05
    assert out["MouthClose"] < 0.3                         # lips part with the jaw
    # back to neutral
    for _ in range(40):
        t += dt
        out = fs.update(t, _views(cams, _posed({}), rng), R, HEAD)
    assert out["JawOpen"] < 0.05


def test_jaw_with_noise_and_head_turn(cams):
    rng = np.random.default_rng(1)
    fs = FaceSolver()
    R = Q.to_matrix(Q.from_axis_angle([0, 0, 1.0], math.radians(25)))   # head turned 25 deg
    t = 0
    for _ in range(90):
        t += 16_666_667
        fs.update(t, _views(cams, _posed({}, R), rng, noise=0.3), R, HEAD)
    series = []
    for k in range(121):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({"jaw_open": k / 120}, R), rng, noise=0.3), R, HEAD)
        series.append(out["JawOpen"])
    s = np.array(series)
    # with landmark noise the curve rises monotonically on a 1/6 s scale and reaches a high value
    means = s[1:].reshape(12, 10).mean(axis=1)
    assert np.all(np.diff(means) > 0), np.round(means, 3)
    assert s[:10].mean() < 0.05 and s[-10:].mean() > 0.7
    assert np.corrcoef(s, np.arange(len(s)))[0, 1] > 0.97


def test_blink_left_only(cams):
    rng = np.random.default_rng(2)
    fs = FaceSolver()
    R = np.eye(3)
    t = 0
    for _ in range(90):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({}), rng), R, HEAD)
    assert out["EyeBlinkLeft"] < 0.05
    for _ in range(12):                                   # 200 ms blink of the subject's left eye
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({"blink_l": 1.0}), rng), R, HEAD)
    assert out["EyeBlinkLeft"] > 0.7 and out["EyeBlinkRight"] < 0.1
    for _ in range(30):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({}), rng), R, HEAD)
    assert out["EyeBlinkLeft"] < 0.1
    for _ in range(12):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({"blink_l": 1.0, "blink_r": 1.0}), rng), R, HEAD)
    assert out["EyeBlinkLeft"] > 0.7 and out["EyeBlinkRight"] > 0.7


def test_smile_pucker_brows(cams):
    rng = np.random.default_rng(3)
    fs = FaceSolver()
    R = np.eye(3)
    t = 0
    for _ in range(120):
        t += 16_666_667
        fs.update(t, _views(cams, _posed({}), rng), R, HEAD)

    def hold(expr, n=30):
        nonlocal t
        o = None
        for _ in range(n):
            t += 16_666_667
            o = fs.update(t, _views(cams, _posed(expr), rng), R, HEAD)
        return o

    o = hold({"smile_l": 1.0})
    assert o["MouthSmileLeft"] > 0.6 and o["MouthSmileRight"] < 0.1 and o["MouthFrownLeft"] < 0.05
    hold({})
    o = hold({"pucker": 1.0})
    assert o["MouthPucker"] > 0.6 and o["MouthFunnel"] < 0.2
    hold({})
    o = hold({"brow_up": 1.0})
    assert o["BrowInnerUp"] > 0.5 and o["BrowOuterUpLeft"] > 0.5 and o["BrowOuterUpRight"] > 0.5
    assert o["BrowDownLeft"] < 0.05


def test_frontality_weighting_ignores_back_cameras(cams):
    """A camera that sees the back of the head must not contribute (its 'face' is garbage)."""
    rng = np.random.default_rng(4)
    fs = FaceSolver()
    R = np.eye(3)
    views = _views(cams, _posed({}), rng)
    # make the back cameras' observations nonsense
    for v in views[1:]:
        v.face_px[:, :2] = rng.uniform(0, 1000, (68, 2))
    t = 0
    for _ in range(60):
        t += 16_666_667
        out = fs.update(t, views, R, HEAD)
    w = fs.per_camera_weight
    assert w[cams[0].device_id] > 0.5 and w[cams[1].device_id] == 0.0 and w[cams[2].device_id] == 0.0
    assert max(out.values()) < 0.05


def test_raw_signals_scale_invariant_and_neutral_reset(cams):
    pts = _posed({})
    f = np.column_stack((cams[0].project(pts), np.full(68, 0.9)))
    raw1, c1 = face_raw_signals(f[None])
    f2 = f.copy()
    f2[:, :2] = f2[:, :2] * 1.7 + 30.0                   # zoom + shift
    raw2, _ = face_raw_signals(f2[None])
    np.testing.assert_allclose(raw1, raw2, rtol=1e-9, atol=1e-12)
    assert (c1 == 0.9).all()
    low = f.copy()
    low[:, 2] = 0.1
    _, c3 = face_raw_signals(low[None])
    assert (c3 == 0).all()
    # neutral face action: captured over 1 s, then held
    fs = FaceSolver(FaceConfig(neutral_capture_s=0.5))
    rng = np.random.default_rng(5)
    t = 0
    for _ in range(60):
        t += 16_666_667
        fs.update(t, _views(cams, _posed({"jaw_open": 0.3}), rng), np.eye(3), HEAD)
    fs.reset_neutral(t)
    for _ in range(60):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({"jaw_open": 0.3}), rng), np.eye(3), HEAD)
    assert out["JawOpen"] < 0.05                         # slightly open mouth is now "neutral"
    assert set(fs.neutral) == set(RAW_NAMES)


def test_mirror_option(cams):
    fs = FaceSolver(FaceConfig(mirror=True))
    rng = np.random.default_rng(6)
    t = 0
    for _ in range(60):
        t += 16_666_667
        fs.update(t, _views(cams, _posed({}), rng), np.eye(3), HEAD)
    for _ in range(12):
        t += 16_666_667
        out = fs.update(t, _views(cams, _posed({"blink_l": 1.0}), rng), np.eye(3), HEAD)
    assert out["EyeBlinkRight"] > 0.7 and out["EyeBlinkLeft"] < 0.1
