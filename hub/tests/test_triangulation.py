"""Triangulation (SPEC 7.3): accuracy, outlier view rejection, left/right swap repair."""

from __future__ import annotations

import time

import numpy as np
import pytest

from kifive_hub import layouts as L
from kifive_hub.triangulation import TriangulationConfig, Triangulator, project_points, triangulate_dlt

import synth_helpers as H

LAYOUT = L.COCO_WHOLEBODY


def _scene(n_cams: int, seed: int = 0):
    cams = H.make_cameras(n_cams, step_deg=360.0 / n_cams if n_cams > 3 else 120.0, seed=seed)
    rng = np.random.default_rng(seed + 10)
    Lr = H.random_locals(rng, amount=0.6)
    gr, gp = H.pose_from_locals(Lr, (0.1, -0.2, 0.95))
    X = H.keypoints(LAYOUT, gr, gp)
    return cams, X, rng


def test_project_points_matches_camera_and_opencv():
    import cv2
    cams, X, _ = _scene(3)
    K = np.array([c.K for c in cams])
    D = np.array([c.dist for c in cams])
    R = np.array([c.R for c in cams])
    t = np.array([c.t for c in cams])
    uv, z = project_points(X, K, D, R, t)
    for i, c in enumerate(cams):
        ref, _ = cv2.projectPoints(X, cv2.Rodrigues(c.R)[0], c.t, c.K, c.dist)
        np.testing.assert_allclose(uv[i], ref.reshape(-1, 2), atol=1e-6)
        np.testing.assert_allclose(c.project(X), ref.reshape(-1, 2), atol=1e-6)
        assert (z[i] > 2.0).all()


@pytest.mark.parametrize("n_cams", [3, 4])
def test_accuracy_1px_noise_below_1cm(n_cams):
    cams, X, rng = _scene(n_cams)
    tri = Triangulator(cams, LAYOUT)
    errs = []
    for _ in range(5):
        kp = H.project(cams, X, noise_px=1.0, rng=rng)
        res = tri(kp)
        assert res.valid.all()
        errs.append(np.linalg.norm(res.points - X, axis=1))
    e = np.concatenate(errs)
    print(f"{n_cams} cams, 1 px noise: mean {e.mean() * 1e3:.2f} mm, p99 {np.quantile(e, 0.99) * 1e3:.2f} mm, "
          f"max {e.max() * 1e3:.2f} mm")
    assert e.mean() < 0.005 and np.quantile(e, 0.99) < 0.01 and e.max() < 0.015
    assert (res.views == n_cams).all() and np.allclose(res.conf, 0.9)
    assert np.nanmax(res.camera_err_px) < 3.0
    assert not res.swapped.any()


def test_dlt_exact_without_noise_and_two_views():
    cams, X, _ = _scene(4)
    kp = H.project(cams, X)
    xn = np.stack([c.undistort_norm(kp[i, :, :2]) for i, c in enumerate(cams)])
    P = np.array([c.P for c in cams])
    w = np.ones((4, len(X)))
    np.testing.assert_allclose(triangulate_dlt(xn, w, P), X, atol=1e-6)
    w[2:] = 0.0
    np.testing.assert_allclose(triangulate_dlt(xn, w, P), X, atol=1e-6)
    w[1] = 0.0
    assert np.isnan(triangulate_dlt(xn, w, P)).all()


def test_outlier_view_rejected():
    cams, X, rng = _scene(4, seed=3)
    tri = Triangulator(cams, LAYOUT)
    kp = H.project(cams, X, noise_px=1.0, rng=rng)
    bad = np.arange(0, 133, 3)
    kp[2, bad, :2] += np.array([45.0, -30.0])            # gross error in one camera
    res = tri(kp)
    assert not res.used[2, bad].any()                     # dropped
    assert res.used[[0, 1, 3]][:, bad].all()
    e = np.linalg.norm(res.points - X, axis=1)
    assert e.max() < 0.012, e.max()
    assert (res.views[bad] == 3).all()
    np.testing.assert_allclose(res.conf[bad], 0.9)
    # with 3 cameras, an outlier is also rejected (3 -> 2 views) and joint conf drops to 0.45
    cams3, X3, rng3 = _scene(3, seed=4)
    tri3 = Triangulator(cams3, LAYOUT)
    kp3 = H.project(cams3, X3, noise_px=0.5, rng=rng3)
    kp3[1, :10, :2] += 60.0
    r3 = tri3(kp3)
    assert not r3.used[1, :10].any() and (r3.views[:10] == 2).all()
    np.testing.assert_allclose(r3.conf[:10], 0.45)
    assert np.linalg.norm(r3.points[:10] - X3[:10], axis=1).max() < 0.012


def test_low_confidence_and_inactive_views_ignored():
    cams, X, rng = _scene(3, seed=5)
    tri = Triangulator(cams, LAYOUT)
    kp = H.project(cams, X, noise_px=0.5, rng=rng)
    kp[0, :20, 2] = 0.2                                   # below min_conf
    res = tri(kp, active=np.array([True, True, True]))
    assert not res.used[0, :20].any() and (res.views[:20] == 2).all()
    res = tri(kp, active=np.array([True, False, True]))
    assert not res.valid[:20].any()                       # only one usable view left
    assert res.valid[20:].all()


@pytest.mark.parametrize("n_cams", [3, 4])
def test_left_right_swap_repaired(n_cams):
    cams, X, rng = _scene(n_cams, seed=7)
    tri = Triangulator(cams, LAYOUT, TriangulationConfig(swap_hysteresis=3))
    perm = np.array(LAYOUT.flip_perm)
    swapped_flags = []
    for _tick in range(8):
        kp = H.project(cams, X, noise_px=1.0, rng=rng)
        kp[1] = kp[1][perm]                               # camera 1 labels left as right
        res = tri(kp)
        swapped_flags.append(bool(res.swapped[1]))
    assert swapped_flags[:2] == [False, False]           # hysteresis: not before the 3rd tick
    assert swapped_flags[2] and all(swapped_flags[2:])
    assert not res.swapped[[0] + list(range(2, n_cams))].any()
    e = np.linalg.norm(res.points - X, axis=1)
    assert e.mean() < 0.005 and e.max() < 0.015, e.max()
    assert (res.views == n_cams).all()
    # the camera recovers: back to correct labels -> state toggles back after 3 ticks
    flags = []
    for _tick in range(5):
        res = tri(H.project(cams, X, noise_px=1.0, rng=rng))
        flags.append(bool(res.swapped[1]))
    assert flags[:2] == [True, True] and not flags[-1]


def test_single_frame_swaps_do_not_toggle():
    cams, X, rng = _scene(4, seed=8)
    tri = Triangulator(cams, LAYOUT)
    perm = np.array(LAYOUT.flip_perm)
    for tick in range(12):
        kp = H.project(cams, X, noise_px=1.0, rng=rng)
        if tick % 3 == 0:
            kp[2] = kp[2][perm]
        res = tri(kp)
        assert not res.swapped.any()


def test_triangulation_speed():
    cams, X, rng = _scene(3)
    tri = Triangulator(cams, LAYOUT)
    kp = H.project(cams, X, noise_px=1.0, rng=rng)
    tri(kp)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        tri(kp)
    ms = (time.perf_counter() - t0) / n * 1e3
    print(f"triangulation 3 cams x 133 kpts: {ms:.3f} ms")
    assert ms < 2.0
