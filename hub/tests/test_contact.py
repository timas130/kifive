"""Foot contact through the whole fusion pipeline (2D noise -> triangulation -> One Euro -> solver):
jitter robustness, release by sliding distance, recalibration while a foot is planted."""

from __future__ import annotations

import numpy as np
import pytest

from kifive_hub import layouts as Lay
from kifive_hub import protocol as P
from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.calibration.store import CameraCalib
from kifive_hub.engine import EngineConfig, FusionEngine

import synth_helpers as H

B = S.BONE_INDEX
LAYOUT = Lay.COCO_WHOLEBODY
T0 = 1_000_000_000_000
ANKLE = {"l": LAYOUT.idx("left_ankle"), "r": LAYOUT.idx("right_ankle")}


def _rest_keypoints() -> np.ndarray:
    gr, gp = H.pose_from_locals(Q.identity(64))
    return H.keypoints(LAYOUT, gr, gp)


def _run(cams, keypoints_at, seconds: float, cam_fps: float = 30.0, out_fps: float = 60.0,
         noise_px: float = 1.0, seed: int = 0, on_step=None) -> FusionEngine:
    """Phones at ``cam_fps`` with random phases, 30-35 ms latency; ``keypoints_at(t_s)`` = world
    keypoints at capture time; ``on_step(engine, result, t_s)`` after every non-None step."""
    rng = np.random.default_rng(seed)
    eng = FusionEngine(EngineConfig(output_fps=out_fps), H.make_calibration(cams), layout_id=LAYOUT.id)
    frame_ns = int(1e9 / cam_fps)
    tick_ns = int(1e9 / out_fps)
    next_frame = [T0 + int(rng.uniform(0, frame_ns)) for _ in cams]
    pending: list[tuple[int, int, int, P.FramePacket]] = []
    seq = 0
    now = T0
    while now < T0 + int(seconds * 1e9):
        now += tick_ns
        for ci, cam in enumerate(cams):
            while next_frame[ci] <= now:
                tc = next_frame[ci]
                kp = H.project([cam], keypoints_at((tc - T0) / 1e9), noise_px, rng=rng)[0]
                pkt = P.FramePacket(device_id=cam.device_id, frame_seq=seq, capture_ts_ns=tc, exposure_ns=0,
                                    rolling_skew_ns=0, image_w=1280, image_h=720, layout_id=LAYOUT.id,
                                    infer_time_ms=9.0, person_score=0.9, bbox=(0, 0, 1, 1),
                                    flags=P.FLAG_PERSON | P.FLAG_TS_REALTIME, kpts=kp.astype(np.float32))
                seq += 1
                pending.append((tc + 30_000_000 + int(rng.uniform(0, 5e6)), ci, tc, pkt))
                next_frame[ci] += frame_ns
        pending.sort(key=lambda e: e[0])
        while pending and pending[0][0] <= now:
            arrival, _ci, tc, pkt = pending.pop(0)
            eng.on_frame(pkt, tc, arrival)
        res = eng.step(now)
        if res is not None and on_step is not None:
            on_step(eng, res, (res.timestamp_ns - T0) / 1e9)
    return eng


@pytest.mark.parametrize("n_cams,out_fps", [(3, 60.0), (3, 120.0), (4, 60.0)])
def test_still_actor_keeps_contact_under_keypoint_noise(n_cams, out_fps):
    """4 px of 2D noise on a motionless actor: the feet stay in contact (no flicker), whatever the
    output rate."""
    X = _rest_keypoints()
    contacts = []

    def on_step(eng, res, t):
        if t > 1.0:
            contacts.append(res.contacts)

    cams = H.make_cameras(n_cams, step_deg=360.0 / n_cams, seed=1)
    _run(cams, lambda t: X, seconds=5.0, out_fps=out_fps, noise_px=4.0, on_step=on_step)
    c = np.array(contacts, dtype=int)
    toggles = int(np.abs(np.diff(c, axis=0)).sum())
    assert c.mean(axis=0).min() >= 0.95, c.mean(axis=0)
    assert toggles <= 2


def test_sliding_foot_is_released_by_distance():
    """The left foot slides outward along the floor at 0.2 m/s (leg abduction, slower than the
    contact release speed): the locked foot must not stay behind by more than ~the release
    distance."""
    leg = float(np.linalg.norm(S.REST_POS_W[B["foot_l"]] - S.REST_POS_W[B["thigh_l"]]))

    def keypoints_at(t):
        slide = 0.2 * float(np.clip(t - 1.0, 0.0, 1.1))
        L = Q.identity(64)
        L[B["thigh_l"]] = Q.from_axis_angle([0.0, 1.0, 0.0], -np.arcsin(slide / leg))
        gr, gp = H.pose_from_locals(L)
        return H.keypoints(LAYOUT, gr, gp)

    gaps, contact_during_slide = [], []

    def on_step(eng, res, t):
        if t > 0.5:
            gaps.append(float(np.linalg.norm((res.bone_global_pos[B["foot_l"]] - res.joints_w[ANKLE["l"]])[:2])))
        if 1.2 < t < 2.4:
            contact_during_slide.append(res.contacts[0])

    cams = H.make_cameras(4, step_deg=90.0, seed=2)
    _run(cams, keypoints_at, seconds=3.5, on_step=on_step)
    assert max(gaps) < 0.06, max(gaps)
    assert any(contact_during_slide)              # still treated as a (sliding) planted foot


def test_recalibration_mid_stance_restarts_contact_state():
    """A new calibration that moves the world origin by 30 cm while both feet are planted: the IK
    targets must follow the re-expressed observation at once instead of dragging the old lock."""
    X = _rest_keypoints()
    cams = H.make_cameras(4, step_deg=90.0, seed=3)
    shift = np.array([0.30, 0.0, 0.0])
    moved = [CameraCalib(c.device_id, c.name, c.image_size, c.K, c.dist, c.R, c.t - c.R @ shift) for c in cams]
    state = {"ticks": 0, "switched": None}
    after = []

    def on_step(eng, res, t):
        state["ticks"] += 1
        if state["switched"] is None and t > 1.5:
            assert res.contacts == (True, True)
            eng.set_calibration(H.make_calibration(moved))
            state["switched"] = state["ticks"]
        elif state["switched"] is not None and len(after) < 10:
            gap = max(np.linalg.norm(res.bone_global_pos[B[f"foot_{s}"]] - res.joints_w[ANKLE[s]]) for s in "lr")
            after.append((gap, res.joints_w[ANKLE["l"], 0]))

    _run(cams, lambda t: X, seconds=2.0, noise_px=0.5, on_step=on_step)
    assert len(after) == 10
    # the world moved: the observed ankle is 30 cm further along +x, and the skeleton follows
    assert after[0][1] == pytest.approx(X[ANKLE["l"], 0] + 0.30, abs=0.01)
    assert max(g for g, _ in after) < 0.02, [round(g, 3) for g, _ in after]
