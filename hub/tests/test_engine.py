"""FusionEngine end to end without network: synthetic actor, phones with clock offsets / drift,
different frame phases, rolling shutter, packet quantisation, network latency that changes."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import pytest

from kifive_hub import layouts as Lay
from kifive_hub import protocol as P
from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.clocksync import ClockModel
from kifive_hub.engine import EngineConfig, FusionEngine
from kifive_hub.outputs.livelink import LiveLinkOutput, decode as ll_decode

import synth_helpers as H

B = S.BONE_INDEX
FRAME_NS = 16_666_667
#: SPEC: one engine step for 3 cameras x 133 keypoints within 4 ms on the development machine. On
#: shared CI runners (other CPUs, Windows / macOS builds of Python, noisy neighbours; GitHub Actions
#: sets CI) the budget is doubled: still well below what a real slowdown of the step costs.
STEP_BUDGET_MS = 4.0 * float(os.environ.get("KIFIVE_PERF_SCALE") or (2.0 if os.environ.get("CI") else 1.0))


class SimPhone:
    def __init__(self, cam, idx: int, rng: np.random.Generator, fps: float = 60.0) -> None:
        self.cam = cam
        self.rng = rng
        self.offset = int(rng.uniform(-3e12, 3e12))
        self.drift = (idx - 1) * 30e-6                   # -30, 0, +30, +60 ppm
        self.phase = int(rng.uniform(0, 1e9 / fps))      # frame phase (hub ns)
        self.period = int(1e9 / fps)
        self.exposure = 4_000_000
        self.skew = 16_000_000
        self.seq = 0
        self.clock = ClockModel()

    def phone_time(self, t_hub: float) -> int:
        return int(round(t_hub * (1.0 + self.drift) + self.offset))

    def ping(self, t_send: int) -> None:
        d1 = 1e6 + self.rng.exponential(0.3e6)
        d2 = 1e6 + self.rng.exponential(1.5e6)
        t_pr = self.phone_time(t_send + d1)
        t_ps = self.phone_time(t_send + d1 + 2e5)
        self.clock.add_pong(t_send, t_pr, t_ps, int(t_send + d1 + 2e5 + d2))

    def frame(self, actor: H.Actor, t_start_hub: int, noise_px: float = 1.0) -> tuple[bytes, int]:
        """Encoded FRAME for an exposure starting at hub time ``t_start_hub`` and its hub end time."""
        cam = self.cam
        t_eff = t_start_hub + self.exposure / 2 + self.skew / 2
        X = actor.keypoints(t_eff / 1e9)
        uv = cam.project(X)
        # rolling shutter: row y is exposed at start + exposure/2 + skew * y / h
        t_row = t_start_hub + self.exposure / 2 + self.skew * np.clip(np.nan_to_num(uv[:, 1]), 0, 719) / 720.0
        t_row = np.round(t_row / 2e6) * 2e6                 # 2 ms row bands
        X2 = np.empty_like(X)
        for tr in np.unique(t_row):
            m = t_row == tr
            X2[m] = actor.keypoints(tr / 1e9)[m]
        uv = cam.project(X2) + self.rng.normal(0, noise_px, uv.shape)
        conf = np.where(np.isfinite(uv).all(axis=1), 0.9, 0.0)
        kp = np.column_stack((np.nan_to_num(uv), conf))
        pkt = P.FramePacket(device_id=cam.device_id, frame_seq=self.seq, capture_ts_ns=self.phone_time(t_start_hub),
                            exposure_ns=self.exposure, rolling_skew_ns=self.skew, image_w=1280, image_h=720,
                            layout_id=actor.layout.id, infer_time_ms=9.4, person_score=0.95, bbox=(0, 0, 100, 100),
                            flags=P.FLAG_PERSON | P.FLAG_TS_REALTIME, kpts=kp)
        self.seq += 1
        return P.encode_frame(pkt), int(t_start_hub + self.exposure + self.skew)


def run_sim(layout=Lay.COCO_WHOLEBODY, n_cams=3, duration_s=8.0, latency=lambda t: 0.02, seed=0,
            cfg: EngineConfig | None = None, actor_speed=1.0, on_result=None):
    rng = np.random.default_rng(seed)
    cams = H.make_cameras(n_cams, seed=seed)
    calib = H.make_calibration(cams)
    engine = FusionEngine(cfg or EngineConfig(), calib, layout_id=layout.id)
    actor = H.Actor(layout, seed=seed + 1, speed=actor_speed)
    phones = [SimPhone(c, i, rng) for i, c in enumerate(cams)]
    t0 = 1_000_000_000_000
    # 10 s of clock sync at 10 Hz before tracking starts (SPEC 4.5)
    for k in range(100):
        for ph in phones:
            ph.ping(t0 - 10_000_000_000 + k * 100_000_000)
    pending = []                                          # (arrival, phone, bytes)
    next_frame = [t0 + ph.phase for ph in phones]
    results = []
    step_ms = []
    now = t0
    end = t0 + int(duration_s * 1e9)
    next_ping = t0
    while now < end:
        now += FRAME_NS
        if now >= next_ping:
            for ph in phones:
                ph.ping(next_ping)
            next_ping += 500_000_000
        for i, ph in enumerate(phones):
            while next_frame[i] <= now:
                data, t_end = ph.frame(actor, next_frame[i])
                lat = latency((t_end - t0) / 1e9) * 1e9 * (1.0 + 0.25 * rng.uniform(-1, 1))
                pending.append((t_end + int(lat), ph, data))
                next_frame[i] += ph.period
        ready = [p for p in pending if p[0] <= now]
        pending = [p for p in pending if p[0] > now]
        for arrival, ph, data in sorted(ready, key=lambda p: p[0]):
            pkt = P.decode(data, strict_layout=True)
            engine.on_frame(pkt, ph.clock.phone_to_hub(pkt.effective_ts_ns), arrival)
        w0 = time.perf_counter()
        res = engine.step(now)
        step_ms.append((time.perf_counter() - w0) * 1e3)
        if res is not None:
            results.append(((now - t0) / 1e9, res))
            if on_result is not None:
                on_result(res)
    return engine, actor, results, np.array(step_ms), t0, phones


def _errors(actor, results, t0, layout, after_s=1.5):
    errs, body, rot = [], [], []
    for t, res in results:
        if t < after_s:
            continue
        truth = actor.keypoints(res.timestamp_ns / 1e9)
        v = res.valid
        e = np.linalg.norm(res.joints_w - truth, axis=1)
        errs.append(e[v])
        bi = [i for i in layout.body_indices if v[i]]
        body.append(e[bi])
        gr, gp = actor.pose(res.timestamp_ns / 1e9)
        for b in ("upperarm_l", "lowerarm_r", "thigh_l", "calf_r", "spine_05", "head"):
            k = B[b]
            d0 = S.REST_POS_W[[kk for kk, p in enumerate(S.PARENTS) if p == k][0]] - S.REST_POS_W[k] \
                if b != "head" else np.array([0.0, 0.0, 1.0])
            d0 = d0 / np.linalg.norm(d0)
            a = math.degrees(math.acos(np.clip(np.dot(Q.rotate(res.bone_global_rot[k], d0), Q.rotate(gr[k], d0)), -1, 1)))
            rot.append(a)
    return np.concatenate(errs), np.concatenate(body), np.array(rot)


def test_end_to_end_accuracy_and_adaptive_delay():
    lat = lambda t: 0.020 if t < 4.0 else 0.060          # noqa: E731  (Wi-Fi gets congested at 4 s)
    delays = []

    def watch(res):
        delays.append(res.delay_ns / 1e6)

    engine, actor, results, step_ms, t0, phones = run_sim(duration_s=8.0, latency=lat, on_result=watch)
    assert len(results) > 400
    errs, body, rot = _errors(actor, results, t0, Lay.COCO_WHOLEBODY)
    print(f"\njoint error: mean {errs.mean() * 100:.2f} cm, median {np.median(errs) * 100:.2f} cm, "
          f"p95 {np.quantile(errs, 0.95) * 100:.2f} cm; body mean {body.mean() * 100:.2f} cm; "
          f"bone direction error median {np.median(rot):.2f} deg p95 {np.quantile(rot, 0.95):.2f} deg")
    print(f"step time: median {np.median(step_ms):.3f} ms, p95 {np.quantile(step_ms, 0.95):.3f} ms, max {step_ms.max():.3f} ms")
    assert errs.mean() < 0.02 and body.mean() < 0.02 and np.quantile(errs, 0.95) < 0.04
    assert np.median(rot) < 3.0 and np.quantile(rot, 0.95) < 8.0
    # the delay adapts: ~p90(latency) + 1 frame + 5 ms before the congestion, much larger after it
    times = np.array([t for t, _ in results])
    d = np.array(delays)
    before = d[(times > 3.0) & (times < 4.0)]
    after = d[times > 7.0]
    print(f"delay before {before.mean():.1f} ms, after {after.mean():.1f} ms")
    # arrival - capture = 10 ms (half exposure + half readout) + latency (+-25 % jitter), so
    # p90 + 16.7 + 5 ms ~= 10 + 1.2 * 20 + 21.7 = 55.7 ms before and 10 + 1.2 * 60 + 21.7 = 103.7 ms after
    assert 49.0 < before.mean() < 63.0
    assert 95.0 < after.mean() < 113.0
    # with one frame interval in the delay every sample interpolates once the delay has settled
    # (outside the second after the latency jump)
    modes = [pc["sample"] for t, r in results if 1.5 < t < 4.0 or t > 5.0 for pc in r.per_camera.values()]
    assert modes.count("interp") / len(modes) > 0.99
    # tracking keeps working after the latency jump
    late = [r for t, r in results if t > 7.0]
    assert np.mean([r.valid[:23].mean() for r in late]) > 0.95
    # every camera contributed, nothing swapped
    st = engine.stats()
    assert not any(st["swapped"].values())
    last = results[-1][1]
    assert all(pc["used"] for pc in last.per_camera.values())
    assert set(last.curves) == set(S.CURVE_NAMES)
    assert 0.5 < last.curves["kf_confidence"] <= 1.0
    # the clocks were recovered well enough
    for ph in phones:
        assert ph.clock.ready and abs(ph.clock.drift_ppm - ph.drift * 1e6) < 15
    assert np.median(step_ms) < STEP_BUDGET_MS


def test_engine_step_time_budget():
    """SPEC: one engine step for 3 cameras x 133 keypoints must take < 4 ms on this machine
    (``STEP_BUDGET_MS``)."""
    engine, actor, results, step_ms, t0, _ = run_sim(duration_s=2.0, seed=3)
    tail = step_ms[30:]
    print(f"\nengine step: median {np.median(tail):.3f} ms, mean {tail.mean():.3f} ms, p95 {np.quantile(tail, 0.95):.3f} ms")
    assert np.median(tail) < STEP_BUDGET_MS
    assert np.quantile(tail, 0.95) < 1.5 * STEP_BUDGET_MS


def test_halpe26_end_to_end():
    engine, actor, results, step_ms, t0, _ = run_sim(layout=Lay.HALPE26, duration_s=3.0, seed=5)
    errs, body, rot = _errors(actor, results, t0, Lay.HALPE26)
    assert errs.mean() < 0.02
    last = results[-1][1]
    assert last.curves["JawOpen"] == 0.0 and last.joints_w.shape == (26, 3)


def test_four_cameras_with_one_swapped_camera():
    """One phone mislabels left/right for the whole run: swap repair kicks in."""
    perm = np.array(Lay.COCO_WHOLEBODY.flip_perm)
    orig = SimPhone.frame

    def swapped_frame(self, actor, t_start_hub, noise_px=1.0):
        data, t_end = orig(self, actor, t_start_hub, noise_px)
        if self.cam.device_id.endswith("a2"):
            pkt = P.decode(data)
            pkt.kpts = pkt.kpts[perm]
            data = P.encode_frame(pkt)
        return data, t_end

    SimPhone.frame = swapped_frame
    try:
        engine, actor, results, step_ms, t0, _ = run_sim(n_cams=4, duration_s=3.0, seed=7)
    finally:
        SimPhone.frame = orig
    errs, body, rot = _errors(actor, results, t0, Lay.COCO_WHOLEBODY, after_s=1.0)
    assert engine.stats()["swapped"]["00000000000000a2"] is True
    assert sum(engine.stats()["swapped"].values()) == 1
    assert errs.mean() < 0.02


def test_engine_none_until_calibrated_and_actions():
    layout = Lay.COCO_WHOLEBODY
    eng = FusionEngine(EngineConfig(), None, layout_id=1)
    assert eng.step(1_000_000_000) is None
    cams = H.make_cameras(3)
    eng.set_calibration(H.make_calibration(cams))
    assert eng.step(1_000_000_000) is None                 # no frames yet
    # wrong layout frames are ignored
    pkt = P.FramePacket(device_id=cams[0].device_id, frame_seq=0, capture_ts_ns=0, exposure_ns=0,
                        rolling_skew_ns=0, image_w=1280, image_h=720, layout_id=2, infer_time_ms=0,
                        person_score=1, bbox=(0, 0, 1, 1), flags=1, kpts=np.zeros((26, 3), np.float32))
    eng.on_frame(pkt, 0, 0)
    assert eng.stats()["frames_wrong_layout"] == 1
    # image size mismatch -> camera excluded ("needs calibration")
    gr, gp = H.pose_from_locals(Q.identity(64))
    X = H.keypoints(layout, gr, gp)
    kp = H.project(cams, X)
    t = 2_000_000_000
    for k in range(10):
        for i, c in enumerate(cams):
            w, h = (1920, 1080) if i == 2 else (1280, 720)
            eng.on_frame(P.FramePacket(device_id=c.device_id, frame_seq=k, capture_ts_ns=0, exposure_ns=0,
                                       rolling_skew_ns=0, image_w=w, image_h=h, layout_id=1, infer_time_ms=0,
                                       person_score=1, bbox=(0, 0, 1, 1), flags=1,
                                       kpts=kp[i].astype(np.float32)), t + k * FRAME_NS, t + k * FRAME_NS + 10_000_000)
    res = eng.step(t + 9 * FRAME_NS + 30_000_000)
    assert res is not None
    assert res.per_camera[cams[2].device_id]["sample"] == "needs_calibration"
    assert not res.per_camera[cams[2].device_id]["used"]
    assert np.nanmax(np.linalg.norm(res.joints_w - X, axis=1)) < 0.01
    eng.capture_proportions()
    eng.reset_face_neutral()
    st = eng.stats()
    assert st["calibrated"] and st["cameras"] == [c.device_id for c in cams]
    # outputs consume the result
    out = LiveLinkOutput("127.0.0.1", 9)
    try:
        pk = out.packets(res, now_s=0.0)
        fr = ll_decode(pk[2])
        assert len(fr["transforms"]) == 64 and np.isfinite(fr["transforms"]).all()
    finally:
        out.close()
    eng.reset()
    assert eng.step(t + 20 * FRAME_NS) is None             # no data after reset


# ------------------------------------------------------------------------------- phone health
def _rest_views(cams):
    gr, gp = H.pose_from_locals(Q.identity(64))
    X = H.keypoints(Lay.COCO_WHOLEBODY, gr, gp)
    return X, H.project(cams, X)


def _pkt(did: str, kp: np.ndarray, seq: int = 0, layout_id: int = 1, size=(1280, 720)) -> P.FramePacket:
    return P.FramePacket(device_id=did, frame_seq=seq, capture_ts_ns=0, exposure_ns=0, rolling_skew_ns=0,
                         image_w=size[0], image_h=size[1], layout_id=layout_id, infer_time_ms=9.0,
                         person_score=1.0, bbox=(0, 0, 1, 1), flags=P.FLAG_PERSON | P.FLAG_TS_REALTIME,
                         kpts=np.asarray(kp, np.float32))


def test_bad_time_uncalibrated_and_wrong_layout_phones_are_flagged_and_do_not_raise_the_delay():
    """Three good phones (30 ms latency), one calibrated phone whose capture times are in another
    time base (uptime, 2 h of deep sleep: SENSOR_INFO_TIMESTAMP_SOURCE UNKNOWN, not converted), one
    uncalibrated phone on weak Wi-Fi (120 ms) and one phone running a Halpe-26 model."""
    cams = H.make_cameras(4, step_deg=90.0)
    eng = FusionEngine(EngineConfig(), H.make_calibration(cams), layout_id=1)
    X, kp = _rest_views(cams)
    good = [c.device_id for c in cams[:3]]
    bad = cams[3].device_id
    extra, halpe = "00000000000000ff", "00000000000000fe"
    t0 = 1_000_000_000_000
    res = None
    for k in range(180):
        tc = t0 + k * FRAME_NS
        for i, did in enumerate(good):
            assert eng.on_frame(_pkt(did, kp[i], k), tc, tc + 30_000_000)
        assert not eng.on_frame(_pkt(bad, kp[3], k), tc - 7_200_000_000_000, tc + 30_000_000)
        assert eng.on_frame(_pkt(extra, kp[0], k), tc, tc + 120_000_000)
        assert not eng.on_frame(_pkt(halpe, np.zeros((26, 3)), k, layout_id=2), tc, tc + 30_000_000)
        res = eng.step(tc + 40_000_000)
    # the delay follows the contributing phones only: p90 30 ms + one frame + 5 ms margin
    assert res is not None and res.delay_ns / 1e6 == pytest.approx(30.0 + 1000.0 / 60.0 + 5.0, abs=1.0)
    assert np.nanmax(np.linalg.norm(res.joints_w[:23] - X[:23], axis=1)) < 0.01
    assert res.per_camera[bad]["sample"] == "none" and not res.per_camera[bad]["used"]
    ds = eng.device_stats()
    assert set(ds) == set(good) | {bad, extra, halpe}
    for did in good:
        d = ds[did]
        assert d["contributing"] and not d["uncalibrated"] and d["layout_ok"]
        assert d["frames"] == 180 and d["bad_time"] == 0 and d["wrong_layout"] == 0
        assert d["latency_p90_ms"] == pytest.approx(30.0) and d["fps"] == pytest.approx(60.0, rel=1e-3)
    assert ds[bad]["bad_time"] == 180 and ds[bad]["bad_time_recent"] and not ds[bad]["contributing"]
    assert ds[bad]["latency_p90_ms"] is None and not ds[bad]["uncalibrated"]
    assert ds[extra]["uncalibrated"] and not ds[extra]["in_calibration"] and not ds[extra]["contributing"]
    assert ds[extra]["latency_p90_ms"] == pytest.approx(120.0)
    assert ds[halpe]["wrong_layout"] == 180 and ds[halpe]["layout_id"] == 2 and not ds[halpe]["layout_ok"]
    assert not ds[halpe]["contributing"] and ds[halpe]["fps"] is None
    assert eng.stats()["frames_bad_time"] == 180
    # a resolution change makes a calibrated phone "uncalibrated" (needs calibration)
    eng.on_frame(_pkt(good[0], kp[0], 999, size=(1920, 1080)), t0 + 180 * FRAME_NS, t0 + 180 * FRAME_NS + 30_000_000)
    ds = eng.device_stats()
    assert ds[good[0]]["uncalibrated"] and not ds[good[0]]["image_size_ok"] and not ds[good[0]]["contributing"]


def test_empty_frames_count_as_normal_frames():
    """A phone that sees nobody still sends a FRAME (PERSON clear, all keypoints zero) for every
    processed camera frame (Android rate-limits only its detector): those FRAMEs count for the
    frame rate and latency like any other, are never bad_time, and keep the phone contributing."""
    cams = H.make_cameras(3, step_deg=90.0)
    eng = FusionEngine(EngineConfig(), H.make_calibration(cams), layout_id=1)
    X, kp = _rest_views(cams)
    ids = [c.device_id for c in cams]
    empty = ids[2]
    t0 = 1_000_000_000_000
    res = None
    for k in range(180):
        tc = t0 + k * FRAME_NS
        for i, did in enumerate(ids[:2]):
            assert eng.on_frame(_pkt(did, kp[i], k), tc, tc + 30_000_000)
        pkt = _pkt(empty, np.zeros_like(kp[2]), k)
        pkt.flags = P.FLAG_TS_REALTIME | P.FLAG_TS_CONVERTED          # no PERSON
        pkt = P.decode(P.encode_frame(pkt))
        assert not pkt.has_person and pkt.ts_converted
        assert eng.on_frame(pkt, tc, tc + 45_000_000)
        res = eng.step(tc + 60_000_000)
    d = eng.device_stats()[empty]
    assert d["frames"] == 180 and d["bad_time"] == 0 and not d["bad_time_recent"] and d["wrong_layout"] == 0
    assert d["fps"] == pytest.approx(60.0, rel=1e-3) and d["latency_p90_ms"] == pytest.approx(45.0)
    assert d["contributing"]
    # its latency sets the delay (p90 45 ms + one frame + 5 ms), and the pose comes from the others
    assert res is not None and res.delay_ns / 1e6 == pytest.approx(45.0 + 1000.0 / 60.0 + 5.0, abs=1.0)
    assert np.nanmax(np.linalg.norm(res.joints_w[:23] - X[:23], axis=1)) < 0.01


def test_clock_jump_does_not_block_a_phone():
    """The hub PC sleeps (Linux / macOS monotonic clock stops) while the phones' elapsedRealtime
    keeps counting: after wake-up every phone clock is 600 s ahead of the stale clock model. The
    frames mapped into the future are dropped, the phone's buffer is reset with its clock model
    (as the app does on a clock reset), and tracking resumes within 2 s."""
    cams = H.make_cameras(3)
    eng = FusionEngine(EngineConfig(), H.make_calibration(cams), layout_id=1)
    _X, kp = _rest_views(cams)
    ids = [c.device_id for c in cams]
    offset = {did: 5_000_000_000_000 * (i + 1) for i, did in enumerate(ids)}
    clocks = {did: ClockModel() for did in ids}
    resets = {did: 0 for did in ids}

    def pong(did, t_send):
        ph = t_send + 1_000_000 + offset[did]
        clocks[did].add_pong(t_send, ph, ph + 200_000, t_send + 2_200_000)

    t0 = 1_000_000_000_000
    for k in range(50):                                  # synced at 10 Hz before tracking
        for did in ids:
            pong(did, t0 - 5_000_000_000 + k * 100_000_000)
    resume = t0 + 3_000_000_000
    ping_every = 500_000_000
    next_ping = t0
    worst_future = -math.inf
    modes_after = []
    for k in range(int(6e9 / FRAME_NS)):
        now = t0 + k * FRAME_NS
        if now >= resume and offset[ids[0]] < 5_000_000_000_000 + 600_000_000_000:
            for did in ids:                              # the hub slept for 600 s
                offset[did] += 600_000_000_000
            ping_every = 100_000_000                     # phones "came online" again: fast sync
        if now >= next_ping:
            for did in ids:
                pong(did, now)
                if clocks[did].resets != resets[did]:
                    resets[did] = clocks[did].resets
                    eng.reset_device(did)
            next_ping = now + ping_every
        tc = now - 30_000_000
        for i, did in enumerate(ids):
            if clocks[did].ready:
                eng.on_frame(_pkt(did, kp[i], k), clocks[did].phone_to_hub(tc + offset[did]), now)
            latest = eng.buffers.buffers[did].latest_ns
            if latest is not None:
                worst_future = max(worst_future, latest - now)
        res = eng.step(now)
        if now > resume + 2_000_000_000 and res is not None:
            modes_after.extend(pc["sample"] for pc in res.per_camera.values())
    assert worst_future <= 100_000_000
    assert all(c.resets == 1 for c in clocks.values())
    assert modes_after and all(m == "interp" for m in modes_after)
    ds = eng.device_stats()
    assert all(ds[did]["bad_time"] > 0 and ds[did]["contributing"] for did in ids)
    assert eng.delay_ns / 1e6 < 60.0


def test_pose_time_never_goes_back_when_the_fixed_delay_is_raised():
    cams = H.make_cameras(3)
    eng = FusionEngine(EngineConfig(), H.make_calibration(cams), layout_id=1)
    _X, kp = _rest_views(cams)
    t0 = 1_000_000_000_000
    stamps = []
    for k in range(300):
        now = t0 + k * FRAME_NS
        for i, c in enumerate(cams):
            eng.on_frame(_pkt(c.device_id, kp[i], k), now - 30_000_000, now)
        if k == 60:
            assert eng.set_fixed_delay(1000.0) == 1000.0
        if k == 250:
            assert eng.set_fixed_delay(None) is None
        res = eng.step(now)
        if res is not None:
            stamps.append(res.timestamp_ns)
    assert len(stamps) > 250
    assert np.all(np.diff(stamps) > 0)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            eng.set_fixed_delay(bad)
        with pytest.raises(ValueError):
            eng.set_filter_strength(bad)
    assert eng.set_fixed_delay(5000.0) == 1000.0
