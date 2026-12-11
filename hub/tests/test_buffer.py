"""Buffers and the adaptive delay (SPEC 7.2): interpolation coverage, monotonic pose time,
impossible capture times."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from kifive_hub.buffer import DelayController, SyncBuffers

T0 = 1_000_000_000_000
TICK = 1e9 / 60.0


def _run_phones(fps: float, seconds: float = 20.0, seed: int = 0, latency=None, settle_s: float = 3.0):
    """Three phones at ``fps`` whose frame grids drift against the 60 Hz tick (-200, 0, +200 ppm),
    realistic latency (mid-exposure to arrival: readout + inference + Wi-Fi). Returns the sample
    modes per phone after ``settle_s`` and the delays (ms)."""
    rng = np.random.default_rng(seed)
    if latency is None:
        def latency():
            return 10e6 + rng.normal(20e6, 3e6) + 2e6 + rng.exponential(2e6)
    sb = SyncBuffers(1)
    ids = [f"p{i}" for i in range(3)]
    periods = [1e9 / fps * (1.0 + d) for d in (-200e-6, 0.0, 200e-6)]
    next_cap = [T0 + rng.uniform(0, 1e9 / fps) for _ in ids]
    pending: list[tuple[int, str, int]] = []
    kp = np.zeros((1, 3), np.float32)
    modes = {d: Counter() for d in ids}
    delays = []
    now = float(T0)
    while now < T0 + seconds * 1e9:
        now += TICK
        for i, did in enumerate(ids):
            while next_cap[i] <= now:
                pending.append((int(next_cap[i] + latency()), did, int(next_cap[i])))
                next_cap[i] += periods[i]
        pending.sort()
        while pending and pending[0][0] <= now:
            arrival, did, tc = pending.pop(0)
            sb.push(did, tc, kp, arrival)
        delay = sb.update_delay(int(now))
        if now - T0 > settle_s * 1e9:
            delays.append(delay / 1e6)
            for did in ids:
                modes[did][sb.sample(did, int(now) - delay)[1].mode] += 1
    return modes, np.array(delays)


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_delay_covers_one_frame_interval_so_samples_interpolate(fps):
    modes, delays = _run_phones(fps)
    for did, c in modes.items():
        frac = c["interp"] / sum(c.values())
        assert frac >= 0.95, (did, dict(c))
    # p90 latency ~ 36 ms + one frame interval + 5 ms margin
    assert np.median(delays) == pytest.approx(36.0 + 1000.0 / fps + 5.0, abs=4.0)


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_constant_latency_steady_state_delay(fps):
    modes, delays = _run_phones(fps, seconds=6.0, latency=lambda: 25e6)
    assert np.median(delays) == pytest.approx(25.0 + 1000.0 / fps + 5.0, abs=0.5)
    assert all(c["interp"] == sum(c.values()) for c in modes.values())


def test_delay_rise_keeps_pose_time_monotonic():
    """A fixed delay raised from 40 to 1000 ms at runtime must not make T = now - delay go back."""
    d = DelayController(min_ms=15, max_ms=150, initial_ms=40)
    now = T0
    Ts = []
    for k in range(600):
        now += int(TICK)
        if k == 120:
            d.min_ns = d.max_ns = 1000e6           # what FusionEngine.set_fixed_delay does
        Ts.append(now - d.update(now, [30e6]))
    assert np.all(np.diff(Ts) > 0)
    assert np.min(np.diff(Ts)) >= 0.5 * TICK - 1    # at least half speed while the delay rises
    assert d.delay_ns == pytest.approx(1000e6, rel=1e-3)
    # falling back to the adaptive range is a forward jump of T only
    d.min_ns, d.max_ns = 15e6, 150e6
    for _ in range(60):
        now += int(TICK)
        Ts.append(now - d.update(now, [30e6]))
    assert np.all(np.diff(Ts) > 0)


def test_fixed_delay_without_phones_still_applies():
    d = DelayController(initial_ms=40)
    now = T0
    d.update(now, [20e6])
    assert d.delay_ns == pytest.approx(25e6)
    d.min_ns = d.max_ns = 60e6                       # fixed delay while no phone is streaming
    for _ in range(120):
        now += int(TICK)
        d.update(now, [])
    assert d.target_ns == 60e6
    assert d.delay_ns == pytest.approx(60e6, rel=1e-3)


def test_impossible_capture_times_are_dropped_and_counted():
    sb = SyncBuffers(2)
    kp = np.zeros((2, 3), np.float32)
    t = T0
    assert sb.push("a", t, kp, t + 30_000_000)
    assert not sb.push("a", t + 200_000_000, kp, t + 30_000_000)        # captured after arrival + 100 ms
    assert not sb.push("a", t - 2_000_000_000, kp, t + 30_000_000)      # 2 s old
    assert sb.push("a", t + 50_000_000, kp, t)                           # 50 ms "early": clock slack, kept
    b = sb.buffers["a"]
    assert b.frames_bad_time == 2 and len(b) == 2 and b.frames_received == 2
    assert b.latest_ns == t + 50_000_000
    assert b.latency_percentile(100.0) == pytest.approx(30e6)
    assert sb.stats(t)["a"]["bad_time"] == 2
    # a phone that only ever sent impossible times is listed but never fresh and never sets the delay
    for k in range(10):
        assert not sb.push("bad", t - 7_200_000_000_000 + k, kp, t + k)
    assert sb.buffers["bad"].frames_bad_time == 10 and len(sb.buffers["bad"]) == 0
    assert not sb.is_fresh("bad", t + 10)
    assert sb.delay_need_ns("bad") is None


def test_update_delay_uses_only_the_given_phones_and_reset_device():
    sb = SyncBuffers(1, delay=DelayController(initial_ms=40))
    kp = np.zeros((1, 3), np.float32)
    now = T0
    for k in range(120):
        now += int(TICK)
        sb.push("fast", now - 20_000_000, kp, now)
        sb.push("slow", now - 120_000_000, kp, now)
        sb.update_delay(now, ["fast"])
    assert sb.delay.delay_ns / 1e6 == pytest.approx(20.0 + 1000.0 / 60.0 + 5.0, abs=0.5)
    assert sb.delay_need_ns("slow") / 1e6 == pytest.approx(120.0 + 1000.0 / 60.0, abs=0.5)
    sb.reset_device("slow")
    b = sb.buffers["slow"]
    assert len(b) == 0 and b.latency_percentile() is None and b.frames_received == 120
    assert sb.delay_need_ns("slow") is None
    sb.reset_device("unknown")


# ------------------------------------------------------------------------------- irregular phones
def _slow_phone_frames(seconds: float = 20.0, seed: int = 0, det_period_s: float = 2.0):
    """(capture, arrival) of a 15 fps phone whose person detector stalls it every ~2 s (the timing
    of a measured take: intervals p50 50-67 ms, p90 100 ms, stalls ~330 ms; latency p50 ~115 ms)."""
    from irregular_sim import SlowPhone

    ph = SlowPhone(np.random.default_rng(seed), det_period_s=det_period_s)
    return ph.frames(T0, T0 + int(seconds * 1e9))


def test_limits_follow_the_interval_distribution_of_an_irregular_phone():
    from kifive_hub.buffer import FrameBuffer, SampleRules

    b = FrameBuffer(1)
    frames = _slow_phone_frames(8.0)
    for tc, ta in frames:
        b.push(tc, np.zeros((1, 3), np.float32), ta)
    med, hi, mx = b.interval_stats()
    assert 45e6 <= med <= 70e6 and 60e6 <= hi <= 120e6 and hi > med and mx >= 280e6
    assert b.fps == pytest.approx(1e9 / med)
    s = b.interval_summary()
    assert s["p50"] == pytest.approx(med / 1e6, abs=0.1) and s["long"] >= 2
    r = SampleRules()
    gap, hold = r.limits(med, hi)
    # interpolation across 3.5 x p90 (capped at 400 ms) and holds of 2.5 x p90 (capped at 250 ms),
    # where the median alone gave 2.5 x 50-67 ms and one frame
    assert gap == pytest.approx(min(400e6, 3.5 * hi)) and gap >= 200e6
    assert hold == pytest.approx(min(250e6, 2.5 * hi)) and hold >= 150e6
    # a regular 60 fps phone: 3.5 frames / 2.5 frames
    assert r.limits(16.67e6, 16.67e6) == (pytest.approx(3.5 * 16.67e6), pytest.approx(2.5 * 16.67e6))
    # the absolute caps
    assert r.limits(200e6, 400e6) == (pytest.approx(400e6), pytest.approx(250e6))


def test_hold_confidence_decays_linearly_after_one_frame():
    from kifive_hub.buffer import SampleRules

    r = SampleRules()
    med, hold = 50e6, 250e6
    assert r.hold_factor(10e6, med, hold) == pytest.approx(0.7)
    assert r.hold_factor(50e6, med, hold) == pytest.approx(0.7)
    assert r.hold_factor(150e6, med, hold) == pytest.approx(0.7 * 0.75)
    assert r.hold_factor(250e6, med, hold) == pytest.approx(0.35)
    assert r.hold_factor(400e6, med, hold) == pytest.approx(0.35)
    f = [r.hold_factor(a * 1e6, med, hold) for a in range(0, 260, 10)]
    assert all(x >= y for x, y in zip(f, f[1:]))                    # no cliff, never rising


def _run_slow_phone(sb: SyncBuffers, seconds: float = 20.0, seed: int = 3):
    pending = sorted((ta, tc) for tc, ta in _slow_phone_frames(seconds, seed=seed))
    kp = np.zeros((1, 3), np.float32)
    modes = Counter()
    now = float(T0)
    i = 0
    needs = []
    while now < T0 + seconds * 1e9:
        now += TICK
        while i < len(pending) and pending[i][0] <= now:
            sb.push("slow", pending[i][1], kp, pending[i][0])
            i += 1
        delay = sb.update_delay(int(now))
        if now - T0 > 4e9:
            modes[sb.sample("slow", int(now) - delay)[1].mode] += 1
            needs.append(sb.delay_need_ns("slow") / 1e6)
    n = sum(modes.values())
    return {m: c / n for m, c in modes.items()}, np.array(needs)


def test_irregular_phone_delay_need_uses_the_p90_interval_and_samples_interpolate():
    """A slow, irregular phone: the delay need is p90 latency + p90 interval (not 1 / median fps);
    with the adaptive limits nearly every tick has a sample, where the classic rules (limits from
    the median, one-frame hold, 150 ms delay) leave the phone out of ~1 tick in 5."""
    from kifive_hub.buffer import SampleRules

    sb = SyncBuffers(1)
    modes, needs = _run_slow_phone(sb)
    b = sb.buffers["slow"]
    lat = b.latency_percentile(90)
    assert sb.delay_need_ns("slow") == pytest.approx(lat + b.interval_hi_ns)
    assert b.interval_hi_ns > 1e9 / b.fps + 10e6              # p90 interval > median interval
    assert 200 < np.median(needs) < 300
    assert modes.get("interp", 0) > 0.75 and modes.get("none", 0) < 0.08, modes
    assert sb.delay.delay_ns <= 250e6
    classic = SyncBuffers(1, delay=DelayController(max_ms=150),
                          rules=SampleRules(gap_hi_factor=0.0, hold_hi_factor=0.0))
    old, _ = _run_slow_phone(classic)
    assert old["none"] > 0.15 and old["none"] > 3 * modes.get("none", 0), (old, modes)
    assert classic.delay.limited


def test_delay_controller_reports_when_the_maximum_limits_it():
    d = DelayController(min_ms=15, max_ms=150, initial_ms=40)
    now = T0
    for _ in range(120):
        now += int(TICK)
        d.update(now, [100e6])
    assert not d.limited and d.need_ns == pytest.approx(105e6)
    for _ in range(300):
        now += int(TICK)
        d.update(now, [260e6])
    assert d.limited and d.need_ns == pytest.approx(265e6) and d.delay_ns == pytest.approx(150e6, rel=1e-3)
    d.min_ns = d.max_ns = 100e6                      # a fixed delay is a choice, not a limit
    assert not d.limited
