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
