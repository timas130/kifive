"""Clock model (SPEC 7.1): offset + 40 ppm drift + asymmetric jitter -> < 0.5 ms error."""

from __future__ import annotations

import numpy as np
import pytest

from kifive_hub.clocksync import ClockModel


class SimPhone:
    """Phone clock = hub * (1 + drift) + offset; asymmetric network delays: both directions have
    the same 1 ms base latency, the uplink (phone -> hub, Wi-Fi power save / contention) has much
    larger exponential jitter than the downlink, and 5 % of pongs stall for 40-120 ms."""

    def __init__(self, offset_ns: int, drift_ppm: float, rng: np.random.Generator,
                 down_jitter_ms: float = 0.3, up_jitter_ms: float = 2.0) -> None:
        self.offset = offset_ns
        self.drift = drift_ppm * 1e-6
        self.rng = rng
        self.down_jitter = down_jitter_ms * 1e6
        self.up_jitter = up_jitter_ms * 1e6

    def phone_time(self, t_hub: float) -> int:
        return int(round(t_hub * (1.0 + self.drift) + self.offset))

    def hub_time(self, t_phone: int) -> float:
        return (t_phone - self.offset) / (1.0 + self.drift)

    def exchange(self, t_send: int) -> tuple[int, int, int, int]:
        r = self.rng
        down = 1.0e6 + r.exponential(self.down_jitter)    # hub -> phone: 1 ms + small jitter
        up = 1.0e6 + r.exponential(self.up_jitter)        # phone -> hub: 1 ms + large jitter
        if r.random() < 0.05:
            up += r.uniform(40e6, 120e6)                  # occasional huge stall (rejected: RTT > 50 ms)
        proc = r.uniform(0.05e6, 0.6e6)
        t_recv_phone_hub = t_send + down
        t_pr = self.phone_time(t_recv_phone_hub)
        t_ps = self.phone_time(t_recv_phone_hub + proc)
        t_hub_recv = int(t_send + down + proc + up)
        return t_send, t_pr, t_ps, t_hub_recv


def _run(seed: int, drift_ppm: float = 40.0, **jitter):
    rng = np.random.default_rng(seed)
    phone = SimPhone(offset_ns=int(rng.uniform(-5e12, 5e12)), drift_ppm=drift_ppm, rng=rng, **jitter)
    cm = ClockModel()
    t = 1_000_000_000_000
    warm, steady = [], []
    # SPEC 4.5: 10 Hz for the first 10 s after HELLO, then 2 Hz (here 2 more minutes)
    for k in range(100 + 2 * 120):
        t += 100_000_000 if k < 100 else 500_000_000
        cm.add_pong(*phone.exchange(t))
        if cm.ready and k >= 30:
            # map the capture time of a frame taken 30 ms before "now"
            t_cap_hub = t - 30_000_000
            est = cm.phone_to_hub(phone.phone_time(t_cap_hub))
            (warm if k < 100 else steady).append(abs(est - t_cap_hub))
    return cm, np.array(warm), np.array(steady)


@pytest.mark.parametrize("seed", range(6))
def test_offset_drift_and_jitter_below_half_ms(seed):
    cm, warm, steady = _run(seed)
    assert cm.ready and cm.mode == "fit"
    assert steady.max() < 0.5e6, f"max error {steady.max() / 1e6:.3f} ms"
    assert warm.max() < 1.0e6, f"warm-up max error {warm.max() / 1e6:.3f} ms"
    assert abs(cm.drift_ppm - 40.0) < 8.0
    assert cm.rejected > 0                    # stalled pongs were rejected
    st = cm.stats()
    assert st["samples"] == 120 and st["uncertainty_ms"] < 0.5 and st["rtt_ms"] > 2.0


def test_symmetric_jitter_is_unbiased():
    errs = np.concatenate([_run(s, drift_ppm=-60.0, down_jitter_ms=1.5, up_jitter_ms=1.5)[2] for s in range(3)])
    assert errs.max() < 0.35e6 and np.median(errs) < 0.12e6


def test_median_mode_before_five_seconds_and_hub_to_phone():
    rng = np.random.default_rng(9)
    phone = SimPhone(offset_ns=123_456_789_000, drift_ppm=-25.0, rng=rng)
    cm = ClockModel()
    t = 5_000_000_000
    for _ in range(4):
        t += 100_000_000
        cm.add_pong(*phone.exchange(t))
    assert not cm.ready
    cm.add_pong(*phone.exchange(t + 100_000_000))
    assert cm.ready and cm.mode == "median"
    t_hub = t + 150_000_000
    assert abs(cm.phone_to_hub(phone.phone_time(t_hub)) - t_hub) < 1.0e6
    assert abs(cm.hub_to_phone(t_hub) - phone.phone_time(t_hub)) < 1.0e6


def test_rejects_bad_rtt_and_resets_on_clock_jump():
    cm = ClockModel()
    assert not cm.add_pong(0, 10, 5, 100)                   # phone send before receive
    assert not cm.add_pong(0, 0, 0, 60_000_000)             # RTT 60 ms > 50 ms
    off = 1_000_000_000
    t = 0
    for _ in range(10):
        t += 100_000_000
        assert cm.add_pong(t, t + off + 1_000_000, t + off + 1_100_000, t + 2_100_000)
    assert abs(cm.offset_ns - off) < 1e3
    # phone rebooted: new offset. Two outliers are rejected, the third consistent one resets.
    off2 = -7_000_000_000
    res = []
    for _ in range(4):
        t += 100_000_000
        res.append(cm.add_pong(t, t + off2 + 1_000_000, t + off2 + 1_100_000, t + 2_100_000))
    assert res == [False, False, True, True]
    assert cm.resets == 1 and abs(cm.offset_ns - off2) < 1e3
