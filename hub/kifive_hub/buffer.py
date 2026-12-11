"""Per-phone ring buffers, time interpolation and the adaptive output delay (SPEC 7.2).

Frames are keyed by their effective capture time in hub nanoseconds. Each phone's frame interval
is measured from its recent capture times (last ``interval_window`` = 120 intervals, kept beyond
the buffer horizon): the median
``m`` and a high percentile ``h`` (``interval_percentile``, p90). Slow phones deliver irregular
frames (a 15 fps phone whose person detector blocks its pose thread every ~2 s has intervals of
50-67 ms, p90 100 ms and stalls of 300-400 ms), so limits that come from the median alone make
such a phone drop out of the fusion every few frames. Each fusion tick samples every phone at
``T = now - delay``:

* frames ``f0`` (``t0 <= T``) and ``f1`` (``t1 > T``) with ``t1 - t0 <= gap`` where
  ``gap = min(max_gap_ms, max(max_gap_frames * m, gap_hi_factor * h))``: linear interpolation of
  x, y; ``conf = min(conf0, conf1)``;
* only ``f0`` usable and ``T - t0 <= hold`` where
  ``hold = min(hold_max_ms, max(hold_frames * m, hold_hi_factor * h))``: hold ``f0`` with
  ``conf * hold_conf_factor`` while ``T - t0 <= m``, then a confidence that decays linearly to
  ``conf * hold_conf_factor * hold_end_factor`` at ``hold`` (no cliff: a stale view loses weight
  in the triangulation step by step, and drops out once below ``min_conf``);
* otherwise the phone does not contribute this tick.

Defaults: ``max_gap_frames`` 2.5, ``gap_hi_factor`` 3.5, ``max_gap_ms`` 400; ``hold_frames`` 1,
``hold_hi_factor`` 2.5, ``hold_max_ms`` 250, ``hold_conf_factor`` 0.7, ``hold_end_factor`` 0.5.
A regular 60 fps phone (``h = m``) interpolates across up to 3.5 frames (two lost frames) and is
held for up to 2.5 frames; the measured 15 fps phone (``m`` 50-67, ``h`` 100 ms) interpolates
across up to 350 ms and is held for up to 250 ms. A hold older than ``hold_frames`` median
intervals is *stale* (:attr:`SampleInfo.stale`): the engine uses a stale view only where a joint
has no better data (``engine.drop_stale_views``).

``delay`` tracks ``max over contributing phones of (p90(arrival - capture) + h) + 5 ms``, clamped
to ``[delay_min, delay_max]`` (15, 250 ms) and smoothed (fast attack, slow release) so that one late packet
does not shake the output timing. Interpolating at ``T`` needs the first frame captured after
``T`` to have arrived, which is up to one frame interval later than the frame at ``T``: without
the frame interval most ticks would fall back to "hold". The interval is the phone's high
percentile ``h`` (not ``1 / median fps``), so the next frame has arrived for most ticks also when
the intervals are irregular. When the clamp limits the delay (:attr:`DelayController.limited`) the
dashboard says so. The delay never rises faster than half the elapsed time, so the pose time ``T``
always moves forward.

Frames whose mapped capture time is impossible (later than ``t_recv + 100 ms``) or useless (older
than ``t_recv - 1 s``) are dropped and counted per phone as ``bad_time``: a phone with a wrong time
base or a stale clock model never enters the buffers or the delay statistics.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

__all__ = ["FrameBuffer", "DelayController", "SyncBuffers", "SampleInfo", "SampleRules"]


@dataclass
class SampleInfo:
    """How a phone's sample for one tick was obtained."""

    mode: str            # "interp" | "hold" | "none"
    t0_ns: int = 0
    t1_ns: int = 0
    image_size: tuple[int, int] = (0, 0)
    conf_factor: float = 1.0     # factor applied to the confidences (hold)
    stale: bool = False          # a hold older than ``hold_frames`` median intervals


@dataclass
class SampleRules:
    """Interpolation / hold limits relative to a phone's frame intervals (module docstring)."""

    max_gap_frames: float = 2.5      # interpolation gap: x median interval ...
    gap_hi_factor: float = 3.5       # ... or x high-percentile interval (the larger) ...
    max_gap_ms: float = 400.0        # ... at most this
    hold_frames: float = 1.0         # hold: x median interval ...
    hold_hi_factor: float = 2.5      # ... or x high-percentile interval (the larger) ...
    hold_max_ms: float = 250.0       # ... at most this
    hold_conf_factor: float = 0.7    # conf factor of a hold within one median interval
    hold_end_factor: float = 0.5     # extra factor reached (linearly) at the end of the hold

    def limits(self, median_ns: float, hi_ns: float) -> tuple[float, float]:
        """``(gap_ns, hold_ns)`` for a phone with median / high-percentile interval."""
        gap = min(self.max_gap_ms * 1e6, max(self.max_gap_frames * median_ns, self.gap_hi_factor * hi_ns))
        hold = min(self.hold_max_ms * 1e6, max(self.hold_frames * median_ns, self.hold_hi_factor * hi_ns))
        return gap, hold

    def hold_factor(self, age_ns: float, median_ns: float, hold_ns: float) -> float:
        """Confidence factor of a frame held for ``age_ns`` (``hold_ns`` = the hold limit)."""
        f = self.hold_conf_factor
        if age_ns <= median_ns or hold_ns <= median_ns:
            return f
        a = min(1.0, (age_ns - median_ns) / (hold_ns - median_ns))
        return f * (1.0 - a * (1.0 - self.hold_end_factor))


def _quantile_sorted(d: np.ndarray, q: float) -> float:
    """``np.percentile(d, q)`` (linear interpolation) of an ascending, non-empty array."""
    x = (d.size - 1) * min(max(q, 0.0), 100.0) / 100.0
    i = int(x)
    if i + 1 >= d.size:
        return float(d[-1])
    return float(d[i] + (x - i) * (d[i + 1] - d[i]))


class FrameBuffer:
    """Time-ordered ring buffer of one phone's decoded keypoint frames."""

    def __init__(self, num_kpts: int, capacity: int = 256, horizon_ns: int = 1_500_000_000,
                 latency_window: int = 120, default_fps: float = 60.0, interval_window: int = 120,
                 interval_percentile: float = 90.0) -> None:
        self.num_kpts = int(num_kpts)
        self.capacity = int(capacity)
        self.horizon_ns = int(horizon_ns)
        self._t = np.zeros(self.capacity, dtype=np.int64)
        self._k = np.zeros((self.capacity, self.num_kpts, 3), dtype=np.float32)
        self._size = np.zeros((self.capacity, 2), dtype=np.int32)
        self._n = 0                         # number of valid entries, stored sorted in [0, n)
        self._lat = np.zeros(int(latency_window), dtype=np.float64)
        self._lat_n = 0
        self._lat_i = 0
        self.default_fps = float(default_fps)
        self.frames_received = 0
        self.frames_dropped_late = 0
        self.frames_bad_time = 0
        self.last_recv_ns = 0
        self.last_bad_time_ns: int | None = None
        self.interval_window = int(interval_window)
        self.interval_percentile = float(interval_percentile)
        # capture times of the last interval_window + 1 frames, sorted, kept beyond the buffer
        # horizon: a 15 fps phone has only ~22 frames in 1.5 s, too few for a p90 that sees its
        # periodic stalls
        self._ts = np.zeros(self.interval_window + 1, dtype=np.int64)
        self._ts_n = 0
        self._iv_cache: tuple[float, float, float] | None = None
        self.latency_refresh = 6
        self._lat_cache: tuple | None = None
        self._lat_dirty = 0

    # ------------------------------------------------------------------ input
    def push(self, t_capture_ns: int, kpts: np.ndarray, t_recv_ns: int,
             image_size: tuple[int, int] = (0, 0)) -> None:
        """Insert a frame (out-of-order arrivals are inserted in place; equal times replace)."""
        t = int(t_capture_ns)
        self.frames_received += 1
        self.last_recv_ns = max(self.last_recv_ns, int(t_recv_ns))
        lat = float(int(t_recv_ns) - t)
        self._lat[self._lat_i] = lat
        self._lat_i = (self._lat_i + 1) % self._lat.size
        self._lat_n = min(self._lat_n + 1, self._lat.size)
        self._lat_dirty += 1
        self._iv_cache = None

        n = self._n
        if n and t < int(self._t[n - 1]) - self.horizon_ns:
            self.frames_dropped_late += 1
            return
        pos = int(np.searchsorted(self._t[:n], t)) if n else 0
        if pos < n and int(self._t[pos]) == t:
            self._k[pos] = kpts
            self._size[pos] = image_size
            return
        if n == self.capacity:
            # drop the oldest
            if pos == 0:
                self.frames_dropped_late += 1
                return
            self._t[: n - 1] = self._t[1:n]
            self._k[: n - 1] = self._k[1:n]
            self._size[: n - 1] = self._size[1:n]
            n -= 1
            pos -= 1
        if pos < n:
            self._t[pos + 1: n + 1] = self._t[pos:n].copy()
            self._k[pos + 1: n + 1] = self._k[pos:n].copy()
            self._size[pos + 1: n + 1] = self._size[pos:n].copy()
        self._t[pos] = t
        self._k[pos] = kpts
        self._size[pos] = image_size
        self._n = n + 1
        self._trim()
        self._push_time(t)

    def _push_time(self, t: int) -> None:
        """Insert a capture time into the sorted interval window (drop the oldest when full)."""
        m = self._ts_n
        ts = self._ts
        pos = int(np.searchsorted(ts[:m], t))
        if pos < m and int(ts[pos]) == t:
            return
        if m == ts.size:
            if pos == 0:
                return
            ts[: m - 1] = ts[1:m]
            m -= 1
            pos -= 1
        if pos < m:
            ts[pos + 1: m + 1] = ts[pos:m].copy()
        ts[pos] = t
        self._ts_n = m + 1

    def _trim(self) -> None:
        n = self._n
        if n < 2:
            return
        cutoff = int(self._t[n - 1]) - self.horizon_ns
        k = int(np.searchsorted(self._t[:n], cutoff))
        if k > 0:
            m = n - k
            self._t[:m] = self._t[k:n]
            self._k[:m] = self._k[k:n]
            self._size[:m] = self._size[k:n]
            self._n = m

    def clear(self) -> None:
        """Forget the buffered frames, the latency and the interval windows (the counters are kept)."""
        self._n = 0
        self._ts_n = 0
        self._lat_n = 0
        self._lat_i = 0
        self._iv_cache = None
        self._lat_cache = None
        self._lat_dirty = 0

    # ------------------------------------------------------------------ stats
    def __len__(self) -> int:
        return self._n

    @property
    def latest_ns(self) -> int | None:
        return int(self._t[self._n - 1]) if self._n else None

    def _intervals(self) -> np.ndarray:
        d = np.diff(self._ts[: self._ts_n])
        return d[d > 0]

    def interval_stats(self) -> tuple[float, float, float]:
        """``(median, high percentile, max)`` of the recent capture intervals in ns (the last
        ``interval_window`` intervals, also beyond the buffer horizon; ``1 / default_fps`` each
        before 3 frames). Cached until the next push."""
        if self._iv_cache is not None:
            return self._iv_cache
        d0 = 1e9 / self.default_fps
        out = (d0, d0, d0)
        if self._ts_n >= 3:
            d = self._intervals()
            if d.size:
                d = np.sort(d).astype(np.float64)     # one sort for all three (np.percentile is slow)
                lo, hi = 1e6, 1e9                    # 1000 fps .. 1 fps
                med = float(np.clip(_quantile_sorted(d, 50.0), lo, hi))
                p = float(np.clip(_quantile_sorted(d, self.interval_percentile), med, hi))
                out = (med, p, float(np.clip(d[-1], med, hi)))
        self._iv_cache = out
        return out

    def interval_summary(self, long_ms: float = 150.0, long_factor: float = 3.0) -> dict | None:
        """Recent capture intervals for the dashboard: ``p50`` / ``p90`` / ``max`` (ms) and ``long``,
        the number of gaps of at least ``max(long_ms, long_factor x median)`` (a stalled pose
        thread, Wi-Fi outages). ``None`` before 3 frames."""
        if self._ts_n < 3:
            return None
        med, hi, mx = self.interval_stats()
        lim = max(long_ms * 1e6, long_factor * med)
        return {"p50": round(med / 1e6, 1), "p90": round(hi / 1e6, 1), "max": round(mx / 1e6, 1),
                "long": int(np.count_nonzero(self._intervals() >= lim))}

    @property
    def fps(self) -> float:
        """Frame rate from the median capture interval of the buffered frames."""
        return 1e9 / self.interval_stats()[0]

    @property
    def interval_hi_ns(self) -> float:
        """High percentile (``interval_percentile``) of the recent capture intervals (ns)."""
        return self.interval_stats()[1]

    def latency_percentile(self, q: float = 90.0) -> float | None:
        """Percentile of (arrival - capture) in ns over the recent window (cached; recomputed
        after every ``latency_refresh`` new frames)."""
        if self._lat_n == 0:
            return None
        if self._lat_cache is None or self._lat_cache[0] != q or self._lat_dirty >= self.latency_refresh:
            self._lat_cache = (q, float(np.percentile(self._lat[: self._lat_n], q)))
            self._lat_dirty = 0
        return self._lat_cache[1]

    # ------------------------------------------------------------------ sampling
    def sample(self, T: int, rules: SampleRules | None = None, out: np.ndarray | None = None
               ) -> tuple[np.ndarray | None, SampleInfo]:
        """Keypoints ``(K, 3)`` at hub time ``T`` (see module docstring), or ``None``."""
        n = self._n
        if n == 0:
            return None, SampleInfo("none")
        r = rules or _DEFAULT_RULES
        T = int(T)
        med, hi, _ = self.interval_stats()
        gap_ns, hold_ns = r.limits(med, hi)
        i1 = int(np.searchsorted(self._t[:n], T, side="right"))   # first index with t > T
        i0 = i1 - 1
        if out is None:
            out = np.empty((self.num_kpts, 3), dtype=np.float32)
        if i0 >= 0 and i1 < n:
            t0 = int(self._t[i0])
            t1 = int(self._t[i1])
            if t1 - t0 <= gap_ns:
                a = (T - t0) / float(t1 - t0)
                k0 = self._k[i0]
                k1 = self._k[i1]
                out[:, :2] = k0[:, :2] + np.float32(a) * (k1[:, :2] - k0[:, :2])
                out[:, 2] = np.minimum(k0[:, 2], k1[:, 2])
                return out, SampleInfo("interp", t0, t1, (int(self._size[i0, 0]), int(self._size[i0, 1])))
        if i0 >= 0:
            t0 = int(self._t[i0])
            if T - t0 <= hold_ns:
                f = r.hold_factor(T - t0, med, hold_ns)
                out[:] = self._k[i0]
                out[:, 2] *= np.float32(f)
                return out, SampleInfo("hold", t0, t0, (int(self._size[i0, 0]), int(self._size[i0, 1])), f,
                                       T - t0 > r.hold_frames * med)
        return None, SampleInfo("none")


_DEFAULT_RULES = SampleRules()


class DelayController:
    """Adaptive output delay (SPEC 7.2).

    ``target = max over phones (need) + margin`` clamped to ``[min, max]``, where a phone's need is
    ``p90 latency + its p90 frame interval`` (computed by :meth:`SyncBuffers.update_delay`);
    :attr:`need_ns` keeps the unclamped value and :attr:`limited` tells whether the adaptive
    delay is held below it by ``max`` (slow phones: frames are then held or continued from fewer
    views instead of interpolated). The delay
    moves toward the target with time constant ``rise_tau_s`` when it must grow and ``fall_tau_s``
    when it may shrink (exponential smoothing in continuous time, so the tick rate does not matter).
    A rise is limited to ``max_rise_rate`` times the elapsed time (< 1), so ``T = now - delay``
    never goes backwards, also when ``[min, max]`` is raised at runtime (fixed delay).
    """

    def __init__(self, min_ms: float = 15.0, max_ms: float = 250.0, margin_ms: float = 5.0,
                 initial_ms: float = 40.0, rise_tau_s: float = 0.25, fall_tau_s: float = 3.0,
                 percentile: float = 90.0, max_rise_rate: float = 0.5) -> None:
        self.min_ns = float(min_ms) * 1e6
        self.max_ns = float(max_ms) * 1e6
        self.margin_ns = float(margin_ms) * 1e6
        self.rise_tau_s = float(rise_tau_s)
        self.fall_tau_s = float(fall_tau_s)
        self.percentile = float(percentile)
        self.max_rise_rate = float(np.clip(max_rise_rate, 0.0, 1.0))
        self.delay_ns = float(np.clip(float(initial_ms) * 1e6, self.min_ns, self.max_ns))
        self.target_ns = self.delay_ns
        self.need_ns: float | None = None
        self._last_ns: int | None = None

    @property
    def adaptive(self) -> bool:
        return self.max_ns > self.min_ns

    @property
    def limited(self) -> bool:
        """The adaptive delay is clamped below what the phones need (by more than 1 ms)."""
        return self.adaptive and self.need_ns is not None and self.need_ns > self.max_ns + 1e6

    def update(self, now_ns: int, needs_ns: list[float]) -> float:
        """Advance to ``now_ns``; ``needs_ns`` = each phone's need (ns, margin not included).
        Without values the previous target is kept (clamped to the current ``[min, max]``)."""
        needs = [v for v in needs_ns if v is not None and math.isfinite(v)]
        self.need_ns = max(needs) + self.margin_ns if needs else None
        if needs:
            self.target_ns = self.need_ns
        self.target_ns = float(np.clip(self.target_ns, self.min_ns, self.max_ns))
        if self._last_ns is None:
            dt_ns = 0
            if needs:
                self.delay_ns = self.target_ns
        else:
            dt_ns = max(0, int(now_ns) - self._last_ns)
        self._last_ns = int(now_ns)
        if dt_ns > 0:
            rising = self.target_ns > self.delay_ns
            tau = self.rise_tau_s if rising else self.fall_tau_s
            a = 1.0 - math.exp(-dt_ns / 1e9 / max(tau, 1e-6))
            step = a * (self.target_ns - self.delay_ns)
            if rising:
                step = min(step, self.max_rise_rate * dt_ns)
            self.delay_ns += step
        return self.delay_ns

    def reset(self, initial_ms: float | None = None) -> None:
        if initial_ms is not None:
            self.delay_ns = float(np.clip(initial_ms * 1e6, self.min_ns, self.max_ns))
        self._last_ns = None


class SyncBuffers:
    """All phones' buffers plus the delay controller."""

    def __init__(self, num_kpts: int, horizon_ns: int = 1_500_000_000, capacity: int = 256,
                 delay: DelayController | None = None, rules: SampleRules | None = None,
                 stale_ns: int = 2_000_000_000, max_future_ns: int = 100_000_000,
                 max_latency_ns: int = 1_000_000_000, interval_percentile: float = 90.0) -> None:
        self.num_kpts = int(num_kpts)
        self.horizon_ns = int(horizon_ns)
        self.capacity = int(capacity)
        self.delay = delay or DelayController()
        self.rules = rules or SampleRules()
        self.interval_percentile = float(interval_percentile)
        self.stale_ns = int(stale_ns)
        self.max_future_ns = int(max_future_ns)
        self.max_latency_ns = int(max_latency_ns)
        self.buffers: dict[str, FrameBuffer] = {}

    def _buffer(self, device_id: str) -> FrameBuffer:
        buf = self.buffers.get(device_id)
        if buf is None:
            buf = FrameBuffer(self.num_kpts, capacity=self.capacity, horizon_ns=self.horizon_ns,
                              interval_percentile=self.interval_percentile)
            self.buffers[device_id] = buf
        return buf

    def time_ok(self, t_capture_ns: int, t_recv_ns: int) -> bool:
        """``t_recv - max_latency <= t_capture <= t_recv + max_future`` (else the capture time is
        physically impossible or too old to be of any use)."""
        lat = int(t_recv_ns) - int(t_capture_ns)
        return -self.max_future_ns <= lat <= self.max_latency_ns

    def push(self, device_id: str, t_capture_ns: int, kpts: np.ndarray, t_recv_ns: int,
             image_size: tuple[int, int] = (0, 0)) -> bool:
        """Buffer one frame. Returns ``False`` (and counts it as ``bad_time``) when its capture
        time fails :meth:`time_ok`: such a frame is neither buffered nor used for the latency."""
        buf = self._buffer(device_id)
        if not self.time_ok(t_capture_ns, t_recv_ns):
            buf.frames_bad_time += 1
            buf.last_bad_time_ns = int(t_recv_ns)
            return False
        buf.push(t_capture_ns, kpts, t_recv_ns, image_size)
        return True

    def is_fresh(self, device_id: str, now_ns: int) -> bool:
        """The phone delivered a usable frame within ``stale_ns``."""
        buf = self.buffers.get(device_id)
        return buf is not None and buf.frames_received > 0 and int(now_ns) - buf.last_recv_ns <= self.stale_ns

    def delay_need_ns(self, device_id: str) -> float | None:
        """Delay this phone needs for interpolation: ``p90 latency + p90 frame interval`` (ns; the
        interval percentile is ``interval_percentile``)."""
        buf = self.buffers.get(device_id)
        if buf is None:
            return None
        p = buf.latency_percentile(self.delay.percentile)
        return None if p is None else p + buf.interval_hi_ns

    def update_delay(self, now_ns: int, device_ids: Iterable[str] | None = None) -> int:
        """Recompute the adaptive delay from the phones that sent data recently (only those in
        ``device_ids`` when given: the phones that contribute to the pose)."""
        ids = self.buffers.keys() if device_ids is None else device_ids
        needs = []
        for did in ids:
            if not self.is_fresh(did, now_ns):
                continue
            need = self.delay_need_ns(did)
            if need is not None:
                needs.append(need)
        return int(round(self.delay.update(now_ns, needs)))

    def sample(self, device_id: str, T: int, out: np.ndarray | None = None) -> tuple[np.ndarray | None, SampleInfo]:
        buf = self.buffers.get(device_id)
        if buf is None:
            return None, SampleInfo("none")
        return buf.sample(T, self.rules, out=out)

    def remove(self, device_id: str) -> None:
        self.buffers.pop(device_id, None)

    def reset_device(self, device_id: str) -> None:
        """Forget one phone's frames and latency window (its clock model was reset)."""
        buf = self.buffers.get(device_id)
        if buf is not None:
            buf.clear()

    def clear(self) -> None:
        for b in self.buffers.values():
            b.clear()

    def stats(self, now_ns: int) -> dict[str, dict]:
        out = {}
        for did, b in self.buffers.items():
            p = b.latency_percentile(90.0)
            out[did] = {
                "frames": b.frames_received,
                "buffered": len(b),
                "fps": round(b.fps, 2),
                "latency_p90_ms": None if p is None else p / 1e6,
                "dropped_late": b.frames_dropped_late,
                "bad_time": b.frames_bad_time,
                "age_ms": (now_ns - b.last_recv_ns) / 1e6 if b.last_recv_ns else None,
            }
        return out
