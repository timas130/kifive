"""Per-phone clock model (SPEC 7.1): NTP-style offset samples -> robust linear fit.

Per pong (hub clock ``t_hub_*``, phone clock ``t_phone_*``, all ns)::

    offset = ((t_phone_recv - t_hub_send) + (t_phone_send - t_hub_recv)) / 2     # phone - hub
    rtt    = (t_hub_recv - t_hub_send) - (t_phone_send - t_phone_recv)

The model keeps the last 120 accepted samples (RTT <= 50 ms), takes the 30 % with the lowest
RTT (their offsets are least disturbed by queuing delay) and fits
``offset(t_hub) = a + b (t_hub - t0)`` by least squares when those samples span >= 5 s, else uses
their median offset. ``b`` is the relative frequency error (drift); with a symmetric minimum
path delay the low-RTT samples are unbiased.

Large timestamps are handled as Python ints relative to a reference so float64 keeps
sub-nanosecond resolution.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

__all__ = ["ClockModel", "ClockSample"]


@dataclass(frozen=True)
class ClockSample:
    t_hub_ns: int        # midpoint of the ping's send and the pong's receive (hub clock)
    offset_ns: float     # phone - hub
    rtt_ns: float


class ClockModel:
    """Maps phone timestamps to hub time for one phone."""

    def __init__(self, max_samples: int = 120, keep_fraction: float = 0.30,
                 min_fit_span_s: float = 5.0, max_rtt_ms: float = 50.0, min_ready: int = 5,
                 jump_reset_ms: float = 500.0) -> None:
        self.max_samples = int(max_samples)
        self.keep_fraction = float(keep_fraction)
        self.min_fit_span_ns = int(min_fit_span_s * 1e9)
        self.max_rtt_ns = float(max_rtt_ms) * 1e6
        self.min_ready = int(min_ready)
        self.jump_reset_ns = float(jump_reset_ms) * 1e6
        self._samples: deque[ClockSample] = deque(maxlen=self.max_samples)
        self.rejected = 0
        self.resets = 0
        self._jump_streak = 0
        # fitted model: offset(t_hub) = a + b * (t_hub - t0)
        self._t0 = 0
        self._a = 0.0
        self._b = 0.0
        self._fitted = False
        self.offset_ns: float = 0.0
        self.drift_ppm: float = 0.0
        self.rtt_ns: float = 0.0
        self.uncertainty_ns: float = 0.0
        self.mode = "none"

    # ------------------------------------------------------------------ input
    def add_pong(self, t_hub_send_ns: int, t_phone_recv_ns: int, t_phone_send_ns: int,
                 t_hub_recv_ns: int) -> bool:
        """Add one ping/pong exchange. Returns ``True`` if the sample was accepted."""
        t_hub_send_ns = int(t_hub_send_ns)
        t_hub_recv_ns = int(t_hub_recv_ns)
        t_phone_recv_ns = int(t_phone_recv_ns)
        t_phone_send_ns = int(t_phone_send_ns)
        rtt = (t_hub_recv_ns - t_hub_send_ns) - (t_phone_send_ns - t_phone_recv_ns)
        if rtt < 0 or rtt > self.max_rtt_ns or t_phone_send_ns < t_phone_recv_ns:
            self.rejected += 1
            return False
        # integer arithmetic first: the two terms are differences of large timestamps
        offset = ((t_phone_recv_ns - t_hub_send_ns) + (t_phone_send_ns - t_hub_recv_ns)) / 2.0
        t_mid = (t_hub_send_ns + t_hub_recv_ns) // 2
        if self._fitted and len(self._samples) >= self.min_ready:
            resid = offset - self._predict_offset(t_mid)
            if abs(resid) > self.jump_reset_ns:
                # The phone clock jumped (reboot / app reinstall with a new device clock) or a
                # stale pong arrived. Require 3 consecutive consistent outliers before resetting.
                self._jump_streak += 1
                if self._jump_streak < 3:
                    self.rejected += 1
                    return False
                self._samples.clear()
                self._fitted = False
                self.resets += 1
            self._jump_streak = 0
        self._samples.append(ClockSample(t_mid, float(offset), float(rtt)))
        self._refit()
        return True

    # ------------------------------------------------------------------ model
    @property
    def ready(self) -> bool:
        """At least ``min_ready`` accepted samples."""
        return len(self._samples) >= self.min_ready

    @property
    def num_samples(self) -> int:
        return len(self._samples)

    def _predict_offset(self, t_hub_ns: int) -> float:
        return self._a + self._b * float(int(t_hub_ns) - self._t0)

    def _refit(self) -> None:
        n = len(self._samples)
        if n == 0:
            self._fitted = False
            return
        t_ref = self._samples[-1].t_hub_ns
        t = np.fromiter((s.t_hub_ns - t_ref for s in self._samples), dtype=np.float64, count=n)
        off = np.fromiter((s.offset_ns for s in self._samples), dtype=np.float64, count=n)
        rtt = np.fromiter((s.rtt_ns for s in self._samples), dtype=np.float64, count=n)
        k = max(min(n, 3), int(np.ceil(self.keep_fraction * n)))
        sel = np.argsort(rtt, kind="stable")[:k]
        ts, os_ = t[sel], off[sel]
        span = float(ts.max() - ts.min())
        if span >= self.min_fit_span_ns and k >= 3:
            # least squares line through (ts, os_), centred for conditioning
            tm = float(ts.mean())
            om = float(os_.mean())
            dt = ts - tm
            denom = float(np.dot(dt, dt))
            b = float(np.dot(dt, os_ - om) / denom) if denom > 0 else 0.0
            a = om - b * tm               # offset at t_ref
            self.mode = "fit"
        else:
            a = float(np.median(os_))
            b = 0.0
            self.mode = "median"
        self._t0 = t_ref
        self._a = a
        self._b = b
        self._fitted = True
        resid = os_ - (a + b * ts)
        self.uncertainty_ns = float(np.median(np.abs(resid)))
        self.rtt_ns = float(np.median(rtt))
        self.drift_ppm = b * 1e6
        self.offset_ns = a

    # ------------------------------------------------------------------ mapping
    def offset_at(self, t_hub_ns: int) -> float:
        """Modelled offset (phone - hub, ns) at hub time ``t_hub_ns``."""
        return self._predict_offset(t_hub_ns) if self._fitted else 0.0

    def phone_to_hub(self, t_phone_ns: int) -> int:
        """Phone timestamp -> hub timestamp (ns).

        Solves ``t_hub = t_phone - offset(t_hub)`` with ``offset`` linear in ``t_hub``:
        ``t_hub - t0 = (t_phone - t0 - a) / (1 + b)``.
        """
        if not self._fitted:
            return int(t_phone_ns)
        rel = float(int(t_phone_ns) - self._t0)
        return self._t0 + int(round((rel - self._a) / (1.0 + self._b)))

    def hub_to_phone(self, t_hub_ns: int) -> int:
        """Hub timestamp -> phone timestamp (ns)."""
        return int(t_hub_ns) + int(round(self.offset_at(t_hub_ns)))

    def reset(self) -> None:
        self._samples.clear()
        self._fitted = False
        self._a = self._b = 0.0
        self.offset_ns = self.drift_ppm = self.rtt_ns = self.uncertainty_ns = 0.0
        self.mode = "none"
        self._jump_streak = 0

    def stats(self) -> dict:
        return {
            "ready": self.ready,
            "samples": len(self._samples),
            "mode": self.mode,
            "offset_ms": self.offset_ns / 1e6,
            "drift_ppm": self.drift_ppm,
            "rtt_ms": self.rtt_ns / 1e6,
            "uncertainty_ms": self.uncertainty_ns / 1e6,
            "rejected": self.rejected,
            "resets": self.resets,
        }
