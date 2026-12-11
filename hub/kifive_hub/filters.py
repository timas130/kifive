"""Vectorised One Euro filter with per-element parameters and short-gap hold (SPEC 7.4).

One Euro (Casiez et al. 2012), per coordinate::

    dx      = (x - x_prev_hat) / dt
    edx     = lowpass(dx, alpha(dt, d_cutoff))
    cutoff  = min_cutoff + beta * |edx| * speed_scale
    x_hat   = lowpass(x, alpha(dt, cutoff)),      alpha(dt, fc) = 1 / (1 + 1 / (2 pi fc dt))

``speed_scale`` states the unit in which ``beta`` is meant. The SPEC defaults (body ``beta =
0.05``) are pixel-style values; applied to metres they would make the speed adaptation
ineffective (+0.05 Hz per m/s, i.e. a fixed 1.2 Hz low-pass with ~13 cm lag at 1 m/s), so the
engine filters positions with ``speed_scale = 1000`` (speed in mm/s, 1 mm ~ 1 px at 3 m).

Gaps: an element that is missing for at most ``hold_ns`` keeps its last filtered value (reported
valid, ``held``); beyond that it becomes invalid (NaN) and the filter restarts when it returns.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["OneEuroFilter", "one_euro_alpha"]


def one_euro_alpha(dt_s: np.ndarray | float, cutoff_hz: np.ndarray | float) -> np.ndarray:
    """Smoothing factor of a first-order low-pass with cutoff ``cutoff_hz`` sampled at ``dt_s``."""
    r = 2.0 * math.pi * np.asarray(cutoff_hz, dtype=np.float64) * np.asarray(dt_s, dtype=np.float64)
    return r / (r + 1.0)


class OneEuroFilter:
    """One Euro filter over ``N`` elements of dimension ``D``.

    ``min_cutoff`` and ``beta`` may be scalars or ``(N,)`` arrays (per element parameters).
    """

    def __init__(self, num: int, dim: int = 3, min_cutoff: float | np.ndarray = 1.0,
                 beta: float | np.ndarray = 0.0, d_cutoff: float = 1.0, speed_scale: float = 1.0,
                 hold_ns: int = 150_000_000, default_dt_s: float = 1.0 / 60.0) -> None:
        self.num = int(num)
        self.dim = int(dim)
        self.min_cutoff = np.broadcast_to(np.asarray(min_cutoff, dtype=np.float64), (self.num,)).copy()
        self.beta = np.broadcast_to(np.asarray(beta, dtype=np.float64), (self.num,)).copy()
        self.d_cutoff = float(d_cutoff)
        self.speed_scale = float(speed_scale)
        self.hold_ns = int(hold_ns)
        self.default_dt_s = float(default_dt_s)
        self.reset()

    def reset(self) -> None:
        self._x = np.full((self.num, self.dim), np.nan)
        self._dx = np.zeros((self.num, self.dim))
        self._t_upd = np.zeros(self.num, dtype=np.int64)     # time of the last real update
        self._t_seen = np.zeros(self.num, dtype=np.int64)    # time the element was last valid
        self._init = np.zeros(self.num, dtype=bool)

    @property
    def value(self) -> np.ndarray:
        return self._x

    def __call__(self, t_ns: int, x: np.ndarray, valid: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter one sample.

        ``x`` ``(N, D)``; ``valid`` ``(N,)`` (default: all finite). Returns ``(x_hat, valid_out,
        held)``: ``x_hat`` is NaN where ``valid_out`` is False; ``held`` marks elements reported
        from their last value because the input was missing.
        """
        t_ns = int(t_ns)
        x = np.asarray(x, dtype=np.float64).reshape(self.num, self.dim)
        if valid is None:
            valid = np.all(np.isfinite(x), axis=1)
        else:
            valid = np.asarray(valid, dtype=bool) & np.all(np.isfinite(x), axis=1)

        upd = valid & self._init
        new = valid & ~self._init
        if np.any(upd):
            dt = (t_ns - self._t_upd[upd]) / 1e9
            dt = np.where(dt > 0, dt, self.default_dt_s)[:, None]
            xp = self._x[upd]
            xi = x[upd]
            dx = (xi - xp) / dt
            ad = one_euro_alpha(dt, self.d_cutoff)
            edx = self._dx[upd] + ad * (dx - self._dx[upd])
            cutoff = self.min_cutoff[upd][:, None] + self.beta[upd][:, None] * np.abs(edx) * self.speed_scale
            a = one_euro_alpha(dt, cutoff)
            self._x[upd] = xp + a * (xi - xp)
            self._dx[upd] = edx
        if np.any(new):
            self._x[new] = x[new]
            self._dx[new] = 0.0
            self._init[new] = True
        self._t_upd[valid] = t_ns
        self._t_seen[valid] = t_ns

        missing = ~valid & self._init
        held = np.zeros(self.num, dtype=bool)
        if np.any(missing):
            age = t_ns - self._t_seen
            hold = missing & (age <= self.hold_ns)
            drop = missing & ~hold
            held = hold
            if np.any(drop):
                self._init[drop] = False
                self._x[drop] = np.nan
                self._dx[drop] = 0.0
        valid_out = valid | held
        out = self._x.copy()
        out[~valid_out] = np.nan
        return out, valid_out, held
