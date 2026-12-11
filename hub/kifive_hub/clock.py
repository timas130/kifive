"""The hub clock (SPEC 2.2).

Every hub timestamp (datagram receive times, ping send times, the fusion tick, JPEG upload times,
recordings) must come from :func:`now_ns`, never directly from ``time.monotonic_ns``.

``time.perf_counter_ns`` is monotonic and high resolution on every platform: on Linux it is
``CLOCK_MONOTONIC`` (the same clock as ``time.monotonic_ns``), on Windows it is
QueryPerformanceCounter. ``time.monotonic_ns`` on Windows with Python < 3.13 is GetTickCount64,
which advances in 15.6 ms steps and breaks clock sync and the 60 Hz output.
"""

from __future__ import annotations

import time

__all__ = ["now_ns", "now_s"]


def now_ns() -> int:
    """Hub time in integer nanoseconds (monotonic, arbitrary epoch, high resolution)."""
    return time.perf_counter_ns()


def now_s() -> float:
    """Hub time in seconds (same clock as :func:`now_ns`)."""
    return time.perf_counter_ns() / 1e9
