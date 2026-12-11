"""Windows behaviour of the hub, modelled on any platform (SPEC 2.2, 3).

* One hub clock (``kifive_hub.clock.now_ns`` = ``perf_counter_ns``): ``time.monotonic`` is
  GetTickCount64 (15.6 ms steps) on Windows with Python 3.11 / 3.12 and must not be used.
* The fusion tick on Windows is paced by a thread (:class:`kifive_hub.app.Metronome`): asyncio waits
  there end only on the 15.6 ms system timer tick. The model below is an event loop whose
  ``select`` timeouts end on such ticks while ready sockets (``call_soon_threadsafe``) still wake
  it at once, as GetQueuedCompletionStatus does.
* UDP sockets disable ``SIO_UDP_CONNRESET`` (an ICMP port unreachable otherwise stops the
  ProactorEventLoop's read loop on Python < 3.13.16 / 3.14.8), and the hub re-creates its endpoint
  when nothing arrives while phones are online.
"""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import re
import selectors
import socket
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

import kifive_hub
from kifive_hub import app as app_mod
from kifive_hub import clock
from kifive_hub import protocol as P
from kifive_hub.app import HubApp, Metronome
from kifive_hub.config import HubConfig, NetworkConfig
from kifive_hub.net import udp as udp_mod
from kifive_hub.net.phone import PhoneClient
from kifive_hub.net.udp import SIO_UDP_CONNRESET, SIO_UDP_NETRESET, UdpHub, make_udp_socket

TICK_NS = 15_625_000                 # Windows default system timer period

# The metronome thread only runs on Windows. Its timing is still checked here on Linux, but not on
# macOS: on macOS CI runners short sleeps in a background thread overshoot by up to ~120 ms (timer
# coalescing), so the emulated Windows timing says nothing about the hub there. The hub on macOS
# paces its tick with asyncio (covered by the app and integration tests).
METRONOME_TIMING = sys.platform != "darwin"


# ============================================================================================ clock
def test_one_high_resolution_hub_clock_everywhere() -> None:
    assert time.get_clock_info("perf_counter").resolution < 1e-3
    a = clock.now_ns()
    b = clock.now_ns()
    assert 0 <= b - a < 1_000_000
    pkg = Path(kifive_hub.__file__).parent
    offenders = []
    for f in sorted(pkg.rglob("*.py")):
        if f.name == "clock.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\btime\.monotonic(_ns)?\b", line):
                offenders.append(f"{f.relative_to(pkg)}:{i}: {line.strip()}")
    assert offenders == [], "hub time must come from kifive_hub.clock:\n" + "\n".join(offenders)
    assert inspect.signature(UdpHub.__init__).parameters["clock"].default is clock.now_ns
    assert inspect.signature(PhoneClient.__init__).parameters["clock_ns"].default is clock.now_ns


# ============================================================================================ tick pacing
class CoarseTimerSelector(selectors.DefaultSelector):
    """``select`` timeouts end on the next 15.625 ms timer tick (Windows without 1 ms timer
    resolution); a ready file descriptor (the loop's self-pipe after call_soon_threadsafe) still
    ends the wait at once."""

    def select(self, timeout=None):
        if timeout is not None and timeout > 0:
            now = time.perf_counter_ns()
            end = -(-(now + int(timeout * 1e9)) // TICK_NS) * TICK_NS
            timeout = (end - now) / 1e9
        return super().select(timeout)


def _run_ticks(app: HubApp, use_metronome: bool, seconds: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    loop = asyncio.SelectorEventLoop(CoarseTimerSelector())
    times: list[int] = []
    app.tick = lambda now: times.append(now)               # the pacing alone
    app.tick_late_ms.clear()
    period = int(round(1e9 / 60.0))
    try:
        if use_metronome:
            m = Metronome(period, app._tick_at)
            m.start(loop)
            loop.run_until_complete(asyncio.sleep(seconds))
            m.stop()
        else:
            task = loop.create_task(app._tick_loop(period))
            loop.run_until_complete(asyncio.sleep(seconds))
            task.cancel()
            loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
    finally:
        loop.close()
    return np.diff(np.array(times)) / 1e6, np.array(app.tick_late_ms)


def test_metronome_holds_60_hz_where_asyncio_timers_wake_on_the_15_6_ms_tick(tmp_path: Path) -> None:
    app = HubApp(HubConfig(data_dir=tmp_path), persist_settings=False, load_calibration=False)
    # the model reproduces the defect: asyncio pacing is up to a timer tick late, with ~31 ms gaps
    d_async, late_async = _run_ticks(app, use_metronome=False)
    assert np.median(late_async) > 3.0 and d_async.max() > 28.0
    # the metronome thread: 16.7 ms apart, on time, strictly increasing tick times
    d, late = _run_ticks(app, use_metronome=True)
    assert len(d) > 0 and np.all(d > 0)
    if not METRONOME_TIMING:
        pytest.skip("metronome timing: Windows-only thread, macOS coalesces its sleeps")
    print(f"\nasyncio pacing: late p50 {np.median(late_async):.1f} ms, interval max {d_async.max():.1f} ms; "
          f"metronome: late p99 {np.percentile(late, 99):.2f} ms, intervals {np.percentile(d, 1):.2f}.."
          f"{np.percentile(d, 99):.2f} ms")
    assert len(d) > 80 and np.all(d > 0)
    assert abs(np.mean(d) - 1000 / 60) < 0.3
    # ticks are on time; the tails leave room for OS scheduling on a busy or shared (CI) machine
    # (an idle PC: p99 < 0.5 ms), far from the tick-quantised pacing above
    assert np.median(late) < 1.0
    assert np.percentile(late, 95) < 4.0 and np.percentile(np.abs(d - 1000 / 60), 95) < 4.0


# ============================================================================================ Windows APIs
class FakeWinDLL:
    """``ctypes.WinDLL`` stand-in recording the calls of the hub's Windows code paths."""

    calls: list[tuple] = []

    def __init__(self, name: str) -> None:
        self.name = name

    def __getattr__(self, fn: str):
        name = self.name

        def call(*args):
            vals = []
            for a in args:
                obj = getattr(a, "_obj", None)                # ctypes.byref(...) -> the referenced value
                vals.append(obj.value if obj is not None else a)
            FakeWinDLL.calls.append((name, fn, *vals))
            return 0

        return call


@pytest.fixture()
def windows(monkeypatch: pytest.MonkeyPatch):
    """Run the hub's ``sys.platform == "win32"`` branches here, with fake ws2_32 / winmm."""
    FakeWinDLL.calls = []
    win = types.SimpleNamespace(platform="win32")
    monkeypatch.setattr(udp_mod, "sys", win)
    monkeypatch.setattr(app_mod, "sys", win)
    monkeypatch.setattr(ctypes, "WinDLL", FakeWinDLL, raising=False)
    return FakeWinDLL.calls


def _rcvbuf_limit() -> int | None:
    """The largest ``SO_RCVBUF`` an unprivileged socket can get, where the OS caps it below the
    hub's request: Linux ``net.core.rmem_max`` (kernel default 208 KiB; ``getsockopt`` reports
    twice the value set). ``None`` where no such cap applies (Windows, macOS)."""
    try:
        return 2 * int(Path("/proc/sys/net/core/rmem_max").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


def test_udp_sockets_do_not_report_icmp_unreachable(windows) -> None:
    sock = make_udp_socket("127.0.0.1", 0)
    try:
        ioctls = [c for c in windows if c[1] == "WSAIoctl"]
        assert [(c[0], c[2], c[3], c[4], c[5]) for c in ioctls] == [
            ("ws2_32", sock.fileno(), SIO_UDP_CONNRESET, 0, 4), ("ws2_32", sock.fileno(), SIO_UDP_NETRESET, 0, 4)]
        # the receive buffer is raised (to 4 MiB), as far as the OS allows
        limit = _rcvbuf_limit()
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF) >= min(1 << 20, limit or 1 << 20)
        assert not sock.getblocking()
    finally:
        sock.close()


async def test_hub_in_windows_mode(windows, tmp_path: Path) -> None:
    """The hub's Windows set-up on this platform: 1 ms timer resolution while running, the fusion
    tick from the metronome thread, connection-reset reports off for the phone socket (also the
    phone client's)."""
    cfg = HubConfig(data_dir=tmp_path)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    app = HubApp(cfg, persist_settings=False)
    assert app.tick_pacer == "thread"
    await app.start()
    phone = PhoneClient("00000000000000c1", "p", ("127.0.0.1", app.udp.port))
    await phone.start()
    try:
        assert ("winmm", "timeBeginPeriod", 1) in windows
        await asyncio.sleep(0.6)
        assert app._metronome is not None and app.ticks > 0
        if METRONOME_TIMING:
            assert 30 <= app.ticks <= 40
        assert sum(1 for c in windows if c[1] == "WSAIoctl" and c[3] == SIO_UDP_CONNRESET) == 2   # hub + phone
    finally:
        await phone.stop()
        await app.stop()
    assert windows[-1] == ("winmm", "timeEndPeriod", 1)


async def test_receive_watchdog_recreates_a_dead_endpoint() -> None:
    """A transport whose read loop died (the Windows ProactorEventLoop bug) is replaced on the same
    port when phones are online but nothing has arrived for 2 s."""
    hub = UdpHub(NetworkConfig(bind="127.0.0.1", udp_port=0),
                 config_for=lambda ph: {"hub_id": "c0ffee12", "mode": "idle"})
    await hub.start()
    loop = asyncio.get_running_loop()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    did = "00000000000000d1"
    status = P.encode_json(P.MSG_STATUS, {"device_id": did, "state": "idle"})
    try:
        port = hub.port
        tx.sendto(status, ("127.0.0.1", port))
        await asyncio.sleep(0.2)
        assert hub.phones[did].online and hub.packets_in == 1
        # the read loop stops for good: nothing reaches the hub any more (pause_reading() would
        # do, but the ProactorEventLoop's datagram transport does not implement it)
        hub.transport.set_protocol(asyncio.DatagramProtocol())
        t_end = loop.time() + 3.5
        while loop.time() < t_end and hub.reopens == 0:
            tx.sendto(status, ("127.0.0.1", port))
            await asyncio.sleep(0.2)
        assert hub.reopens == 1 and hub.port == port
        while hub.transport is None:                     # binding the port again (the old socket closes first)
            await asyncio.sleep(0.01)
        n = hub.packets_in
        for _ in range(3):
            tx.sendto(status, ("127.0.0.1", port))
            await asyncio.sleep(0.1)
        assert hub.packets_in >= n + 3 and hub.phones[did].online
        for _ in range(12):                              # receiving again: no further reopen
            tx.sendto(status, ("127.0.0.1", port))
            await asyncio.sleep(0.2)
        assert hub.reopens == 1
    finally:
        tx.close()
        await hub.stop()
