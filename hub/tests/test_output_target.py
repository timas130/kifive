"""Live Link / VMC destinations: host names are resolved off the send path, never per packet."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import numpy as np
import pytest

from kifive_hub import skeleton as S
from kifive_hub.engine import PoseResult
from kifive_hub.outputs import target as TG
from kifive_hub.outputs.livelink import LiveLinkOutput
from kifive_hub.outputs.vmc import VmcOutput


class FakeSocket:
    """Records ``sendto`` calls; refuses a destination that is not a numeric IPv4 address (a real
    socket would run a blocking name lookup for it)."""

    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []

    def setblocking(self, flag: bool) -> None:
        pass

    def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
        assert TG.ipv4_literal(addr[0]) == addr[0], f"sendto with a host name: {addr!r}"
        self.sent.append((data, addr))
        return len(data)

    def close(self) -> None:
        pass


class SlowResolver:
    """A resolver that takes ``delay_s`` (slow DNS) and counts its calls."""

    def __init__(self, answer: str | Exception = "192.0.2.7", delay_s: float = 0.3) -> None:
        self.answer = answer
        self.delay_s = delay_s
        self.calls: list[tuple[str, int]] = []
        self.done = threading.Event()

    def __call__(self, host: str, port: int) -> str:
        self.calls.append((host, port))
        time.sleep(self.delay_s)
        self.done.set()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _pose() -> PoseResult:
    lr = np.tile([1.0, 0.0, 0.0, 0.0], (64, 1))
    lp = S.rest_local_offsets()
    gr, gp = S.fk(lr, lp)
    return PoseResult(timestamp_ns=1_000_000_000, joints_w=np.zeros((133, 3)), joint_conf=np.zeros(133),
                      views_used=np.zeros(133, int), bone_local_rot=lr, bone_local_pos=lp, bone_global_rot=gr,
                      bone_global_pos=gp, curves={n: 0.0 for n in S.CURVE_NAMES}, contacts=(False, False),
                      per_camera={})


def _wait_resolved(t: TG.UdpTarget, timeout_s: float = 3.0) -> None:
    end = time.monotonic() + timeout_s
    while t.sockaddr is None and t.error is None and time.monotonic() < end:
        time.sleep(0.01)


@pytest.mark.parametrize("make", [
    lambda r, s: LiveLinkOutput("unreal-pc", 39600, sock=s, resolver=r),
    lambda r, s: VmcOutput("unreal-pc", 39539, sock=s, resolver=r),
])
def test_host_name_resolved_once_in_the_background(make):
    res = SlowResolver("192.0.2.7", delay_s=0.3)
    sock = FakeSocket()
    out = make(res, sock)
    pose = _pose()
    w0 = time.perf_counter()
    out.send(pose)                                   # name not resolved yet: dropped, no blocking
    assert time.perf_counter() - w0 < 0.1
    assert sock.sent == [] and out.errors == 1 and "unreal-pc" in out.last_error
    assert res.done.wait(3.0)
    _wait_resolved(out.target)
    port = out.addr[1]
    for _ in range(20):
        out.send(pose)
    assert sock.sent and {a for _, a in sock.sent} == {("192.0.2.7", port)}
    assert res.calls == [("unreal-pc", port)]       # one lookup, not one per packet
    st = out.stats()
    assert st["target"] == f"unreal-pc:{port}" and st["resolved"] == f"192.0.2.7:{port}"
    assert out.addr == ("unreal-pc", port)


def test_unresolvable_host_never_blocks_and_can_be_replaced():
    res = SlowResolver(socket.gaierror(-2, "Name or service not known"), delay_s=0.5)
    sock = FakeSocket()
    out = LiveLinkOutput("unreal-pc-typo", 39600, sock=sock, resolver=res)
    pose = _pose()
    w0 = time.perf_counter()
    for _ in range(30):
        out.send(pose)
    assert time.perf_counter() - w0 < 0.2              # 30 ticks while the resolver hangs
    assert res.done.wait(3.0)
    _wait_resolved(out.target)
    out.send(pose)
    assert sock.sent == [] and out.errors == 31
    assert "cannot resolve 'unreal-pc-typo'" in out.stats()["resolve_error"]
    assert len(res.calls) == 1                          # retried later, not per packet
    out.set_target("127.0.0.1", 39601)                  # an IP literal needs no lookup
    out.send(pose)
    assert sock.sent and all(a == ("127.0.0.1", 39601) for _, a in sock.sent)
    assert len(res.calls) == 1
    # a host name with its address resolved by the caller (the app, off the loop) is used directly
    out.set_target("unreal-pc", 39602, sockaddr=("192.0.2.9", 39602))
    out.send(pose)
    assert sock.sent[-1][1] == ("192.0.2.9", 39602) and len(res.calls) == 1


def test_target_refresh_keeps_last_good_address(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(TG, "now_s", lambda: clock[0])
    answers = ["192.0.2.1", OSError("dns down"), "192.0.2.2"]
    calls = []

    def resolver(host, port):
        calls.append(host)
        a = answers[len(calls) - 1]
        if isinstance(a, Exception):
            raise a
        return a

    t = TG.UdpTarget("hub-pc", 9000, refresh_s=30.0, resolver=resolver, background=False)
    assert t.sockaddr == ("192.0.2.1", 9000) and calls == ["hub-pc"]
    clock[0] += 10.0
    assert t.sockaddr == ("192.0.2.1", 9000) and len(calls) == 1     # not due yet
    clock[0] += 25.0
    assert t.sockaddr == ("192.0.2.1", 9000) and len(calls) == 2     # refresh failed: keep the old one
    assert "dns down" in t.error
    clock[0] += 31.0
    assert t.sockaddr == ("192.0.2.2", 9000) and len(calls) == 3 and t.error is None
    # literals and invalid targets never resolve
    t.set("10.1.2.3", 9001)
    clock[0] += 1000.0
    assert t.sockaddr == ("10.1.2.3", 9001) and len(calls) == 3
    t.set("", 9001)
    assert t.sockaddr is None and t.error and len(calls) == 3
    t.set("10.1.2.3", 0)
    assert t.sockaddr is None and "port" in t.error
    with pytest.raises(ValueError):
        t.set("hub-pc", 9000, sockaddr=("hub-pc", 9000))


def test_resolve_async_helper():
    async def main():
        loop = asyncio.get_running_loop()
        assert await TG.resolve_ipv4_async("127.0.0.1", 39600) == "127.0.0.1"
        assert TG.ipv4_literal(await TG.resolve_ipv4_async("localhost", 39600)) is not None

        async def hanging(*args, **kwargs):
            await asyncio.sleep(10.0)

        async def failing(*args, **kwargs):
            raise socket.gaierror(-2, "Name or service not known")

        loop.getaddrinfo = hanging
        w0 = time.perf_counter()
        with pytest.raises(OSError, match="timed out"):
            await TG.resolve_ipv4_async("unreal-pc", 39600, timeout_s=0.2)
        assert time.perf_counter() - w0 < 1.0
        loop.getaddrinfo = failing
        with pytest.raises(OSError):
            await TG.resolve_ipv4_async("unreal-pc", 39600)

    asyncio.run(main())
    assert TG.ipv4_literal("127.000.0.1") is None and TG.ipv4_literal("::1") is None
