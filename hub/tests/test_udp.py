"""Phone UDP endpoint (net/udp.py): registry, CONFIG / COMMAND, ping schedule, pong matching, FRAME
intake, liveness, loss statistics, beacon; plus the phone-side client (net/phone.py)."""

from __future__ import annotations

import asyncio
import socket
import time

import numpy as np
import pytest

from kifive_hub import protocol as P
from kifive_hub.config import NetworkConfig
from kifive_hub.net.phone import NetSim, PhoneClient, parse_hub_address
from kifive_hub.net.udp import (
    BeaconSender,
    SeqTracker,
    UdpHub,
    beacon_payload,
    broadcast_targets,
    ipv4_interfaces,
    normalize_device_id,
    parse_beacon,
)

DID = "00000000000000ab"


def _config_for(ph) -> dict:
    return {"hub_id": "c0ffee12", "hub_name": "test", "http_base": "http://127.0.0.1:1", "mode": "track"}


class FakeClock:
    def __init__(self, t: int = 1_000_000_000_000) -> None:
        self.t = t

    def __call__(self) -> int:
        return self.t


class FakeTransport:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple]] = []

    def sendto(self, data: bytes, addr) -> None:
        self.sent.append((data, addr))

    def close(self) -> None:
        pass

    def decoded(self) -> list:
        return [P.decode(d) for d, _ in self.sent]


def _hub(clock=None, **net) -> tuple[UdpHub, FakeTransport, list]:
    frames: list = []
    hub = UdpHub(NetworkConfig(**net), config_for=_config_for, on_frame=lambda ph, pkt, tc, tr: frames.append((pkt, tc, tr)),
                 clock=clock or FakeClock())
    tr = FakeTransport()
    hub.attach_transport(tr)
    return hub, tr, frames


def _frame(seq: int, ts: int, did: str = DID) -> bytes:
    return P.encode_frame(P.FramePacket(device_id=did, frame_seq=seq, capture_ts_ns=ts, exposure_ns=4_000_000,
                                        rolling_skew_ns=16_000_000, image_w=1280, image_h=720, layout_id=1,
                                        infer_time_ms=9.5, person_score=0.9, bbox=(1, 2, 3, 4), flags=P.FLAG_PERSON,
                                        kpts=np.zeros((133, 3), np.float32)))


# ------------------------------------------------------------------------------------ stats
def test_seq_tracker_loss_wrap_reorder_restart() -> None:
    s = SeqTracker(window=1000)
    for q in range(100):
        if q % 10 != 3:                          # lose 10 %
            s.add(q)
    assert s.lost == 10 and abs(s.loss_ratio() - 0.10) < 0.011
    s2 = SeqTracker()
    for q in [0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF, 0, 1, 2]:   # u32 wrap: no loss
        s2.add(q)
    assert s2.lost == 0 and s2.loss_ratio() == 0.0
    s3 = SeqTracker()
    for q in [1, 2, 4, 3, 5]:                    # reordered, nothing lost in the end
        s3.add(q)
    assert s3.lost == 0 and s3.reordered == 1 and s3.loss_ratio() == 0.0
    s3.add(5)
    assert s3.duplicates == 1
    s3.add(900_000)                              # phone restarted: new window, no huge loss
    s3.add(900_001)
    assert s3.restarts == 1 and s3.lost == 0 and s3.loss_ratio() == 0.0


def test_normalize_device_id() -> None:
    assert normalize_device_id("9F3C2A1B7D4E5F60") == "9f3c2a1b7d4e5f60"
    assert normalize_device_id("ab") == DID
    assert normalize_device_id(171) == DID
    for bad in ("", "xyz", "1" * 17, None, True, -1):
        assert normalize_device_id(bad) is None


# ------------------------------------------------------------------------------------ registry / CONFIG
def test_hello_gets_config_and_status_mismatch_resends() -> None:
    clk = FakeClock()
    hub, tr, _ = _hub(clk)
    addr = ("10.0.0.7", 50000)
    hub.handle(P.encode_json(P.MSG_HELLO, {"device_id": "AB", "name": "Phone A", "state": "idle"}), addr, clk())
    ph = hub.phones[DID]
    assert ph.online and ph.addr == addr and ph.name == "Phone A"
    msgs = tr.decoded()
    assert len(msgs) == 1 and msgs[0].type == P.MSG_CONFIG and msgs[0].body["mode"] == "track"
    assert tr.sent[0][1] == addr
    # STATUS still idle: CONFIG is re-sent, but at most every config_resend_s
    clk.t += 500_000_000
    hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID, "state": "idle"}), addr, clk())
    assert len(tr.sent) == 1
    clk.t += 2_000_000_000
    hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID, "state": "idle"}), addr, clk())
    assert len(tr.sent) == 2
    clk.t += 3_000_000_000
    hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID, "state": "track"}), addr, clk())
    assert len(tr.sent) == 2
    # the address follows the latest packet; a new port means an app restart (fast sync again)
    clk.t += 1_000_000
    hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID, "state": "track"}), ("10.0.0.7", 50001), clk())
    assert ph.addr == ("10.0.0.7", 50001) and ph.sync_fast_until_ns == clk.t + 10_000_000_000
    # COMMAND goes to the current address
    assert hub.send_command(DID, {"cmd": "identify"})
    assert tr.decoded()[-1].type == P.MSG_COMMAND and tr.sent[-1][1] == ("10.0.0.7", 50001)
    assert not hub.send_command("ffffffffffffffff", {"cmd": "identify"})
    # garbage and other hubs' messages are ignored
    hub.handle(b"KFV1\x01\x01\x00\x00{not json", addr, clk())
    hub.handle(P.encode_json(P.MSG_CONFIG, {"mode": "idle"}), addr, clk())
    hub.handle(b"xx", addr, clk())
    assert hub.packets_bad == 2 and len(hub.phones) == 1


def test_unknown_streaming_phone_is_configured() -> None:
    """After a hub restart, phones keep streaming FRAMEs without a new HELLO."""
    clk = FakeClock()
    hub, tr, frames = _hub(clk)
    hub.handle(_frame(1, 5_000_000_000), ("10.0.0.8", 4000), clk())
    assert DID in hub.phones
    assert [m.type for m in tr.decoded()] == [P.MSG_CONFIG]
    assert frames == [] and hub.phones[DID].frames_no_clock == 1     # no clock model yet


def test_ping_schedule_pong_matching_and_frame_mapping() -> None:
    clk = FakeClock()
    hub, tr, frames = _hub(clk)
    addr = ("10.0.0.9", 6000)
    hub.handle(P.encode_json(P.MSG_HELLO, {"device_id": DID}), addr, clk())
    tr.sent.clear()
    offset = 123_456_789_000                        # phone - hub
    ph = hub.phones[DID]
    t_end = clk.t + 14_000_000_000
    ping_times = []
    while clk.t < t_end:
        hub.ping_due(clk.t)
        for data, a in tr.sent:
            ping = P.decode(data)
            assert isinstance(ping, P.SyncPing) and a == addr
            ping_times.append(ping.t_hub_send_ns)
            # the phone answers 2 ms later (1 ms each way)
            t_hub_recv = ping.t_hub_send_ns + 2_000_000
            pong = P.SyncPong(DID, ping.seq, ping.t_hub_send_ns, ping.t_hub_send_ns + 1_000_000 + offset,
                              ping.t_hub_send_ns + 1_000_000 + offset)
            saved = clk.t
            clk.t = t_hub_recv
            hub.handle(P.encode_pong(pong), addr, t_hub_recv)
            clk.t = saved
            hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID, "state": "track"}), addr, clk())
        tr.sent.clear()
        clk.t += 10_000_000
    d = np.diff(ping_times) / 1e9
    n_fast = int(np.sum(np.array(ping_times) < ping_times[0] + 10e9))
    assert 95 <= n_fast <= 101 and np.allclose(d[:90], 0.1, atol=0.011)        # 10 Hz for 10 s
    assert np.allclose(d[-6:], 0.5, atol=0.011)                                   # then 2 Hz
    assert ph.clock.ready and abs(ph.clock.offset_at(clk.t) - offset) < 1000
    assert ph.pongs == len(ping_times)
    # a pong that does not match an outstanding ping is rejected
    hub.handle(P.encode_pong(P.SyncPong(DID, 999_999, 5, 6, 7)), addr, clk())
    assert ph.pongs_rejected == 1
    # FRAMEs: effective capture time (start + exposure/2 + skew/2) mapped to hub time
    t_start_hub = clk.t - 30_000_000
    hub.handle(_frame(7, t_start_hub + offset), addr, clk())
    _, t_cap, t_recv = frames[-1]
    assert t_recv == clk.t and abs(t_cap - (t_start_hub + 2_000_000 + 8_000_000)) < 2000
    assert ph.latency_ns[-1] == t_recv - t_cap
    js = ph.to_json(clk())
    assert js["clock"]["ready"] and js["frames"] == 1 and js["state"] == "track"


def test_liveness_timeout() -> None:
    clk = FakeClock()
    hub, tr, _ = _hub(clk)
    events = []
    hub.on_event = lambda kind, ph: events.append(kind)
    hub.handle(P.encode_json(P.MSG_HELLO, {"device_id": DID}), ("1.2.3.4", 5), clk())
    clk.t += 2_900_000_000
    hub.check_liveness(clk())
    assert hub.phones[DID].online
    clk.t += 200_000_000
    hub.check_liveness(clk())
    assert not hub.phones[DID].online and events == ["new", "offline"]
    tr.sent.clear()
    hub.ping_due(clk())
    assert tr.sent == []                                       # offline phones are not pinged
    hub.handle(P.encode_json(P.MSG_STATUS, {"device_id": DID}), ("1.2.3.4", 5), clk())
    assert hub.phones[DID].online and events[-1] == "online"


# ------------------------------------------------------------------------------------ real sockets
async def test_phone_client_against_udp_hub() -> None:
    """A PhoneClient (with simulated network delays) and the real UdpHub on localhost."""
    frames: list = []
    mode = {"m": "idle"}

    def config_for(ph):
        return {"hub_id": "c0ffee12", "hub_name": "t", "http_base": "http://127.0.0.1:9", "mode": mode["m"],
                "camera": {"width": 1280, "height": 720, "fps": 60}}

    hub = UdpHub(NetworkConfig(bind="127.0.0.1", udp_port=0), config_for=config_for,
                 on_frame=lambda ph, pkt, tc, tr: frames.append((pkt, tc, tr)))
    await hub.start()
    offset = 5_000_000_000_000

    class TestPhone(PhoneClient):
        def __init__(self) -> None:
            super().__init__("00000000000000cd", "Test", ("127.0.0.1", hub.port),
                             clock_ns=lambda: time.monotonic_ns() + offset,
                             net=NetSim(base_ms=1.0, jitter_ms=0.5, spike_prob=0.0, seed=1), status_interval_s=0.2)
            self.cmds = []

        def on_command(self, cmd):
            self.cmds.append(cmd)

    phone = TestPhone()
    await phone.start()
    try:
        for _ in range(100):
            await asyncio.sleep(0.05)
            if phone.configured and hub.phones["00000000000000cd"].clock.ready:
                break
        ph = hub.phones["00000000000000cd"]
        assert phone.configured and phone.http_base == "http://127.0.0.1:9" and phone.state == "idle"
        assert phone.config["camera"]["width"] == 1280
        assert ph.clock.ready and abs(ph.clock.offset_at(time.monotonic_ns()) - offset) < 2e6
        mode["m"] = "track"
        assert hub.send_config_all() == 1
        hub.send_command(ph.device_id, {"cmd": "set_name", "name": "Renamed"})
        hub.send_command(ph.device_id, {"cmd": "identify"})
        for _ in range(40):
            await asyncio.sleep(0.05)
            if phone.state == "track" and phone.cmds and ph.name == "Renamed":
                break
        assert phone.state == "track" and phone.cmds == [{"cmd": "identify"}] and phone.name == "Renamed"
        assert ph.name == "Renamed" and ph.state == "track"
        t0 = time.monotonic_ns() - 30_000_000                  # exposure started 30 ms ago
        phone.send(_frame(1, t0 + offset, "00000000000000cd"), delay_s=0.0)
        for _ in range(20):
            await asyncio.sleep(0.02)
            if frames:
                break
        _, t_cap, t_recv = frames[0]
        assert abs(t_cap - (t0 + 10_000_000)) < 2_000_000 and t_recv > t_cap
    finally:
        await phone.stop()
        await hub.stop()


async def test_beacon_reaches_a_unicast_target() -> None:
    loop = asyncio.get_running_loop()
    got: asyncio.Future = loop.create_future()

    class Rx(asyncio.DatagramProtocol):
        def datagram_received(self, data, addr):
            if not got.done():
                got.set_result(data)

    tr, _ = await loop.create_datagram_endpoint(Rx, local_addr=("127.0.0.1", 0))
    port = tr.get_extra_info("sockname")[1]
    b = BeaconSender(port, 0.05, lambda: beacon_payload("c0ffee12", "studio", 39500, 39580), ["127.0.0.1"],
                     include_broadcast=False)
    task = asyncio.create_task(b.run())
    try:
        data = await asyncio.wait_for(got, 2.0)
    finally:
        task.cancel()
        tr.close()
    body = parse_beacon(data)
    assert body == {"hub_id": "c0ffee12", "hub_name": "studio", "udp_port": 39500, "http_port": 39580, "version": 1}
    assert data[:6] == b"KFV1\x30\x01"


def test_interfaces_and_broadcast_targets() -> None:
    itfs = ipv4_interfaces()
    for i in itfs:
        socket.inet_aton(i["address"])
        assert not i["address"].startswith("127.")
    t = broadcast_targets(["10.9.9.255"])
    assert t[0] == "255.255.255.255" and t[-1] == "10.9.9.255"
    for i in itfs:
        if i["broadcast"]:
            assert i["broadcast"] in t


@pytest.mark.parametrize("s, exp", [("host", ("host", 39500)), ("h:1", ("h", 1)), ("[::1]:7", ("::1", 7)), (":5", ("127.0.0.1", 5))])
def test_parse_hub_address(s: str, exp: tuple) -> None:
    assert parse_hub_address(s) == exp
