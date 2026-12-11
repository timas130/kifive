"""Recorder (.kfrec): file round trip, truncated files, write errors, replay of a synthetic session into the
engine, a take recorded mid-session (clock state and dashboard settings reproduced)."""

from __future__ import annotations

import json
import time
import types
from pathlib import Path

import numpy as np
import pytest

from kifive_hub import protocol as P
from kifive_hub import skeleton as S
from kifive_hub.config import NetworkConfig
from kifive_hub.net.udp import UdpHub
from kifive_hub.recorder import (
    KIND_CALIBRATION,
    KIND_EVENT,
    KIND_UDP,
    MAGIC,
    SETTINGS_EVENT,
    RecordingReader,
    RecordingWriter,
    list_recordings,
    replay,
)
from kifive_hub.sim import SimConfig, Simulator


def test_roundtrip_and_truncation(tmp_path: Path) -> None:
    sim = Simulator(SimConfig(phones=2, seed=3))
    gt = sim.ground_truth()
    p = tmp_path / "a.kfrec"
    data = [bytes([i % 256]) * (i + 1) for i in range(50)]
    with RecordingWriter(p, {"hub_id": "c0ffee12", "layout_id": 1}, gt, t_start_ns=1000) as w:
        for i, d in enumerate(data):
            w.udp(d, 2000 + i)
        w.calibration(None, 3000)
        w.event("neutral_face", 3001, note="x")
        st = w.stats()
    assert st["datagrams"] == 50 and st["records"] == 52 and st["bytes"] == p.stat().st_size
    with pytest.raises(FileExistsError):
        RecordingWriter(p)
    raw = p.read_bytes()
    assert raw[:8] == MAGIC
    r = RecordingReader(p)
    assert r.header["hub_id"] == "c0ffee12" and r.header["t_start_ns"] == 1000 and r.header["format"] == "kfrec"
    assert r.calibration.device_ids == gt.device_ids
    recs = list(r)
    assert [x.payload for x in recs if x.kind == KIND_UDP] == data
    assert [x.t_ns for x in recs[:3]] == [2000, 2001, 2002]
    assert recs[50].kind == KIND_CALIBRATION and recs[50].json() is None
    assert recs[51].kind == KIND_EVENT and recs[51].json() == {"event": "neutral_face", "note": "x"}
    assert not r.truncated
    # a file cut in the middle of a record (hub killed) is read up to the last complete record
    (tmp_path / "b.kfrec").write_bytes(raw[:-7])
    r2 = RecordingReader(tmp_path / "b.kfrec")
    assert len(list(r2)) == 51 and r2.truncated
    (tmp_path / "c.kfrec").write_bytes(b"nonsense")
    with pytest.raises(ValueError):
        RecordingReader(tmp_path / "c.kfrec")
    names = [x["name"] for x in list_recordings(tmp_path)]
    assert set(names) == {"a.kfrec", "b.kfrec", "c.kfrec"}


def _synthetic_session(path: Path, seconds: float = 4.0, seed: int = 5) -> Simulator:
    """Write the datagrams 3 simulated phones would have sent (pongs at 10 Hz, 60 fps FRAMEs)."""
    sim = Simulator(SimConfig(phones=3, seed=seed, t0_ns=10_000_000_000_000))
    t0 = sim.t0_ns
    recs: list[tuple[int, bytes]] = []
    rng = np.random.default_rng(seed)
    for k, ph in enumerate(sim.phones):
        for i in range(int(seconds * 10) + 20):                    # clock sync, also before tracking starts
            t_send = t0 - 2_000_000_000 + i * 100_000_000 + k * 7_000_000
            d1, d2 = 1e6 + rng.exponential(3e5), 1e6 + rng.exponential(5e5)
            t_recv_phone = ph.phone_time(int(t_send + d1))
            pong = P.SyncPong(ph.device_id, i, t_send, t_recv_phone, t_recv_phone + 100_000)
            recs.append((int(t_send + d1 + 100_000 + d2), P.encode_pong(pong)))
        t = ph.next_frame_start(t0)
        while t < t0 + seconds * 1e9:
            pkt = ph.make_frame(t, 9.0)
            arrival = t + ph.exposure_ns + ph.skew_ns + 9_000_000 + int(rng.uniform(2e6, 6e6))
            recs.append((arrival, P.encode_frame(pkt)))
            t = ph.next_frame_start(t + 1)
    recs.sort(key=lambda r: r[0])
    with RecordingWriter(path, {"layout_id": 1}, sim.ground_truth(), t_start_ns=recs[0][0]) as w:
        for t, d in recs:
            w.udp(d, t)
        w.event("capture_proportions", recs[-1][0])
    return sim


def test_replay_synthetic_session_max_speed_and_realtime(tmp_path: Path) -> None:
    p = tmp_path / "take.kfrec"
    sim = _synthetic_session(p)
    summary = RecordingReader(p).summary()
    assert summary["messages"]["FRAME"] > 600 and summary["messages"]["SYNC_PONG"] > 100
    assert set(summary["phones"]) == {ph.device_id for ph in sim.phones}
    poses = []
    engine, stats = replay(p, speed=0.0, on_pose=poses.append)
    js = stats.to_json()
    json.dumps(js)
    assert stats.frames > 600 and stats.frames_no_clock == 0 and stats.events == 1
    assert stats.poses > 180 and js["speedup"] > 1.0
    body = [S.BONE_INDEX[b] for b in S.BONES if not any(x in b for x in ("thumb", "index", "middle", "ring", "pinky", "root", "ball"))]
    errs = []
    for res in poses:
        if res.timestamp_ns - sim.t0_ns < 1.5e9:
            continue
        _, gp = sim.gt_pose(res.timestamp_ns)
        errs.append(np.linalg.norm(res.bone_global_pos[body] - gp[body], axis=1))
    errs = np.concatenate(errs)
    print(f"\nreplay: {stats.poses} poses in {stats.wall_s:.2f} s ({js['speedup']}x real time), body bone error "
          f"mean {errs.mean() * 100:.2f} cm, p95 {np.quantile(errs, 0.95) * 100:.2f} cm")
    assert errs.mean() < 0.03 and np.quantile(errs, 0.95) < 0.06
    assert engine.proportions.stats()["capturing"]          # the recorded "capture proportions" action
    # real-time pacing: a 0.6 s excerpt takes ~0.6 s
    short = tmp_path / "short.kfrec"
    r = RecordingReader(p)
    with RecordingWriter(short, dict(r.header), r.calibration) as w:
        recs = list(r)
        t_first = recs[0].t_ns
        for rec in recs:
            if rec.t_ns - t_first > 0.6e9:
                break
            w.udp(rec.payload, rec.t_ns)
    w0 = time.perf_counter()
    _, st2 = replay(short, speed=1.0)
    wall = time.perf_counter() - w0
    assert 0.45 < st2.duration_s <= 0.6 and st2.duration_s - 0.02 < wall < st2.duration_s + 0.4


class SpyEngine:
    """Stands in for the FusionEngine in replay(): records the mapped capture times and settings."""

    def __init__(self) -> None:
        self.cfg = types.SimpleNamespace(output_fps=60.0)
        self.frames: list[tuple[str, int, int]] = []
        self.settings: list[tuple] = []
        self.resets: list[str] = []

    def set_calibration(self, calib) -> None:
        pass

    def step(self, now_ns: int):
        return None

    def on_frame(self, pkt, t_cap: int, t_recv: int) -> bool:
        self.frames.append((pkt.device_id, t_cap, t_recv))
        return True

    def reset_device(self, did: str) -> None:
        self.resets.append(did)

    def set_filter_strength(self, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("filter strength must be finite")
        self.settings.append(("filter", v))
        return v

    def set_fixed_delay(self, v):
        self.settings.append(("delay", v))
        return v

    def set_proportions_mode(self, m: str) -> None:
        self.settings.append(("props", m))


def _live_session(path: Path, sync_s: float = 60.0, record_s: float = 10.0):
    """A hub (UdpHub, fake clock) syncing one phone at 2 Hz for ``sync_s``, then recording
    ``record_s`` of 60 fps FRAMEs while the 2 Hz pongs go on (as a take started mid-session).
    Returns the live ``(t_capture_hub, t_recv)`` of every recorded FRAME."""
    rng = np.random.default_rng(4)
    t = [1_000_000_000_000]
    did = "00000000000000ab"
    off, drift, t0 = 5_000_000_000_000, 35e-6, t[0]

    def phone(th: float) -> int:
        return int(th + off + (th - t0) * drift)

    live: list[tuple[int, int]] = []
    cfg = NetworkConfig(sync_fast_hz=2.0, sync_slow_hz=2.0)
    hub = UdpHub(cfg, config_for=lambda ph: {"mode": "track"}, clock=lambda: t[0],
                 on_frame=lambda ph, pkt, tc, tr: live.append((tc, tr)))
    sent: list[bytes] = []
    hub.attach_transport(types.SimpleNamespace(sendto=lambda data, addr: sent.append(data), close=lambda: None))
    addr = ("10.0.0.5", 7000)
    hub.handle(P.encode_json(P.MSG_HELLO, {"device_id": did}), addr, t[0])
    writer = None
    events: list[tuple[int, bytes]] = []            # (hub receive time, datagram) in flight
    next_frame = t0 + int(sync_s * 1e9)
    seq = 0
    end = t0 + int((sync_s + record_s) * 1e9)
    while t[0] < end:
        if writer is None and t[0] >= t0 + sync_s * 1e9:
            ph = hub.phones[did]
            writer = RecordingWriter(path, {"layout_id": 1, "clocks": {did: [list(x) for x in ph.pong_log]}},
                                     t_start_ns=t[0])
            hub.on_datagram = writer.udp
        hub.ping_due(t[0])
        for data in sent:
            ping = P.decode(data)
            if isinstance(ping, P.SyncPing):
                d1, d2 = 1.5e6 + rng.exponential(1e6), 1.5e6 + rng.exponential(1e6)
                pr = phone(ping.t_hub_send_ns + d1)
                pong = P.SyncPong(did, ping.seq, ping.t_hub_send_ns, pr, pr + 200_000)
                events.append((int(ping.t_hub_send_ns + d1 + 200_000 + d2), P.encode_pong(pong)))
        sent.clear()
        while next_frame <= t[0] and next_frame < end:
            seq += 1
            pkt = P.FramePacket(device_id=did, frame_seq=seq, capture_ts_ns=phone(next_frame), exposure_ns=0,
                                rolling_skew_ns=0, image_w=1280, image_h=720, layout_id=1, infer_time_ms=9.0,
                                person_score=0.9, bbox=(0, 0, 1, 1), flags=P.FLAG_PERSON,
                                kpts=np.zeros((133, 3), np.float32))
            events.append((next_frame + int(rng.uniform(20e6, 35e6)), P.encode_frame(pkt)))
            next_frame += int(1e9 / 60)
        events.sort(key=lambda e: e[0])
        while events and events[0][0] <= t[0]:
            tr, data = events.pop(0)
            hub.handle(data, addr, tr)
        t[0] += 1_000_000
    writer.close()
    return [x for x in live if x[1] >= t0 + sync_s * 1e9]


def test_replay_starts_with_the_live_clock_state(tmp_path: Path) -> None:
    """A take started long after sync (2 Hz pings) maps its first frames like the live hub."""
    p = tmp_path / "mid.kfrec"
    live = _live_session(p)
    spy = SpyEngine()
    _, stats = replay(p, engine=spy, speed=0.0)
    assert stats.frames == len(live) > 590 and stats.frames_no_clock == 0
    got = [(tc, tr) for _, tc, tr in spy.frames]
    assert [tr for _, tr in got] == [tr for _, tr in live]
    err = np.abs(np.array([g[0] for g in got]) - np.array([x[0] for x in live]))
    assert err.max() < 100_000                                    # < 0.1 ms: the same clock fit
    # an older recording without the clock state: the first pongs of the file seed the models
    r = RecordingReader(p)
    old = tmp_path / "old.kfrec"
    hdr = {k: v for k, v in r.header.items() if k != "clocks"}
    with RecordingWriter(old, hdr, t_start_ns=r.header["t_start_ns"]) as w:
        for rec in r:
            w.udp(rec.payload, rec.t_ns)
    spy2 = SpyEngine()
    _, st2 = replay(old, engine=spy2, speed=0.0)
    assert st2.frames_no_clock == 0 and st2.pongs == stats.pongs - 10
    err2 = np.abs(np.array([tc for _, tc, _ in spy2.frames]) - np.array([x[0] for x in live]))
    assert np.median(err2) < 1_000_000


def test_replay_applies_the_recorded_settings(tmp_path: Path) -> None:
    p = tmp_path / "s.kfrec"
    with RecordingWriter(p, {"layout_id": 1, "settings": {"filter_strength": 4.0, "delay_ms": 100.0,
                                                          "proportions_mode": "standard"}}, t_start_ns=0) as w:
        w.udp(b"x", 10)
        w.event(SETTINGS_EVENT, 20, filter_strength=2.0, delay_ms=None, proportions_mode="actor")
        w.event(SETTINGS_EVENT, 30, filter_strength=float("nan"), delay_ms=None)
    spy = SpyEngine()
    replay(p, engine=spy, speed=0.0)
    assert spy.settings == [("filter", 4.0), ("delay", 100.0), ("props", "standard"),
                            ("filter", 2.0), ("delay", None), ("props", "actor")]
    spy = SpyEngine()
    replay(p, engine=spy, speed=0.0, use_recorded_settings=False)
    assert spy.settings == []
    # with a real engine: the recorded strength and delay are in effect after the replay
    from kifive_hub.engine import EngineConfig, FusionEngine

    eng = FusionEngine(EngineConfig())
    base = eng.filter.min_cutoff.copy()
    replay(p, engine=eng, speed=0.0)
    assert np.allclose(eng.filter.min_cutoff, base / 2.0) and eng.cfg.proportions_mode == "actor"
    assert eng.buffers.delay.min_ns == EngineConfig().delay_min_ms * 1e6


def test_write_errors_close_the_recording(tmp_path: Path) -> None:
    w = RecordingWriter(tmp_path / "e.kfrec", t_start_ns=0)
    w.udp(b"ok", 1)

    class Full:
        def write(self, data):
            raise OSError(28, "No space left on device")

        def flush(self):
            raise OSError(28, "No space left on device")

        def close(self):
            raise OSError(28, "No space left on device")

    w._f = Full()
    with pytest.raises(OSError):
        w.udp(b"x", 2)
    assert w.closed and "No space" in w.error and w.stats()["error"] == w.error
    w.udp(b"y", 3)                                     # closed: ignored
    w.close()
    assert w.records == 1
