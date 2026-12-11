"""Recorder (.kfrec): file round trip, truncated files, replay of a synthetic session into the engine."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from kifive_hub import protocol as P
from kifive_hub import skeleton as S
from kifive_hub.recorder import (
    KIND_CALIBRATION,
    KIND_EVENT,
    KIND_UDP,
    MAGIC,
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
