"""The hub application (app.py, net/http.py): command validation, robustness of the dashboard
WebSocket and of recordings, shutdown, cross-site protection, calibration upload intake and the
per-phone warnings of the dashboard."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import aiohttp
import numpy as np
import pytest

from kifive_hub import app as app_mod
from kifive_hub import protocol as P
from kifive_hub.app import HubApp
from kifive_hub.calibration.store import Calibration
from kifive_hub.clock import now_ns
from kifive_hub.config import HubConfig
from kifive_hub.recorder import SETTINGS_EVENT, RecordingReader
from kifive_hub.sim import SimConfig, Simulator


class FakeTransport:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple]] = []

    def sendto(self, data: bytes, addr) -> None:
        self.sent.append((data, addr))

    def close(self) -> None:
        pass


def make_app(tmp: Path, calibration: Calibration | None = None, persist: bool = False) -> HubApp:
    cfg = HubConfig(data_dir=tmp)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    app = HubApp(cfg, calibration=calibration, load_calibration=False, persist_settings=persist)
    app.udp.attach_transport(FakeTransport())
    return app


def ground_truth(phones: int = 3) -> Calibration:
    return Simulator(SimConfig(phones=phones, seed=1)).ground_truth()


def add_phone(app: HubApp, did: str, *, port: int = 5000, camera: dict | None = None, model: dict | None = None,
              offset: int = 0) -> None:
    """Register a phone (HELLO) whose clock model is ready (phone clock = hub clock + ``offset``)."""
    body = {"device_id": did, "name": did[-4:], "state": "track", "camera": camera or {}, "model": model or {}}
    app.udp.handle(P.encode_json(P.MSG_HELLO, body), ("10.0.0.2", port), now_ns())
    ph = app.udp.phones[did]
    t = now_ns() - 6_000_000_000
    for k in range(6):
        hs = t + k * 1_000_000_000
        ph.clock.add_pong(hs, hs + 1_000_000 + offset, hs + 1_000_000 + offset, hs + 2_000_000)
    assert ph.clock.ready


def frame(did: str, capture_ts: int, size: tuple[int, int], layout_id: int = 1, flags: int = P.FLAG_PERSON,
          seq: int = 1) -> bytes:
    k = 133 if layout_id == 1 else 26
    kp = np.zeros((k, 3), np.float32)
    kp[:, :2], kp[:, 2] = 100.0, 0.9
    return P.encode_frame(P.FramePacket(device_id=did, frame_seq=seq, capture_ts_ns=capture_ts, exposure_ns=0,
                                        rolling_skew_ns=0, image_w=size[0], image_h=size[1], layout_id=layout_id,
                                        infer_time_ms=9.0, person_score=0.9, bbox=(0, 0, 10, 10), flags=flags,
                                        kpts=kp))


# ============================================================================================ settings
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "60", True, [1]])
async def test_non_finite_engine_settings_are_refused(tmp_path: Path, bad) -> None:
    app = make_app(tmp_path, persist=True)
    d0 = app.engine.buffers.delay.min_ns, app.engine.buffers.delay.max_ns
    mc0 = app.engine.filter.min_cutoff.copy()
    for cmd, key in (("set_delay", "ms"), ("set_filter", "strength")):
        r = await app.command({"cmd": cmd, key: bad})
        assert r["ok"] is False and "finite" in r["error"], (cmd, r)
    assert (app.engine.buffers.delay.min_ns, app.engine.buffers.delay.max_ns) == d0
    assert np.array_equal(app.engine.filter.min_cutoff, mc0) and app.settings.delay_ms is None
    assert not app.cfg.dashboard_settings_path.exists()
    # the JSON a script can send (Python's json accepts NaN)
    r = await app.command(json.loads('{"cmd": "set_delay", "ms": NaN}'))
    assert r["ok"] is False
    app.engine.step(now_ns())                                  # still steps
    json.dumps(app.state(), allow_nan=False)
    r = await app.command({"cmd": "set_delay", "ms": 100})
    assert r == {"ok": True, "delay_ms": 100.0} and app.engine.buffers.delay.max_ns == 100e6
    r = await app.command({"cmd": "set_filter", "strength": 4})
    assert r["ok"] and np.allclose(app.engine.filter.min_cutoff, mc0 / 4)
    assert "NaN" not in app.cfg.dashboard_settings_path.read_text()


async def test_set_phone_config_validates_before_storing(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    a, b = "00000000000000a1", "00000000000000b2"
    add_phone(app, a, port=5001)
    add_phone(app, b, port=5002)
    for bad, msg in (({"fps": "60fps"}, "integer"), ({"fps": 30.5}, "integer"), ({"width": 10}, "in [64"),
                     ({"model_id": "rtmpose-m-halpe26"}, "layout 2"), ({"model_id": 7}, "model id")):
        r = await app.command({"cmd": "set_phone_config", "device_id": a, **bad})
        assert r["ok"] is False and msg in r["error"], (bad, r)
    assert app.phone_overrides.get(a, {}) == {}
    r = await app.command({"cmd": "set_phone_config", "device_id": a, "fps": 30, "model_id": "rtmw-l-256"})
    assert r["ok"] and r["overrides"] == {"fps": 30, "model_id": "rtmw-l-256"}
    cfg_a = app.phone_config(app.udp.phones[a])
    assert cfg_a["camera"]["fps"] == 30 and cfg_a["model_id"] == "rtmw-l-256"
    # an override that is invalid anyway (older state) falls back to the default instead of breaking CONFIG
    app.phone_overrides[b] = {"fps": "60fps"}
    assert app.phone_config(app.udp.phones[b])["camera"]["fps"] == 60
    r = await app.command({"cmd": "set_mode", "mode": "preview"})
    assert r == {"ok": True, "mode": "preview", "phones": 2}


# ============================================================================================ recording
class FailingFile:
    """A recording file on a full disk."""

    def write(self, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    def flush(self) -> None:
        raise OSError(28, "No space left on device")

    def fileno(self) -> int:
        raise OSError(9, "Bad file descriptor")

    def close(self) -> None:
        raise OSError(28, "No space left on device")


async def test_recording_write_error_ends_the_recording_not_the_phone_intake(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    assert app.start_recording("take1")["ok"]
    app.recorder._f = FailingFile()
    did = "00000000000000c3"
    for k in range(5):
        app.udp.handle(P.encode_json(P.MSG_STATUS, {"device_id": did, "state": "track"}), ("10.0.0.3", 4000), now_ns())
        app.udp.handle(frame(did, now_ns(), (1280, 720), seq=k + 1), ("10.0.0.3", 4000), now_ns())
    ph = app.udp.phones[did]
    assert ph.online and ph.frames == 5 and app.udp.handler_errors == 0
    assert app.recorder is None and "No space" in app.recording_error["error"]
    st = app.state()
    assert st["recording"] is None and st["recording_error"]["name"] == "take1.kfrec"
    assert app.stop_recording() == {"ok": False, "error": "not recording"}
    assert app.start_recording("take2")["ok"] and app.state()["recording_error"] is None
    # a flush error (housekeeping) and a close error (stop) end the recording the same way
    app.recorder._f = FailingFile()
    app._record(lambda rec, t: rec.flush())
    assert app.recorder is None and app.recording_error["name"] == "take2.kfrec"
    assert app.start_recording("take3")["ok"]
    app.recorder._f = FailingFile()
    r = app.stop_recording()
    assert r["ok"] is False and "incomplete" in r["error"] and app.recorder is None


async def test_recording_names_cannot_leave_the_recordings_dir(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    for bad in ("D:evil", "../x", "..\\x", ".hidden", "a/b", "x" * 200, "C:\\temp\\x", "nul:"):
        r = app.start_recording(bad)
        assert r["ok"] is False and "invalid file name" in r["error"], bad
    r = app.start_recording("take_1-2.final")
    assert r["ok"] and Path(r["recording"]["path"]).parent == app.cfg.recordings_dir
    app.stop_recording()


async def test_recording_starts_with_the_settings_and_the_clock_state(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    did = "00000000000000c4"
    add_phone(app, did)
    ph = app.udp.phones[did]
    ph.pong_log.extend([(1, 2, 3, 4), (5, 6, 7, 8)])
    await app.command({"cmd": "set_filter", "strength": 4})
    await app.command({"cmd": "set_delay", "ms": 100})
    r = app.start_recording("s")
    await app.command({"cmd": "set_proportions_mode", "mode": "actor"})
    await app.command({"cmd": "set_delay", "ms": None})
    app.stop_recording()
    rd = RecordingReader(r["recording"]["path"])
    assert rd.header["settings"] == {"filter_strength": 4.0, "delay_ms": 100.0, "proportions_mode": "standard"}
    assert rd.header["clocks"] == {did: [[1, 2, 3, 4], [5, 6, 7, 8]]}
    ev = [rec.json() for rec in rd if rec.kind == 3]
    assert ev == [{"event": SETTINGS_EVENT, "filter_strength": 4.0, "delay_ms": 100.0, "proportions_mode": "actor"},
                  {"event": SETTINGS_EVENT, "filter_strength": 4.0, "delay_ms": None, "proportions_mode": "actor"}]


# ============================================================================================ WebSocket push
class FakeWs:
    def __init__(self, stall: bool = False) -> None:
        self.stall = stall
        self.closed = False
        self.got: list[str] = []
        self.close_code: int | None = None

    async def send_str(self, text: str) -> None:
        if self.stall:
            await asyncio.Event().wait()
        self.got.append(text)

    async def close(self, code: int = 1000, message: bytes = b"") -> bool:
        self.closed, self.close_code = True, code
        return True


async def test_a_stalled_dashboard_is_closed_and_does_not_hold_up_the_others(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    slow, fast = FakeWs(stall=True), FakeWs()
    app.ws_clients |= {slow, fast}
    t0 = time.perf_counter()
    first = asyncio.create_task(app.broadcast("s1"))
    await asyncio.sleep(0.05)
    await app.broadcast("s2")                       # the slow client is still busy: skipped, not waited for
    assert fast.got == ["s1", "s2"] and time.perf_counter() - t0 < 0.5
    await first                                     # its send times out after 2 s
    await asyncio.sleep(0.05)
    assert slow not in app.ws_clients and slow.closed and slow.close_code == 1011
    assert fast in app.ws_clients and not fast.closed


# ============================================================================================ HTTP side
async def test_wizard_compute_finishes_when_the_dashboard_disconnects(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    gt = ground_truth()

    def slow_extrinsics(**kw) -> dict:
        time.sleep(1.0)
        return {"ok": True, "rms_px": 0.3, "groups_used": 30}

    await app.start()
    app.calib.compute_extrinsics = slow_extrinsics
    app.calib.result = lambda: gt
    try:
        async with aiohttp.ClientSession() as cs:
            ws = await cs.ws_connect(f"http://127.0.0.1:{app.http_port}/ws")
            await ws.send_json({"type": "command", "id": 1, "cmd": "calibration", "action": "extrinsics"})
            await asyncio.sleep(0.3)
            assert app.calib_busy == "extrinsics"
            await ws.close()                         # page reload / network blip during the solve
        await asyncio.sleep(0.3)
        assert app.calib_busy == "extrinsics"        # still computing: the dashboard shows "busy"
        for _ in range(30):
            if app.calib_busy is None:
                break
            await asyncio.sleep(0.1)
        assert app.calib_busy is None and app.calibration_source == "wizard" and app.engine.calibration is gt
        assert app.state()["wizard"]["last"]["action"] == "extrinsics" and app.state()["wizard"]["last"]["ok"]
    finally:
        await app.stop()


async def test_stop_ends_a_running_capture_and_does_not_hang(tmp_path: Path) -> None:
    app = make_app(tmp_path, calibration=ground_truth())
    await app.start()
    base = f"http://127.0.0.1:{app.http_port}"
    async with aiohttp.ClientSession() as cs:
        async def feet() -> tuple[int, dict]:
            async with cs.post(base + "/api/calibration/feet", json={"duration_s": 45}) as r:
                return r.status, await r.json()

        req = asyncio.create_task(feet())
        await asyncio.sleep(0.5)
        assert app.collector is not None
        t0 = time.perf_counter()
        await app.stop()
        assert time.perf_counter() - t0 < 5.0
        status, body = await asyncio.wait_for(req, 5.0)
    assert status == 400 and body == {"ok": False, "error": "the hub is stopping"}


async def test_cross_site_requests_are_refused(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    await app.start()
    base = f"http://127.0.0.1:{app.http_port}"
    evil = {"Origin": "http://evil.example"}
    try:
        async with aiohttp.ClientSession() as cs:
            cmd = {"cmd": "set_output", "output": "vmc", "enabled": True}
            async with cs.post(base + "/api/command", json=cmd, headers=evil) as r:
                assert r.status == 403
            async with cs.post(base + "/api/command", data=json.dumps(cmd),
                               headers={"Content-Type": "text/plain"}) as r:
                assert r.status == 415                      # a "simple" cross-site request cannot send JSON
            async with cs.post(base + "/api/calibration/save", json={}, headers={"Origin": "null"}) as r:
                assert r.status == 403
            async with cs.post(base + "/api/phones/00000000000000ee/frame", data=b"\xff\xd8x",
                               headers={**evil, "X-KF-Kind": "preview"}) as r:
                assert r.status == 403
            with pytest.raises(aiohttp.WSServerHandshakeError) as e:
                await cs.ws_connect(base + "/ws", origin="http://evil.example")
            assert e.value.status == 403
            assert app.vmc is None                          # nothing was changed
            # the dashboard's own origin, scripts without Origin, and plain reads still work
            async with cs.post(base + "/api/command", json={"cmd": "state"}, headers={"Origin": base}) as r:
                assert r.status == 200
            async with cs.post(base + "/api/command", json={"cmd": "state"}) as r:
                assert r.status == 200
            async with cs.get(base + "/api/state", headers=evil) as r:
                assert r.status == 200
            ws = await cs.ws_connect(base + "/ws", origin=base)
            assert (await ws.receive_json(timeout=5))["type"] == "hello"
            await ws.close()
    finally:
        await app.stop()


async def test_output_hosts_are_resolved_before_they_are_stored(tmp_path: Path, monkeypatch) -> None:
    async def fake_resolve(host: str, port: int, timeout_s: float = 3.0) -> str:
        if host == "studio-pc":
            return "10.1.2.3"
        if host == "127.0.0.1":
            return host
        raise OSError(f"no address for {host!r}")

    monkeypatch.setattr(app_mod, "resolve_ipv4_async", fake_resolve)
    app = make_app(tmp_path)
    vmc_before = app.vmc
    r = await app.command({"cmd": "set_output", "output": "livelink", "host": "studio-pc-typo"})
    assert r["ok"] is False and "cannot resolve" in r["error"]
    assert app.cfg.outputs.livelink.host == "127.0.0.1" and app.settings.livelink == {}
    r = await app.command({"cmd": "set_output", "output": "livelink", "host": "studio-pc", "port": 41000})
    assert r["ok"] and app.livelink.addr == ("studio-pc", 41000)
    assert app.livelink.target.sockaddr == ("10.1.2.3", 41000)        # no lookup on the output path
    assert app.vmc is vmc_before
    r = await app.command({"cmd": "set_output", "output": "livelink", "port": "41001"})
    assert r["ok"] is False and app.cfg.outputs.livelink.port == 41000
    # an output can always be switched off, even when its host no longer resolves
    r = await app.command({"cmd": "set_output", "output": "livelink", "enabled": False, "host": "gone-pc"})
    assert r["ok"] and app.livelink is None and app.cfg.outputs.livelink.host == "gone-pc"
    r = await app.command({"cmd": "set_output", "output": "livelink", "enabled": True})
    assert r["ok"] is False and app.livelink is None


# ============================================================================================ uploads / calibration
JPEG = b"\xff\xd8" + b"\x00" * 64 + b"\xff\xd9"


async def test_calibration_uploads_carry_the_slot_and_upright_rotation(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    did = "00000000000000d5"
    add_phone(app, did, camera={"width": 1280, "height": 720, "upright_rotation_deg": 90})
    got: list[dict] = []
    app.calib.add_frame = lambda *a, **kw: got.append({"args": a, **kw})
    t = now_ns() - 50_000_000
    hdr = {"X-KF-Kind": "calib", "X-KF-Timestamp": str(t), "X-KF-Slot": "123456789012"}
    assert app.handle_upload(did, hdr, JPEG) == (204, "")
    assert got[-1]["slot"] == 123456789012 and got[-1]["upright_deg"] == 90.0
    assert abs(got[-1]["args"][1] - t) < 3_000_000                    # hub capture time
    assert app.handle_upload(did, {**hdr, "X-KF-Slot": "12.5"}, JPEG)[0] == 400
    assert app.handle_upload(did, {**hdr, "X-KF-Slot": str(1 << 63)}, JPEG)[0] == 400
    hdr.pop("X-KF-Slot")
    assert app.handle_upload(did, hdr, JPEG) == (204, "") and got[-1]["slot"] is None
    # a capture time hours away from its arrival (UNKNOWN timestamp source not converted)
    code, msg = app.handle_upload(did, {**hdr, "X-KF-Timestamp": str(t - 3 * 3600 * 10**9)}, JPEG)
    assert code == 409 and "do not match the hub clock" in msg and len(got) == 2


async def test_extrinsics_that_change_the_world_wait_for_confirmation(tmp_path: Path) -> None:
    old = ground_truth(3)
    app = make_app(tmp_path, calibration=old)
    new = ground_truth(2)
    app.calib.compute_extrinsics = lambda **kw: {"ok": True, "needs_confirm": True, "warning": "no phone confirms the "
                                                 "old world", "cameras_dropped": [old.device_ids[2]]}
    app.calib.result = lambda: new
    r = await app.calibration_action("extrinsics")
    assert r["ok"] and r["needs_confirm"] and app.engine.calibration is old and app.calibration_source == "file"
    assert app.state()["wizard"]["last"]["needs_confirm"]
    assert (await app.calibration_action("apply"))["ok"]
    assert app.engine.calibration is new and app.calibration_source == "wizard"


async def test_a_refused_save_is_reported(tmp_path: Path, caplog) -> None:
    app = make_app(tmp_path)
    app.calib.result = ground_truth
    msg = "the intrinsics of 0001 were recomputed but the calibration still has the old ones"

    def refuse(path=None, force=False):
        raise RuntimeError(msg)

    app.calib.save = refuse
    r = await app.calibration_action("save")
    assert r == {"ok": False, "error": msg} and app.calib_busy is None
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]


async def test_floor_from_feet_gets_the_phones_upright_rotation(tmp_path: Path) -> None:
    app = make_app(tmp_path, calibration=ground_truth())
    add_phone(app, "00000000000000e1", camera={"upright_rotation_deg": 90})
    add_phone(app, "00000000000000e2", port=5009, camera={})
    got = {}

    def floor(pts, foot_height_m=0.0, upright_deg=None):
        got.update(n=len(pts), upright=upright_deg)
        return {"ok": False, "error": "test"}

    app.calib.set_floor_from_points = floor
    task = asyncio.create_task(app._run_collector("feet", 0.01))
    await asyncio.sleep(0.01)
    app.collector.items.extend(np.zeros(3) for _ in range(40))
    app.collector.done.set()
    r = await task
    assert r == {"ok": False, "error": "test"}
    assert got == {"n": 40, "upright": {"00000000000000e1": 90.0, "00000000000000e2": None}}


async def test_a_clock_reset_forgets_the_phones_buffered_frames(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    did = "00000000000000e3"
    add_phone(app, did)
    calls = []
    monkeypatch.setattr(app.engine, "reset_device", calls.append)
    app.udp._event("clock_reset", app.udp.phones[did])
    assert calls == [did]


# ============================================================================================ dashboard warnings
async def test_dashboard_warns_about_layout_time_base_and_calibration(tmp_path: Path) -> None:
    gt = ground_truth(3)
    app = make_app(tmp_path, calibration=gt)
    ok_id, layout_id, unknown_id = gt.device_ids
    extra_id = "00000000000000f9"                                     # not in the calibration
    size = tuple(gt.cameras[0].image_size)
    add_phone(app, ok_id, port=6001, camera={"timestamp_source": "REALTIME"}, model={"layout_id": 1})
    add_phone(app, layout_id, port=6002, model={"layout_id": 2})
    add_phone(app, unknown_id, port=6003, camera={"timestamp_source": "UNKNOWN"}, offset=10**12)
    add_phone(app, extra_id, port=6004)
    # 10 frames at 60 fps, each received 30 ms after its capture (synthetic times: the statistics
    # that set the delay and the per-phone warnings do not depend on the machine's timing)
    t_first = now_ns() - 300_000_000
    for k in range(10):
        tc = t_first + k * 16_666_667
        t = tc + 30_000_000
        app.udp.handle(frame(ok_id, tc, size, seq=k + 1), ("10.0.0.2", 6001), t)
        app.udp.handle(frame(layout_id, tc, size, layout_id=2, seq=k + 1), ("10.0.0.2", 6002), t)
        # uptime base: elapsedRealtime minus 3 h of deep sleep, not converted, no TS flags
        app.udp.handle(frame(unknown_id, tc + 10**12 - 3 * 3600 * 10**9, size, seq=k + 1), ("10.0.0.2", 6003), t)
        app.udp.handle(frame(extra_id, tc, size, seq=k + 1), ("10.0.0.2", 6004), t)
    app.engine.step(now_ns())
    st = json.loads(json.dumps(app.state(), allow_nan=False))
    by_id = {p["device_id"]: p for p in st["phones"]}
    text = {d: " | ".join(w["text"] for w in p["warnings"]) for d, p in by_id.items()}
    assert by_id[ok_id]["warnings"] == [] and by_id[ok_id]["fusion"]["frames"] == 10
    assert "model layout 2 does not match the hub layout 1" in text[layout_id]
    assert by_id[layout_id]["fusion"]["wrong_layout"] == 10 and not by_id[layout_id]["fusion"]["contributing"]
    assert "capture timestamps do not match the hub clock" in text[unknown_id]
    assert "timestamp source UNKNOWN and the timestamps are not converted" in text[unknown_id]
    assert by_id[unknown_id]["fusion"]["bad_time"] == 10 and by_id[unknown_id]["latency_ms"]["p90"] is None
    assert "not calibrated" in text[extra_id]
    assert {w["level"] for w in by_id[unknown_id]["warnings"]} == {"bad", "warn"}
    # its calibration uploads are refused as well
    code, msg = app.handle_upload(unknown_id, {"X-KF-Kind": "calib", "X-KF-Timestamp": str(now_ns() + 10**12)},
                                  JPEG)
    assert code == 409 and "do not match the hub clock" in msg
    # a converted UNKNOWN source is only noted
    app.udp.handle(frame(unknown_id, now_ns() - 30_000_000 + 10**12, size, flags=P.FLAG_PERSON | P.FLAG_TS_CONVERTED),
                   ("10.0.0.2", 6003), now_ns())
    w = app._phone_warnings(app.udp.phones[unknown_id], app.udp.phones[unknown_id].to_json(now_ns()), None)
    assert w == [{"level": "info", "text": "camera timestamp source UNKNOWN: timestamps converted to elapsedRealtime"}]
    # the delay is what the good phones need (p90 latency 30 ms + p90 interval + 5 ms): the phone
    # with impossible timestamps is in no latency statistics (it would hold the delay at its maximum)
    assert by_id[unknown_id]["fusion"]["delay_need_ms"] is None
    assert st["engine"]["delay_ms"] == pytest.approx(30.0 + 1000.0 / 60.0 + 5.0, abs=0.1)
    assert not st["engine"]["delay_limited"]


# ============================================================================================ simulated phones
async def _sim_with_hub(tmp_path: Path, mode: str, seconds: float, **sim) -> tuple[HubApp, Simulator, dict]:
    cfg_sim = SimConfig(seed=5, board_step="none", **sim)
    simulator = Simulator(cfg_sim)
    cfg = HubConfig(data_dir=tmp_path)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    cfg.phones.mode = mode
    app = HubApp(cfg, calibration=simulator.ground_truth(), load_calibration=False, persist_settings=False)
    await app.start()
    simulator.cfg.hub_port = app.udp.port
    for ph in simulator.phones:
        ph.hub = ("127.0.0.1", app.udp.port)
    await simulator.start()
    try:
        await asyncio.sleep(seconds)
        st = json.loads(json.dumps(app.state(), allow_nan=False))
    finally:
        await simulator.stop()
        await app.stop()
    return app, simulator, st


async def test_simulated_phones_send_keypoints_in_preview_mode(tmp_path: Path) -> None:
    """Preview = preview JPEGs plus FRAMEs whenever the model runs (as on the Android app)."""
    app, simulator, st = await _sim_with_hub(tmp_path, "preview", 3.0, phones=2)
    for p in st["phones"]:
        assert p["state"] == "preview" and p["frames"] > 60 and p["fusion"]["contributing"], p
    assert app.poses > 0


#: Per-phone warnings that measure the machine the test runs on: the simulated phones share the
#: test's event loop, so a loaded CI runner delays and bunches their frames.
LOAD_CAUSES = ("fps", "irregular", "delay")


def load_independent(warnings: list[dict]) -> list[dict]:
    return [w for w in warnings if w.get("cause") not in LOAD_CAUSES]


async def test_a_phone_with_unconverted_uptime_timestamps_is_flagged_end_to_end(tmp_path: Path) -> None:
    """SimPhone with camera timestamp source UNKNOWN that does not convert (an old app): its FRAMEs
    are dropped as bad_time, the dashboard says why, and it does not raise the others' fusion delay
    (its capture times are hours off: in the delay it would hold it at its maximum)."""
    app, simulator, st = await _sim_with_hub(tmp_path, "track", 4.0, phones=3, ts_unknown=(2,), ts_convert=False)
    bad = simulator.phones[2].device_id
    good = [ph.device_id for ph in simulator.phones[:2]]
    by_id = {p["device_id"]: p for p in st["phones"]}
    assert by_id[bad]["camera"]["timestamp_source"] == "UNKNOWN" and by_id[bad]["ts_converted"] is False
    assert by_id[bad]["fusion"]["bad_time"] > 60 and not by_id[bad]["fusion"]["contributing"]
    assert any("do not match the hub clock" in w["text"] for w in by_id[bad]["warnings"])
    for did in good:
        p = by_id[did]
        assert load_independent(p["warnings"]) == [] and p["fusion"]["contributing"], p
    # its frames are in no latency statistics: the delay is what the good phones need. Not an
    # absolute bound: the good phones' latency grows with the runner's load (85 ms delay seen on CI)
    assert by_id[bad]["latency_ms"]["p90"] is None and by_id[bad]["fusion"]["delay_need_ms"] is None
    eng = st["engine"]
    assert not eng["delay_limited"] and eng["delay_ms"] < eng["delay_max_ms"]
    sb = app.engine.buffers
    app.engine.step(now_ns())             # after the run: the delay need and the phones' needs from the same frames
    needs = [sb.delay_need_ns(did) for did in good]
    assert sb.delay_need_ns(bad) is None and None not in needs
    assert sb.delay.need_ns == pytest.approx(max(needs) + sb.delay.margin_ns)
    # the same phone converting its timestamps (the fixed app) is fine
    app, simulator, st = await _sim_with_hub(tmp_path / "b", "track", 3.0, phones=2, ts_unknown=(1,))
    p = {q["device_id"]: q for q in st["phones"]}[simulator.phones[1].device_id]
    assert p["ts_converted"] is True and p["fusion"]["bad_time"] == 0 and p["fusion"]["contributing"]
    assert [w["level"] for w in load_independent(p["warnings"])] == ["info"]


# ============================================================================================ models
def fake_model(data_dir: Path, mid: str, layout_id: int = 1, base_id: str | None = None) -> None:
    """A complete (but fake) model directory in the hub's model store."""
    mdir = data_dir / "models" / mid
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "pose.onnx").write_bytes(b"P" * 10)
    (mdir / "det.onnx").write_bytes(b"D" * 5)
    meta = {"id": mid, "name": f"test {mid}", "layout_id": layout_id, "num_kpts": 133 if layout_id == 1 else 26,
            "pose": {"file": "pose.onnx", "size": 10, "sha256": "x", "input_w": 192, "input_h": 256},
            "det": {"file": "det.onnx", "size": 5, "sha256": "y", "input_w": 416, "input_h": 416}}
    if base_id:
        meta.update(precision="a16w8", base_id=base_id)
    (mdir / "meta.json").write_text(json.dumps(meta))


def configs_sent(app: HubApp) -> list[dict]:
    out = []
    for data, _ in app.udp.transport.sent:
        m = P.decode(data)
        if isinstance(m, P.JsonMessage) and m.type == P.MSG_CONFIG:
            out.append(m.body)
    return out


async def test_model_choices_validation_and_persistence(tmp_path: Path, caplog) -> None:
    fake_model(tmp_path, "rtmw-m-256")
    fake_model(tmp_path, "rtmw-m-256-a16w8", base_id="rtmw-m-256")
    fake_model(tmp_path, "rtmpose-m-halpe26", layout_id=2)
    fake_model(tmp_path, "my-halpe", layout_id=2)                    # not in the catalogue
    app = make_app(tmp_path, persist=True)
    a = "00000000000000a1"
    add_phone(app, a, port=5001)
    ms = app.state()["models"]
    assert ms["model_id"] == "rtmw-m-256" and ms["warnings"] == []
    labels = {c["id"]: (c["label"], c["usable"]) for c in ms["choices"]}
    assert labels == {"rtmw-m-256": ("rtmw-m-256 (+ a16w8)", True),
                      "rtmw-m-256-a16w8": ("rtmw-m-256-a16w8 (a16w8 of rtmw-m-256)", True),
                      "rtmpose-m-halpe26": ("rtmpose-m-halpe26 (layout 2: needs hub.layout_id = 2)", False),
                      "my-halpe": ("my-halpe (layout 2: needs hub.layout_id = 2)", False)}
    # ids are validated: the hub's layout, a model of the store or of the catalogue
    for bad, msg in (("rtmpose-m-halpe26", "layout 2"), ("my-halpe", "layout 2"), ("no-such-model", "unknown model"),
                     ("../models", "invalid model id"), (7, "model id"), ("", "model id")):
        r = await app.command({"cmd": "set_model", "model_id": bad})
        assert r["ok"] is False and msg in r["error"], (bad, r)
        r = await app.command({"cmd": "set_phone_config", "device_id": a, "model_id": bad or 7})
        assert r["ok"] is False, (bad, r)
    assert app.cfg.phones.model_id == "rtmw-m-256" and not app.cfg.dashboard_settings_path.exists()
    # the model of all phones: a catalogue model that is not fetched yet is accepted with a note
    app.udp.transport.sent.clear()
    r = await app.command({"cmd": "set_model", "model_id": "rtmw-l-256"})
    assert r["ok"] and r["model_id"] == "rtmw-l-256" and r["phones"] == 1
    assert "kifive-hub" in r["warning"] and "models fetch rtmw-l-256" in r["warning"]
    assert [c["model_id"] for c in configs_sent(app)] == ["rtmw-l-256"]
    st = app.state()
    assert st["hub"]["model_id"] == "rtmw-l-256"
    assert [w["text"] for w in st["models"]["warnings"]] == [
        f"model rtmw-l-256 (all phones) is not in the hub's model store {tmp_path / 'models'}: phones that do not "
        f"have it cannot load it; kifive-hub --data-dir \"{tmp_path}\" models fetch rtmw-l-256"]
    assert {"id": "rtmw-l-256", "label": "rtmw-l-256 (not on the hub)"}.items() <= st["models"]["choices"][-1].items()
    # a phone's own model (set_phone_config), then back to the model of all phones ("")
    r = await app.command({"cmd": "set_phone_config", "device_id": a, "model_id": "rtmw-m-256-a16w8"})
    assert r["ok"] and r["overrides"] == {"model_id": "rtmw-m-256-a16w8"} and "warning" not in r
    p = app.state()["phones"][0]
    assert p["model_override"] == "rtmw-m-256-a16w8" and p["model_wanted"] == "rtmw-m-256-a16w8"
    assert configs_sent(app)[-1]["model_id"] == "rtmw-m-256-a16w8"
    saved = json.loads(app.cfg.dashboard_settings_path.read_text())
    assert saved["model_id"] == "rtmw-l-256" and saved["phone_config"] == {a: {"model_id": "rtmw-m-256-a16w8"}}
    r = await app.command({"cmd": "set_phone_config", "device_id": a, "model_id": "", "fps": 30})
    assert r["ok"] and r["overrides"] == {"fps": 30}
    p = app.state()["phones"][0]
    assert p["model_override"] is None and p["model_wanted"] == "rtmw-l-256"
    assert configs_sent(app)[-1]["model_id"] == "rtmw-l-256" and configs_sent(app)[-1]["camera"]["fps"] == 30
    assert json.loads(app.cfg.dashboard_settings_path.read_text())["phone_config"] == {a: {"model_id": None, "fps": 30}}
    # a restarted hub starts with the dashboard's choices, which win over hub.toml
    b = "00000000000000b2"
    cfg = HubConfig(data_dir=tmp_path)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    cfg.phones.overrides = {a: {"model_id": "rtmw-m-256", "name": "Left"}, b: {"model_id": "rtmw-m-256-a16w8"}}
    app2 = HubApp(cfg, load_calibration=False, persist_settings=True)
    assert app2.cfg.phones.model_id == "rtmw-l-256"
    assert app2.phone_overrides == {a: {"name": "Left", "fps": 30}, b: {"model_id": "rtmw-m-256-a16w8"}}
    # and logs what is missing from the model store when it starts
    caplog.clear()
    with caplog.at_level("WARNING", logger="kifive_hub.app"):
        await app2.start()
        await app2.stop()
    assert sum("model rtmw-l-256 (all phones) is not in the hub's model store" in r.getMessage()
               for r in caplog.records) == 1


async def test_a_phone_that_needs_the_a16w8_variant_is_warned(tmp_path: Path, caplog) -> None:
    fake_model(tmp_path, "rtmw-m-256")
    app = make_app(tmp_path)
    v68, fallback, quant, fine = "00000000000000c1", "00000000000000c2", "00000000000000c3", "00000000000000c4"
    add_phone(app, v68, port=5001, model={"id": "rtmw-m-256", "layout_id": 1, "backend": "cpu", "loaded": True})
    app.udp.phones[v68].info["soc"] = "SM8350"                       # Snapdragon 888: HTP v68, no fp16
    add_phone(app, fallback, port=5002, model={"id": "rtmw-m-256", "layout_id": 1, "backend": "cpu", "loaded": True,
                                               "precision": "fp32", "error": "QNN graph finalize failed"})
    add_phone(app, quant, port=5003, model={"id": "rtmw-m-256-a16w8", "layout_id": 1, "backend": "qnn-htp",
                                            "loaded": True, "precision": "a16w8"})
    app.udp.phones[quant].info["soc"] = "SM7325"
    add_phone(app, fine, port=5004, model={"id": "rtmw-m-256", "layout_id": 1, "backend": "qnn-htp", "loaded": True})
    app.udp.phones[fine].info["soc"] = "SM8650"

    def warnings() -> dict[str, list[str]]:
        return {p["device_id"]: [f"{w['level']}: {w['text']}" for w in p["warnings"]] for p in app.state()["phones"]}

    w = warnings()
    fix = f"kifive-hub --data-dir \"{tmp_path}\" models quantize rtmw-m-256"
    assert w[v68] == [f"warn: needs the a16w8 model rtmw-m-256-a16w8: its NPU (SM8350) has no fp16, so fp32 models "
                      f"do not run on it; the hub does not have it: {fix}"]
    assert w[fallback] == [f"warn: needs the a16w8 model rtmw-m-256-a16w8: rtmw-m-256 failed on the NPU and runs on the "
                           f"CPU (QNN graph finalize failed); the hub does not have it: {fix}"]
    assert w[quant] == [] and w[fine] == []
    assert {p["device_id"]: p["model"]["precision"] for p in app.state()["phones"]}[quant] == "a16w8"
    with caplog.at_level("WARNING", logger="kifive_hub.app"):
        app._log_model_warnings()
        app._log_model_warnings()                                     # each warning is logged once
    assert sum("needs the a16w8 model" in r.getMessage() for r in caplog.records) == 2
    # once the variant is in the model store, only the CPU fallback's reason is left
    fake_model(tmp_path, "rtmw-m-256-a16w8", base_id="rtmw-m-256")
    await app._rescan_models()
    w = warnings()
    assert w[v68] == [] and w[quant] == [] and w[fine] == []
    assert w[fallback] == ["warn: model rtmw-m-256 (runs on the CPU): QNN graph finalize failed"]
    # a model the phone could not load
    app.udp.phones[fine].info["model"] = {"id": "rtmw-l-256", "loaded": False, "error": "error: sha256 mismatch"}
    assert warnings()[fine] == ["warn: model rtmw-l-256: error: sha256 mismatch"]


# ============================================================================================ saved calibrations
async def test_saved_calibrations_are_listed_and_loaded(tmp_path: Path) -> None:
    from kifive_hub.calibration.session import CalibrationSession

    a, b, c = ground_truth(3), ground_truth(2), Simulator(SimConfig(phones=4, seed=8)).ground_truth()
    for calib in (a, b, c):                                         # calibration.json = c; backups of a and b
        CalibrationSession(calib.board, tmp_path, initial=calib).save(tmp_path / "calibration.json")
        time.sleep(0.002)
    bdir = tmp_path / "calibration_backups"
    (bdir / "calibration-20000101T000000.000000Z.json").write_text("{broken")
    (bdir / "notes.json").write_text("{}")                          # not a backup
    current = (tmp_path / "calibration.json").read_bytes()
    cfg = HubConfig(data_dir=tmp_path)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    app = HubApp(cfg, persist_settings=False)
    assert app.calibration.device_ids == c.device_ids
    await app.start()
    base = f"http://127.0.0.1:{app.http_port}"
    try:
        async with aiohttp.ClientSession() as cs:
            async with cs.get(base + "/api/calibration/files") as r:
                listing = await r.json()
            files = listing["files"]
            assert listing["path"] == str(tmp_path / "calibration.json")
            assert [(f["kind"], f["cameras"]) for f in files] == [("current", 4), ("backup", 2), ("backup", 3),
                                                                   ("backup", None)]
            assert files[0]["name"] == "calibration.json" and files[0]["device_ids"] == c.device_ids
            assert all(f["name"].startswith("calibration_backups/calibration-") for f in files[1:])
            assert files[1]["created"] and files[1]["world"] and files[3]["error"]
            # load a backup: in use at once, calibration.json untouched
            async with cs.post(base + "/api/calibration/load", json={"file": files[2]["name"]}) as r:
                res = await r.json()
            assert r.status == 200 and res == {"ok": True, "cameras": a.device_ids, "saved": False,
                                               "file": files[2]["name"]}
            assert app.engine.calibration.device_ids == a.device_ids
            assert (tmp_path / "calibration.json").read_bytes() == current
            async with cs.get(base + "/api/state") as r:
                summ = (await r.json())["calibration"]
            assert summ["source"] == "loaded" and summ["loaded_from"] == files[2]["name"] and len(summ["cameras"]) == 3
            # names outside the listing, unreadable files
            for bad in ("../hub_id", "calibration_backups/../calibration.json", "calibration_backups/notes.json",
                        "/etc/passwd", "calibration_backups/calibration-29990101T000000Z.json", 5):
                async with cs.post(base + "/api/calibration/load", json={"file": bad}) as r:
                    assert r.status == 400 and "no saved calibration" in (await r.json())["error"], bad
            async with cs.post(base + "/api/calibration/load", json={"file": files[3]["name"]}) as r:
                assert r.status == 400 and "cannot load" in (await r.json())["error"]
            assert app.engine.calibration.device_ids == a.device_ids
            # not while the wizard computes
            async with app._calib_lock:
                app.calib_busy = "extrinsics"
                assert await app.calibration_action("load", {"file": "calibration.json"}) == {
                    "ok": False, "error": "busy (extrinsics)"}
            app.calib_busy = None
            # calibration.json itself is as Revert
            async with cs.post(base + "/api/calibration/load", json={"file": "calibration.json"}) as r:
                assert (await r.json())["ok"]
            assert app.calibration_summary()["source"] == "file" and app.calibration_summary()["loaded_from"] is None
            # with "save": the backup becomes calibration.json, the old one is backed up
            async with cs.post(base + "/api/calibration/load", json={"file": files[1]["name"], "save": True}) as r:
                assert (await r.json())["saved"] is True
            assert Calibration.load(tmp_path / "calibration.json").device_ids == b.device_ids
            async with cs.get(base + "/api/calibration/files") as r:
                files2 = (await r.json())["files"]
            assert [f["cameras"] for f in files2] == [2, 4, 2, 3, None]
    finally:
        await app.stop()


async def test_simulator_installs_its_ground_truth_without_saving_it(tmp_path: Path) -> None:
    saved = ground_truth(3)
    saved.save(tmp_path / "calibration.json")
    before = (tmp_path / "calibration.json").read_bytes()
    cfg = HubConfig(data_dir=tmp_path)
    cfg.network.bind, cfg.network.udp_port, cfg.network.http_port, cfg.network.beacon = "127.0.0.1", 0, 0, False
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    sim = Simulator(SimConfig(phones=2, seed=4, board_step="none", hub_port=app.udp.port))
    await sim.start()
    try:
        r = await sim.install_ground_truth(timeout_s=10.0)
        assert r["ok"] and r["saved"] is False
        assert app.engine.calibration.device_ids == sim.ground_truth().device_ids
        assert app.calibration_summary()["source"] == "uploaded"
        assert (tmp_path / "calibration.json").read_bytes() == before
        assert not (tmp_path / "calibration_backups").exists()
        assert (await app.calibration_action("revert"))["calibrated"]
        assert app.engine.calibration.device_ids == saved.device_ids
        r = await sim.install_ground_truth(save=True, timeout_s=10.0)
        assert r["ok"] and r["saved"] is True
        assert Calibration.load(tmp_path / "calibration.json").device_ids == sim.ground_truth().device_ids
        assert [f["kind"] for f in app.calibration_files()] == ["current", "backup"]
    finally:
        await sim.stop()
        await app.stop()


# ============================================================================================ slow phones
def android_status(did: str, *, name: str = "Phone A", camera: dict | None = None, model: dict | None = None,
                   **stats) -> dict:
    """A STATUS body as the current Android app builds it (``PhoneStatus.toJson()`` in
    android/core/.../messages/Messages.kt: the same keys, Kotlin Int / Long as JSON integers, Double
    as JSON floats), every optional key filled, as in its test
    ``statusTimingBreakdownKeysAreOptionalAndFitOneDatagram``. ``camera`` / ``model`` / ``stats``
    keys override; a stats value of ``None`` drops the key (the app omits unknown values)."""
    st = {"fps": 59.8, "infer_ms": 9.4, "det_ms": 61.2, "dropped": 123456, "battery_pct": 81, "battery_temp_c": 37.5,
          "thermal_status": 1, "charging": False, "camera_fps": 60.0, "frame_ms": 11.3, "copy_ms": 0.4,
          "sample_ms": 2.1, "pose_ms": 5.6, "decode_ms": 0.3, "det_input_ms": 9.8, "det_run_ms": 50.1,
          "det_per_s": 1.9, "interval_p50_ms": 16.7, "interval_p90_ms": 16.8, "interval_max_ms": 33.4,
          "power_save": False, "sustained_perf": False, "debuggable": False, "thermal_headroom": 0.42}
    st.update(stats)
    return {
        "device_id": did, "name": name, "device_model": "SM-S928B", "soc": "SM8650", "android_sdk": 36,
        "app_version": "0.1.0", "state": "track",
        "camera": {"camera_id": "0", "physical_id": "2", "width": 1280, "height": 720, "fps": 60,
                   "timestamp_source": "REALTIME", "sensor_orientation": 90, "upright_rotation_deg": 90.0,
                   "focus_locked": True, "focus_distance_diopters": 0.35, "exposure_locked": True,
                   "exposure_ns": 4000000, "iso": 5417, "intrinsics_hint": [968.123, 967.5, 639.5, 359.5, 0.0],
                   "distortion_hint": [0.08, -0.21, 0.0011, -0.0007, 0.11], **(camera or {})},
        "model": {"id": "rtmw-m-256-a16w8", "layout_id": 1, "backend": "qnn-htp", "loaded": True, "precision": "a16w8",
                  "detail": "QNN HTP SM8750 (HTP v79), compiled in 12.3 s (cached); det CPU (XNNPACK, 2 threads)",
                  **(model or {})},
        "stats": {k: v for k, v in st.items() if v is not None},
    }


def old_android_status(did: str, **stats) -> dict:
    """STATUS of an app from before the timing breakdown: the spec ``stats`` keys only (as in the
    Android test ``statusEncodesSpecShape``)."""
    st = {"fps": 59.8, "infer_ms": 9.4, "det_ms": 0.0, "dropped": 12, "battery_pct": 81, "battery_temp_c": 37.5,
          "thermal_status": 0, "charging": True, **stats}
    return {"device_id": did, "name": "Phone B", "device_model": "SM-S928B", "soc": "SM8650", "android_sdk": 36,
            "app_version": "0.1.0", "state": "track",
            "camera": {"camera_id": "0", "width": 1280, "height": 720, "fps": 60, "timestamp_source": "REALTIME"},
            "model": {"id": "rtmw-m-256", "layout_id": 1, "backend": "qnn-htp", "loaded": True}, "stats": st}


def status_row(status: dict, **hub) -> dict:
    """Dashboard row (:meth:`Phone.to_json`) of an online phone whose latest STATUS is ``status``
    (sent through the KFV1 JSON encoding), with the hub-measured values (``fps``,
    ``last_frame_age_ms``, ...) set from ``hub``; streaming 60 frames/s by default."""
    from kifive_hub.net.udp import Phone

    body = P.decode(P.encode_json(P.MSG_STATUS, status)).body
    row = Phone(device_id=body["device_id"], info=body, online=True).to_json(now_ns())
    return {**row, "fps": 59.5, "last_frame_age_ms": 20.0, **hub}


FS_GOOD = {"frames": 900, "irregular": False, "interval_ms": {"p50": 16.7, "p90": 16.7, "max": 33.3, "long": 0},
           "delay_limited": False, "delay_need_ms": 50.0, "latency_p90_ms": 30.0}
#: The measured take (two phones, 46 s): 14 frames/s with detector stalls, needs ~260 ms of delay.
FS_TAKE = {"frames": 600, "irregular": True, "interval_ms": {"p50": 66.7, "p90": 100.0, "max": 366.7, "long": 3},
           "delay_limited": True, "delay_need_ms": 262.0, "latency_p90_ms": 157.0}


def causes(w: list[dict]) -> list[str]:
    return [x["cause"] for x in w]


def test_timing_breakdown_of_a_current_and_an_old_app() -> None:
    """The phone's STATUS timings reach the dashboard row by key, with one compact line."""
    from kifive_hub.app import phone_timing_summary

    d = status_row(android_status("9f3c2a1b7d4e5f60"))
    assert d["timings_ms"] == {"frame_ms": 11.3, "copy_ms": 0.4, "sample_ms": 2.1, "pose_ms": 5.6, "decode_ms": 0.3,
                               "det_ms": 61.2, "det_input_ms": 9.8, "det_run_ms": 50.1}
    assert d["camera_fps"] == 60.0 and d["phone_fps"] == 59.8 and d["det_per_s"] == 1.9
    assert d["phone_interval_ms"] == {"p50": 16.7, "p90": 16.8, "max": 33.4}
    assert d["power_save"] is False and d["sustained_perf"] is False and d["debuggable"] is False
    assert d["thermal_headroom"] == 0.42 and d["model"]["detail"].startswith("QNN HTP SM8750")
    assert phone_timing_summary(d) == "pose 6 ms · crop 2 ms · det 61 ms async · 60/60 fps"
    # copy and decode only when they take 1 ms or more; fractions of a millisecond with one decimal
    d = status_row(android_status("9f3c2a1b7d4e5f60", pose_ms=3.6, sample_ms=0.84, copy_ms=1.3, decode_ms=0.2,
                                  fps=29.7, camera_fps=30.0, det_ms=0.0))
    assert phone_timing_summary(d) == "pose 4 ms · crop 0.8 ms · copy 1 ms · 30/30 fps"
    # an app from before the breakdown: the time per frame (detector included), the detector
    old = status_row(old_android_status("00000000000000b2", infer_ms=56.9, det_ms=268.3))
    assert old["timings_ms"]["det_ms"] == 268.3 and old["timings_ms"]["pose_ms"] is None
    assert old["camera_fps"] is None and old["phone_interval_ms"] == {"p50": None, "p90": None, "max": None}
    assert old["power_save"] is None and old["debuggable"] is None and old["model"]["detail"] is None
    assert phone_timing_summary(old) == "model 57 ms · det 268 ms"
    # nothing beyond infer_ms (the Infer column): no line
    assert phone_timing_summary(status_row(old_android_status("00000000000000b2"))) is None


def test_phone_performance_warnings() -> None:
    """Why a phone makes the pose flicker or lag, one warning per cause: what the phone reports
    (debuggable build, battery saver / low battery, thermal headroom, a slow NPU) and what the hub
    and the phone measure (processing rate, irregular frames, a delay need above the maximum). Old
    apps that report none of the optional keys get the hub's own checks."""
    from kifive_hub.app import phone_perf_warnings

    did = "9f3c2a1b7d4e5f60"
    assert phone_perf_warnings(status_row(android_status(did)), FS_GOOD, 250.0) == []
    assert phone_perf_warnings(status_row(old_android_status(did)), FS_GOOD, 250.0) == []
    # the measured take with the old app: 14 frames/s, detector stalls, ~260 ms delay need, 7 % battery
    take_old = status_row(old_android_status(did, fps=7.1, infer_ms=56.9, det_ms=268.3, battery_pct=7,
                                             charging=False), fps=14.2)
    w = phone_perf_warnings(take_old, FS_TAKE, 250.0)
    text = " | ".join(x["text"] for x in w)
    assert causes(w) == ["battery", "fps", "irregular", "delay"] and {x["level"] for x in w} == {"warn"}, text
    assert "battery 7 % and not charging: connect a charger" in text
    assert "processes only 14 frames/s (under 20)" in text
    assert "irregular frames: gaps up to 367 ms (median 67 ms, p90 100 ms)" in text
    assert "the person detector (268 ms) probably blocks the pose processing: update the kifive app" in text
    assert "needs a 262 ms output delay (latency p90 157 ms + frame interval p90 100 ms)" in text
    assert "limited to 250 ms" in text
    # the same phone with the current app reporting every cause it knows: one warning per cause
    take = status_row(android_status(did, camera={"fps": 30}, fps=14.2, camera_fps=30.0, pose_ms=45.0,
                                     debuggable=True, power_save=True, battery_pct=7, charging=False,
                                     thermal_headroom=0.93, interval_p50_ms=66.7, interval_p90_ms=100.0,
                                     interval_max_ms=383.3), fps=14.0)
    w = phone_perf_warnings(take, FS_TAKE, 250.0)
    text = " | ".join(x["text"] for x in w)
    assert causes(w) == ["debuggable", "battery", "thermal", "npu", "fps", "irregular", "delay"], text
    assert w[0]["text"].startswith("debuggable APK: slow; install the current app")
    assert w[1]["text"] == ("battery saver is on: Android throttles the camera, CPU and NPU (battery 7 % and not "
                            "charging: connect a charger)")
    assert "thermal headroom 0.93: the phone is about to throttle" in text
    assert "NPU slower than expected: pose model 45 ms on qnn-htp" in text
    assert "processes only 14 of the 30 frames/s its camera delivers" in text
    assert "irregular frames: gaps up to 367 ms (median 67 ms, p90 100 ms); the phone's own processing stalls (gaps " \
        "up to 383 ms there)" in text
    assert "person detector" not in text                # its detector runs on its own thread
    # each check on its own, at its threshold
    def one(fs: dict = FS_GOOD, hub: dict | None = None, **status) -> list[str]:
        """Warning texts of a current app's STATUS with ``status`` changes, ``hub`` row values."""
        row = status_row(android_status(did, **status), **(hub or {}))
        return [x["text"] for x in phone_perf_warnings(row, fs, 250.0)]

    assert one(battery_pct=15) == ["battery 15 % and not charging: connect a charger (a low battery turns on the "
                                   "battery saver, which throttles the phone)"]
    assert one(battery_pct=16) == [] and one(battery_pct=5, charging=True) == [] and one(battery_pct=5, charging=None) == []
    assert one(power_save=True) == ["battery saver is on: Android throttles the camera, CPU and NPU"]
    assert one(thermal_headroom=0.89) == [] and one(thermal_headroom=None) == []
    assert one(thermal_headroom=1.05)[0].startswith("thermal headroom 1.05: the phone is throttling")
    assert one(pose_ms=15.0) == [] and one(pose_ms=40.0, model={"backend": "cpu"}) == []
    assert one(pose_ms=15.1) == ["NPU slower than expected: pose model 15 ms on qnn-htp (2-8 ms expected)"]
    # processing rate: under 0.8 x the camera's rate (phone), or under 20 frames/s received (hub)
    assert one(fps=48.0, camera_fps=60.0) == []
    assert one(fps=47.0, camera_fps=60.0) == ["processes only 47 of the 60 frames/s its camera delivers: fast motion "
                                              "is tracked less accurately and the output delay grows"]
    assert one(hub={"fps": 19.0})[0].startswith("processes only 19 frames/s (under 20)")    # FRAMEs lost on the way
    # gaps the phone reports: more than 3 camera frame periods (50 ms at 60 fps, 100 ms at 30 fps)
    assert one(interval_max_ms=50.0) == [] and one(interval_max_ms=90.0, camera={"fps": 30}) == []
    assert one(interval_max_ms=60.0) == ["irregular frames on the phone: gaps up to 60 ms (median 17 ms, p90 17 ms), "
                                         "more than 3 camera frames (50 ms)"]
    # gaps the hub measures while the phone's own are short: lost on the network
    fs_gaps = {**FS_GOOD, "irregular": True, "interval_ms": {"p50": 16.7, "p90": 33.4, "max": 200.0, "long": 2}}
    assert one(fs=fs_gaps) == ["irregular frames: gaps up to 200 ms (median 17 ms, p90 33 ms); the phone processes "
                               "its frames regularly (gaps up to 33 ms there): frames are lost or late on the network"]
    # no frame-rate verdict before the frames flow (startup), outside track mode or when they stopped
    assert one(fs={**FS_GOOD, "frames": 10}, hub={"fps": 5.0}, fps=5.0) == []
    assert one(hub={"fps": 5.0, "state": "preview"}, fps=5.0) == []
    assert one(hub={"fps": 5.0, "last_frame_age_ms": 5000.0}, fps=5.0) == []
    # an idle phone: no frame checks, but what it reports about itself still counts
    idle = status_row(android_status(did, debuggable=True, battery_pct=7, fps=0.0, camera_fps=0.0,
                                     interval_max_ms=383.3), state="idle", fps=0.0, last_frame_age_ms=None)
    assert causes(phone_perf_warnings(idle, FS_TAKE, 250.0)) == ["debuggable", "battery"]


async def test_dashboard_shows_slow_phone_and_delay_warnings(tmp_path: Path) -> None:
    """End to end: STATUS (as the Android app sends it) and FRAMEs in, the dashboard row out."""
    gt = ground_truth(2)
    app = make_app(tmp_path, calibration=gt)
    size = tuple(gt.cameras[0].image_size)
    a, b = gt.device_ids
    add_phone(app, a, port=6001)
    add_phone(app, b, port=6002)
    status = android_status(a, name="slow", camera={"fps": 30}, fps=7.1, camera_fps=30.0, infer_ms=86.9,
                            det_ms=268.3, pose_ms=50.0, sample_ms=4.2, debuggable=True, battery_pct=7,
                            interval_p50_ms=66.7, interval_p90_ms=100.0, interval_max_ms=383.3)
    status["stats"]["unknown_key"] = 1
    app.udp.handle(P.encode_json(P.MSG_STATUS, status), ("10.0.0.2", 6001), now_ns())
    app.udp.handle(P.encode_json(P.MSG_STATUS, old_android_status(b)), ("10.0.0.2", 6002), now_ns())
    # 40 frames over 2.6 s from each phone, phone a with 300 ms latency: the delay hits its maximum
    t_end = now_ns()
    t_start = t_end - 2_600_000_000
    for k in range(40):
        tc = t_start + k * 65_000_000
        app.udp.handle(frame(a, tc, size, seq=k + 1), ("10.0.0.2", 6001), tc + 300_000_000)
        app.udp.handle(frame(b, tc + 5_000_000, size, seq=k + 1), ("10.0.0.2", 6002), tc + 40_000_000)
    for k in range(120):
        app.engine.step(t_end - 1_000_000_000 + k * 16_666_667)
    st = json.loads(json.dumps(app.state(), allow_nan=False))
    by_id = {p["device_id"]: p for p in st["phones"]}
    pa, pb = by_id[a], by_id[b]
    assert pa["debuggable"] is True and pa["power_save"] is False and pa["camera_fps"] == 30.0
    assert pa["timings_ms"]["det_ms"] == 268.3 and pa["timings_ms"]["pose_ms"] == 50.0
    assert pa["phone_interval_ms"]["max"] == 383.3 and pa["model"]["detail"].startswith("QNN HTP")
    assert pa["timing"] == "pose 50 ms · crop 4 ms · det 268 ms async · 7/30 fps" and pa["fusion"]["delay_limited"]
    texts = [w["text"] for w in pa["warnings"]]
    assert causes(pa["warnings"]) == ["debuggable", "battery", "npu", "fps", "irregular", "delay"], texts
    assert any("output delay" in t and "limited to 250 ms" in t for t in texts), texts
    assert "processes only 7 of the 30 frames/s its camera delivers" in texts[3]
    assert texts[4].startswith("irregular frames on the phone: gaps up to 383 ms (median 67 ms, p90 100 ms)")
    # the old app: no breakdown; only the hub's own checks (it sends 15 frames/s)
    assert pb["timing"] is None and pb["timings_ms"]["pose_ms"] is None and pb["debuggable"] is None
    assert causes(pb["warnings"]) == ["fps"] and pb["warnings"][0]["text"].startswith("processes only 15 frames/s")
    assert not pb["fusion"]["delay_limited"]
    eng = st["engine"]
    assert eng["delay_limited"] and eng["delay_max_ms"] == 250.0 and eng["delay_need_ms"] > 300.0
    assert [w["level"] for w in eng["warnings"]] == ["warn"] and "at its maximum (250 ms)" in eng["warnings"][0]["text"]
