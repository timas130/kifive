"""Integration tests: the hub application with simulated phones over real sockets.

1. Tracking: hub + 3 simulated phones (``kifive-hub sim`` in a subprocess, real UDP / HTTP) with the
   ground-truth calibration -> a UDP listener receives KFLL STATIC + FRAME packets that decode per
   SPEC 10 (independent decoder below), 64 bones, pose error vs ground truth < 3 cm after warm-up,
   clock offsets recovered; the session is recorded and the .kfrec replayed (recorder round trip).
2. Calibration: the whole wizard through the HTTP API while the simulated phones upload rendered
   ChArUco JPEGs -> calibration within tolerance of the ground truth.
3. Dashboard + API: static files, /api/state, /ws, uploads / previews, models, commands, a phone
   on a raw UDP socket receiving CONFIG / COMMAND.

The simulator runs in its own process (as in real use) so that its timing does not compete with
the hub's event loop; the actor time origin ``--t0-ns`` is shared (the hub clock,
``kifive_hub.clock.now_ns``, is system-wide), so this process rebuilds the identical ground truth
from the same seed.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import struct
import sys
import time
import zlib
from pathlib import Path

import aiohttp
import numpy as np
import pytest

from kifive_hub import protocol as P
from kifive_hub import skeleton as S
from kifive_hub.app import HubApp
from kifive_hub.clock import now_ns
from kifive_hub.calibration.geometry import rot_angle_deg
from kifive_hub.calibration.store import Calibration
from kifive_hub.config import HubConfig
from kifive_hub.recorder import RecordingReader, replay
from kifive_hub.sim import SimConfig, Simulator

from synth_helpers import PERF_SCALE

#: Median end-to-end latency (mid-exposure -> KFLL received) on the development machine: the
#: adaptive delay (the phones' p90 latency + p90 frame interval + 5 ms, about 55 ms with the
#: simulated phones) plus the step and the send. The phones' latency includes this machine's
#: scheduling delays, so the budget scales with ``PERF_SCALE`` (doubled on CI, where up to 113 ms
#: were seen); a delay stuck at its 250 ms maximum fails either way.
LATENCY_BUDGET_MS = 100.0 * PERF_SCALE

BODY = [S.BONE_INDEX[b] for b in S.BONES
        if not any(x in b for x in ("thumb", "index", "middle", "ring", "pinky", "root", "ball", "metacarpal"))]
FINGERS = [S.BONE_INDEX[b] for b in S.BONES if any(x in b for x in ("thumb_0", "index_0", "middle_0", "ring_0", "pinky_0"))]


# ============================================================================================ helpers
def hub_config(tmp: Path, **phones) -> HubConfig:
    cfg = HubConfig(data_dir=tmp)
    cfg.network.bind = "127.0.0.1"
    cfg.network.udp_port = 0
    cfg.network.http_port = 0
    cfg.network.beacon = False
    for k, v in phones.items():
        setattr(cfg.phones, k, v)
    return cfg


async def start_sim(udp_port: int, data_dir: Path, seed: int, t0_ns: int, duration_s: float, *extra: str):
    return await asyncio.create_subprocess_exec(
        sys.executable, "-m", "kifive_hub", "--data-dir", str(data_dir), "-q", "sim", "--hub", f"127.0.0.1:{udp_port}",
        "--seed", str(seed), "--t0-ns", str(t0_ns), "--duration", str(duration_s), "--stats-every", "0", *extra,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)


async def stop_proc(proc) -> str:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), 20)
    except TimeoutError:
        proc.kill()
        out, _ = await proc.communicate()
    return (out or b"").decode(errors="replace")


class Listener(asyncio.DatagramProtocol):
    """Collects datagrams with their (hub-clock) receive time."""

    def __init__(self) -> None:
        self.packets: list[tuple[int, bytes]] = []

    def datagram_received(self, data: bytes, addr) -> None:
        self.packets.append((now_ns(), data))


def kfll_decode(data: bytes) -> dict:
    """SPEC 10 decoder written independently of kifive_hub.outputs.livelink."""
    magic, ptype, version, flags = struct.unpack_from("<4sBBH", data, 0)
    assert magic == b"KFLL" and version == 1 and flags == 0 and ptype in (1, 2)
    off = 8
    (n,) = struct.unpack_from("<H", data, off)
    subject = data[off + 2: off + 2 + n].decode("utf-8")
    off += 2 + n
    (static_id,) = struct.unpack_from("<I", data, off)
    off += 4
    if ptype == 1:
        assert zlib.crc32(data[off:]) & 0xFFFFFFFF == static_id, "static_id is the CRC-32 of the rest"
        role, nb = struct.unpack_from("<BH", data, off)
        off += 3
        bones = []
        for _ in range(nb):
            ln = data[off]
            name = data[off + 1: off + 1 + ln].decode("utf-8")
            (parent,) = struct.unpack_from("<h", data, off + 1 + ln)
            bones.append((name, parent))
            off += 1 + ln + 2
        (nc,) = struct.unpack_from("<H", data, off)
        off += 2
        curves = []
        for _ in range(nc):
            ln = data[off]
            curves.append(data[off + 1: off + 1 + ln].decode("utf-8"))
            off += 1 + ln
        assert off == len(data)
        return {"type": 1, "subject": subject, "static_id": static_id, "role": role, "bones": bones, "curves": curves}
    seq, ts = struct.unpack_from("<Id", data, off)
    off += 12
    (nb,) = struct.unpack_from("<H", data, off)
    off += 2
    tr = np.frombuffer(data, "<f4", nb * 7, off).reshape(nb, 7).astype(np.float64)
    off += 28 * nb
    (nc,) = struct.unpack_from("<H", data, off)
    off += 2
    cv = np.frombuffer(data, "<f4", nc, off).astype(np.float64)
    off += 4 * nc
    assert off == len(data)
    return {"type": 2, "subject": subject, "static_id": static_id, "seq": seq, "t": ts, "transforms": tr, "curves": cv}


def ue_local_to_world_positions(tr: np.ndarray) -> np.ndarray:
    """KFLL transforms (parent-relative, Unreal frame, cm, xyzw) -> global positions in hub world m.

    FK in the Unreal frame, then ``U -> W`` (inverse of SPEC 2.1 ``p_U = 100 (x, -y, z)``)."""
    q_wxyz = np.stack((tr[:, 6], tr[:, 3], tr[:, 4], tr[:, 5]), axis=1)
    _, gp = S.fk(q_wxyz, tr[:, :3])
    return gp * np.array([0.01, -0.01, 0.01])


# ============================================================================================ 1 tracking
async def test_tracking_end_to_end_with_simulated_phones(tmp_path: Path) -> None:
    seed, duration = 11, 14.0
    t0 = now_ns()
    truth = Simulator(SimConfig(phones=3, seed=seed, t0_ns=t0))           # same seed + t0 as the subprocess
    cfg = hub_config(tmp_path, mode="track")
    truth.write_ground_truth(cfg.calibration_path)
    loop = asyncio.get_running_loop()
    ll_tr, listener = await loop.create_datagram_endpoint(Listener, local_addr=("127.0.0.1", 0))
    cfg.outputs.livelink.port = ll_tr.get_extra_info("sockname")[1]
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    proc = None
    try:
        assert app.engine.calibration is not None and app.calibration_source == "file"
        rec = await app.command({"cmd": "record_start", "name": "e2e"})
        assert rec["ok"], rec
        proc = await start_sim(app.udp.port, tmp_path, seed, t0, duration)
        await asyncio.wait_for(proc.wait(), duration + 30)
        state = app.state()
        now = now_ns()
        clock_err = {d: ph.clock.offset_at(now) - truth.phones[i].true_offset_ns(now)
                     for i, d in enumerate(p.device_id for p in truth.phones) for ph in [app.udp.phones[d]]}
        stop = await app.command({"cmd": "record_stop"})
    finally:
        out = await stop_proc(proc) if proc is not None else ""
        await app.stop()
        ll_tr.close()
    assert proc.returncode == 0, out

    # ---- KFLL packets (SPEC 10)
    pk = [(t, kfll_decode(d)) for t, d in listener.packets]
    statics = {}
    for _, m in pk:
        if m["type"] == 1:
            statics.setdefault(m["subject"], []).append(m)
    body_static, face_static = statics["KiFive"][-1], statics["KiFive_Face"][-1]
    assert body_static["role"] == 0 and len(body_static["bones"]) == 64
    assert [b for b, _ in body_static["bones"]] == list(S.BONES) and [p for _, p in body_static["bones"]] == list(S.PARENTS)
    assert body_static["curves"] == list(S.CURVE_NAMES)
    assert face_static["role"] == 1 and face_static["bones"] == [] and face_static["curves"] == list(S.FACE_CURVE_NAMES)
    assert len(statics["KiFive"]) >= duration - 6                           # repeated every second
    frames = [(t, m) for t, m in pk if m["type"] == 2 and m["subject"] == "KiFive"]
    face_frames = [m for _, m in pk if m["type"] == 2 and m["subject"] == "KiFive_Face"]
    assert len(frames) > 50 * (duration - 4)
    assert all(m["static_id"] == body_static["static_id"] and m["transforms"].shape == (64, 7)
               and m["curves"].shape == (len(S.CURVE_NAMES),) for _, m in frames)
    assert all(m["static_id"] == face_static["static_id"] and m["transforms"].shape == (0, 7) for m in face_frames)
    seqs = np.array([m["seq"] for _, m in frames])
    ts = np.array([m["t"] for _, m in frames])
    assert np.all(np.diff(seqs) == 1) and np.all(np.diff(ts) > 0)
    q = np.concatenate([m["transforms"][:, 3:] for _, m in frames])
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)

    # ---- pose accuracy vs ground truth (after 4 s of warm-up), end-to-end latency
    errs, ferrs, lat = [], [], []
    for t_recv, m in frames:
        T = int(round(m["t"] * 1e9))
        if T - t0 < 4e9:
            continue
        gp = ue_local_to_world_positions(m["transforms"])
        _, gt = truth.gt_pose(T)
        e = np.linalg.norm(gp - gt, axis=1)
        errs.append(e[BODY])
        ferrs.append(e[FINGERS])
        lat.append((t_recv - T) / 1e6)
        c = m["curves"]
        assert np.all((c >= -1e-6) & (c <= 1.0 + 1e-6))
    errs, ferrs, lat = np.concatenate(errs), np.concatenate(ferrs), np.array(lat)
    eng = state["engine"]
    print(f"\n[tracking] {len(frames)} KFLL frames; body bone position error mean {errs.mean() * 100:.2f} cm, "
          f"median {np.median(errs) * 100:.2f} cm, p95 {np.quantile(errs, 0.95) * 100:.2f} cm; fingers mean "
          f"{ferrs.mean() * 100:.2f} cm")
    print(f"[tracking] end-to-end latency (mid-exposure -> KFLL received) p50 {np.median(lat):.1f} ms, "
          f"p95 {np.quantile(lat, 0.95):.1f} ms; engine step p50 {eng['step_ms_p50']} ms, p95 {eng['step_ms_p95']} ms; "
          f"fusion {eng['tick_hz']} Hz; adaptive delay {eng['delay_ms']:.1f} ms")
    for p in state["phones"]:
        print(f"[tracking] {p['name']}: {p['fps']} fps, loss {p['loss_pct']} %, latency p50/p90 "
              f"{p['latency_ms']['p50']:.1f}/{p['latency_ms']['p90']:.1f} ms, clock error "
              f"{clock_err[p['device_id']] / 1e6:+.3f} ms, drift {p['clock']['drift_ppm']:.1f} ppm")
    assert errs.mean() < 0.03 and np.quantile(errs, 0.95) < 0.06
    assert ferrs.mean() < 0.05
    assert np.median(lat) < LATENCY_BUDGET_MS
    assert eng["tick_hz"] > 55 and eng["step_ms_p50"] < 10.0

    # ---- phones and clocks
    assert len(state["phones"]) == 3
    for p in state["phones"]:
        assert p["online"] and p["state"] == "track" and p["calibration"] == "ok"
        assert p["fps"] > 50 and p["loss_pct"] < 5.0
        assert p["clock"]["ready"] and abs(clock_err[p["device_id"]]) < 1.5e6           # < 1.5 ms

    # ---- recorder round trip: replay the recording into a fresh engine
    assert stop["ok"]
    path = Path(stop["recording"]["path"])
    summary = RecordingReader(path).summary()
    assert summary["calibrated"] and summary["messages"]["FRAME"] > 2000 and summary["messages"]["SYNC_PONG"] > 50
    poses = []
    _, rstats = replay(path, speed=0.0, on_pose=poses.append)
    rerr = []
    for res in poses:
        if res.timestamp_ns - t0 < 4e9:
            continue
        _, gt = truth.gt_pose(res.timestamp_ns)
        rerr.append(np.linalg.norm(res.bone_global_pos[BODY] - gt[BODY], axis=1))
    rerr = np.concatenate(rerr)
    print(f"[replay] {rstats.poses} poses at {rstats.to_json()['speedup']}x real time, body error mean "
          f"{rerr.mean() * 100:.2f} cm")
    assert rstats.frames_no_clock < 0.05 * rstats.frames and rerr.mean() < 0.03


# ============================================================================================ 2 calibration
async def test_calibration_wizard_via_api(tmp_path: Path) -> None:
    seed = 2
    t0 = now_ns()
    gt = Simulator(SimConfig(phones=3, seed=seed, t0_ns=t0)).ground_truth()
    cfg = hub_config(tmp_path, calib_interval_ms=100)
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    proc = await start_sim(app.udp.port, tmp_path, seed, t0, 240, "--board-hold", "0.6")
    base = f"http://127.0.0.1:{app.http_port}"
    t_start = time.monotonic()
    timings = {}
    try:
        async with aiohttp.ClientSession() as cs:
            async def post(path: str, body: dict | None = None) -> tuple[int, dict]:
                async with cs.post(base + path, json=body or {}) as r:
                    return r.status, await r.json()

            async def get(path: str) -> dict:
                async with cs.get(base + path) as r:
                    assert r.status == 200
                    return await r.json()

            async def wait_for(pred, timeout: float, what: str) -> dict:
                t_end = time.monotonic() + timeout
                while time.monotonic() < t_end:
                    st = await get("/api/calibration")
                    if pred(st):
                        return st
                    await asyncio.sleep(0.5)
                raise AssertionError(f"timed out waiting for {what}: {json.dumps(st)[:2000]}")

            t_end = time.monotonic() + 20
            while len(app.udp.phones) < 3 and time.monotonic() < t_end:
                await asyncio.sleep(0.1)
            assert len(app.udp.phones) == 3
            # 1. intrinsics: starting the step puts every phone into calibrate mode
            s, r = await post("/api/calibration/step", {"step": "intrinsics"})
            assert s == 200 and r["ok"] and app.mode == "calibrate"
            await wait_for(lambda st: len(st["cameras"]) == 3 and min(c["views_selected"] for c in st["cameras"].values()) >= 22,
                           90, "intrinsics views")
            s, r = await post("/api/calibration/intrinsics")
            assert s == 200 and r["ok"], r
            timings["intrinsics"] = time.monotonic() - t_start
            for d, c in r["cameras"].items():
                assert c["rms_px"] < 0.5 and abs(c["fx"] / gt.by_device(d).K[0, 0] - 1) < 0.01
            # 2. extrinsics: the board is held still at poses through the volume
            s, r = await post("/api/calibration/step", {"step": "extrinsics"})
            assert r["ok"]
            st = await wait_for(lambda st: st["extrinsics"]["groups_available"] >= 28
                                and min(c["frames"]["extrinsics"] for c in st["cameras"].values()) >= 10, 150,
                                "board views")
            timings["extrinsics capture"] = time.monotonic() - t_start
            # the phones upload on the shared hub-time slots (X-KF-Slot): the board poses group by slot
            assert st["extrinsics"]["slot_groups"] >= 0.8 * st["extrinsics"]["groups_available"], st["extrinsics"]
            assert all(c["upright_deg"] == 90.0 for c in st["cameras"].values())        # portrait rig
            # 3. floor: the board lies on the floor at the world origin
            s, r = await post("/api/calibration/step", {"step": "floor"})
            await wait_for(lambda st: min(c["frames"]["floor"] for c in st["cameras"].values()) >= 3, 60, "floor frames")
            await post("/api/calibration/step", {"step": "idle"})
            s, r = await post("/api/calibration/extrinsics")
            assert s == 200 and r["ok"], r
            assert r["rms_px"] < 0.8 and r["floor"]["ok"] and r["floor"]["method"] == "board_floor"
            assert app.engine.calibration is not None and app.calibration_source == "wizard"    # applied live
            st = await get("/api/state")
            assert st["calibration"]["calibrated"] and st["calibration"]["source"] == "wizard"
            # 4. save
            s, r = await post("/api/calibration/save")
            assert s == 200 and r["ok"] and Path(r["path"]) == cfg.calibration_path
            timings["saved"] = time.monotonic() - t_start
            async with cs.get(base + "/api/calibration/file") as resp:
                assert resp.status == 200 and json.loads(await resp.text())["world"]["method"] == "board_floor"
    finally:
        await stop_proc(proc)
        await app.stop()
    calib = Calibration.load(cfg.calibration_path)
    assert calib.world["method"] == "board_floor"
    print(f"\n[calibration] wizard timings {', '.join(f'{k} {v:.1f} s' for k, v in timings.items())}")
    for g in gt.cameras:
        c = calib.by_device(g.device_id)
        fx = abs(c.K[0, 0] / g.K[0, 0] - 1)
        cen = float(np.linalg.norm(c.center_w - g.center_w))
        rot = rot_angle_deg(c.R, g.R)
        print(f"[calibration] {g.name}: fx error {fx * 100:.3f} %, centre error {cen * 100:.2f} cm, rotation error "
              f"{rot:.3f} deg, RMS intrinsics {c.intrinsics_rms_px:.3f} px / extrinsics {c.extrinsics_rms_px:.3f} px")
        assert fx < 0.01 and cen < 0.03 and rot < 0.75
        assert tuple(c.image_size) == tuple(g.image_size)


# ============================================================================================ 3 dashboard / API
async def test_dashboard_static_files_api_and_phone_protocol(tmp_path: Path) -> None:
    cfg = hub_config(tmp_path)
    # a (fake but complete) model so the model endpoints have something to serve
    mdir = tmp_path / "models" / "rtmw-m-256"
    mdir.mkdir(parents=True)
    (mdir / "pose.onnx").write_bytes(b"P" * 100)
    (mdir / "det.onnx").write_bytes(b"D" * 50)
    meta = {"id": "rtmw-m-256", "name": "test", "layout_id": 1, "num_kpts": 133,
            "pose": {"file": "pose.onnx", "size": 100, "sha256": "x", "input_w": 192, "input_h": 256},
            "det": {"file": "det.onnx", "size": 50, "sha256": "y", "input_w": 416, "input_h": 416}}
    (mdir / "meta.json").write_text(json.dumps(meta))
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    base = f"http://127.0.0.1:{app.http_port}"
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(2.0)
    did = "00000000000000ee"

    def recv_json(mtype: int) -> dict:
        while True:
            m = P.decode(sock.recv(65536))
            if isinstance(m, P.JsonMessage) and m.type == mtype:
                return m.body

    try:
        async with aiohttp.ClientSession() as cs:
            # static dashboard
            for path, ctype in (("/", "text/html"), ("/static/app.js", "javascript"), ("/static/view3d.js", "javascript"),
                                ("/static/style.css", "text/css"), ("/favicon.ico", "svg")):
                async with cs.get(base + path) as r:
                    assert r.status == 200, path
                    assert ctype in r.headers["Content-Type"], (path, r.headers["Content-Type"])
                    body = await r.text()
                    assert len(body) > 100
            async with cs.get(base + "/static/../config.py") as r:
                assert r.status in (403, 404)
            # state + skeleton
            async with cs.get(base + "/api/state") as r:
                st = await r.json()
            assert st["type"] == "status" and st["hub"]["http_port"] == app.http_port and st["phones"] == []
            assert set(st) >= {"hub", "phones", "engine", "outputs", "calibration", "wizard", "recording", "network"}
            assert st["calibration"]["calibrated"] is False and st["outputs"]["livelink"]["port"] == 39600
            async with cs.get(base + "/api/skeleton") as r:
                sk = await r.json()
            assert sk["bones"] == list(S.BONES) and len(sk["kpt_names"]) == 133 and sk["body_edges"]
            # models
            async with cs.get(base + "/models/index.json") as r:
                idx = await r.json()
            assert [m["id"] for m in idx["models"]] == ["rtmw-m-256"]
            async with cs.get(base + "/models/rtmw-m-256/det.onnx") as r:
                assert r.status == 200 and await r.read() == b"D" * 50
            for bad in ("/models/rtmw-m-256/other.bin", "/models/nope/pose.onnx", "/models/..%2f..%2fetc/pose.onnx"):
                async with cs.get(base + bad) as r:
                    assert r.status == 404, bad

            # a phone on a raw UDP socket: HELLO -> CONFIG with the real HTTP port
            sock.sendto(P.encode_json(P.MSG_HELLO, {"device_id": did, "name": "Raw", "state": "idle",
                                                    "camera": {"width": 1280, "height": 720}}), ("127.0.0.1", app.udp.port))
            cfg_body = await asyncio.to_thread(recv_json, P.MSG_CONFIG)
            assert cfg_body["http_base"] == f"http://127.0.0.1:{app.http_port}" and cfg_body["mode"] == "idle"
            assert cfg_body["camera"] == {"width": 1280, "height": 720, "fps": 60} and cfg_body["model_id"] == "rtmw-m-256"
            # commands over HTTP: mode -> CONFIG, phone action -> COMMAND
            async with cs.post(base + "/api/command", json={"cmd": "set_mode", "mode": "preview"}) as r:
                assert r.status == 200 and (await r.json())["phones"] == 1
            assert (await asyncio.to_thread(recv_json, P.MSG_CONFIG))["mode"] == "preview"
            async with cs.post(base + "/api/command", json={"cmd": "phone", "device_id": did, "action": "identify"}) as r:
                assert (await r.json())["ok"]
            assert await asyncio.to_thread(recv_json, P.MSG_COMMAND) == {"cmd": "identify"}
            async with cs.post(base + "/api/command", json={"cmd": "set_mode", "mode": "dance"}) as r:
                assert r.status == 400
            async with cs.post(base + "/api/command", data=b"[1,2]", headers={"Content-Type": "application/json"}) as r:
                assert r.status == 400

            # uploads: preview stored and served; validation
            jpeg = bytes.fromhex("ffd8ffe000104a46494600") + b"\x00" * 64 + b"\xff\xd9"
            hdr = {"X-KF-Kind": "preview", "X-KF-Timestamp": "123", "Content-Type": "image/jpeg"}
            async with cs.post(f"{base}/api/phones/{did}/frame", data=jpeg, headers=hdr) as r:
                assert r.status == 204
            async with cs.get(f"{base}/api/phones/{did}/preview.jpg") as r:
                assert r.status == 200 and await r.read() == jpeg and r.headers["Content-Type"] == "image/jpeg"
            async with cs.get(f"{base}/api/phones/0000000000000001/preview.jpg") as r:
                assert r.status == 404
            for path, h, data, code in (("/api/phones/zz/frame", hdr, jpeg, 400),
                                        (f"/api/phones/{did}/frame", {**hdr, "X-KF-Kind": "movie"}, jpeg, 400),
                                        (f"/api/phones/{did}/frame", hdr, b"not a jpeg", 400),
                                        (f"/api/phones/{did}/frame", {**hdr, "X-KF-Timestamp": "x"}, jpeg, 400),
                                        (f"/api/phones/{did}/frame", {**hdr, "X-KF-Kind": "calib"}, jpeg, 409)):
                async with cs.post(base + path, data=data, headers=h) as r:
                    assert r.status == code, (path, h, await r.text())
            async with cs.post(f"{base}/api/phones/{did}/frame", data=jpeg, headers={**hdr, "X-KF-Kind": "snapshot"}) as r:
                assert r.status == 204
            await asyncio.sleep(0.2)
            assert len(list((tmp_path / "snapshots" / did).glob("*.jpg"))) == 1

            # WebSocket: hello, status, command round trip, pushed status
            async with cs.ws_connect(base + "/ws") as ws:
                hello = await ws.receive_json(timeout=5)
                assert hello["type"] == "hello" and hello["bones"] == list(S.BONES)
                st = await ws.receive_json(timeout=5)
                assert st["type"] == "status" and st["phones"][0]["device_id"] == did
                assert st["phones"][0]["preview"]["kind"] == "snapshot"
                await ws.send_json({"type": "command", "id": 7, "cmd": "set_filter", "strength": 2.0})
                got = None
                for _ in range(20):
                    m = await ws.receive_json(timeout=5)
                    if m["type"] == "result":
                        got = m
                        break
                assert got == {"type": "result", "id": 7, "cmd": "set_filter", "ok": True, "strength": 2.0}
                assert np.allclose(app.engine.filter.min_cutoff[0], cfg.engine.filter_body_min_cutoff / 2.0)
                m = await ws.receive_json(timeout=5)
                assert m["type"] == "status" and m["engine"]["settings"]["filter_strength"] == 2.0

            # outputs + engine settings commands
            async with cs.post(base + "/api/command", json={"cmd": "set_output", "output": "vmc", "enabled": True,
                                                            "port": 39999}) as r:
                assert (await r.json())["ok"] and app.vmc is not None and app.vmc.addr == ("127.0.0.1", 39999)
            async with cs.post(base + "/api/command", json={"cmd": "set_delay", "ms": 60}) as r:
                assert (await r.json())["delay_ms"] == 60.0
            assert app.engine.buffers.delay.min_ns == app.engine.buffers.delay.max_ns == 60e6
            async with cs.post(base + "/api/command", json={"cmd": "set_delay", "ms": None}) as r:
                assert (await r.json())["delay_ms"] is None
            async with cs.post(base + "/api/command", json={"cmd": "set_proportions_mode", "mode": "actor"}) as r:
                assert (await r.json())["ok"] and app.engine.solver.cfg.proportions_mode == "actor"
            for c in ("capture_proportions", "neutral_face", "reset_engine"):
                async with cs.post(base + "/api/command", json={"cmd": c}) as r:
                    assert (await r.json())["ok"]

            # calibration: load a document (as `kifive-hub sim --install-gt` does), then revert
            gt = Simulator(SimConfig(phones=2, seed=4)).ground_truth()
            async with cs.post(base + "/api/calibration/load", json={"calibration": gt.to_json(), "save": True}) as r:
                res = await r.json()
            assert res["ok"] and app.engine.calibration.device_ids == gt.device_ids and cfg.calibration_path.is_file()
            async with cs.get(base + "/api/calibration") as r:
                cal = await r.json()
            assert cal["in_use"]["calibrated"] and len(cal["in_use"]["cameras"]) == 2 and cal["step"] == "idle"
            async with cs.post(base + "/api/calibration/load", json={"calibration": {"cameras": "x"}}) as r:
                assert r.status == 400
            async with cs.post(base + "/api/calibration/bogus") as r:
                assert r.status == 400
            async with cs.post(base + "/api/calibration/revert") as r:
                assert (await r.json())["calibrated"] is True
            # recordings + config
            async with cs.post(base + "/api/command", json={"cmd": "record_start", "name": "t1"}) as r:
                assert (await r.json())["ok"]
            sock.sendto(P.encode_json(P.MSG_STATUS, {"device_id": did, "state": "preview"}), ("127.0.0.1", app.udp.port))
            await asyncio.sleep(0.1)
            async with cs.post(base + "/api/command", json={"cmd": "record_stop"}) as r:
                rs = (await r.json())["recording"]
            assert rs["name"] == "t1.kfrec" and rs["datagrams"] >= 1
            async with cs.get(base + "/api/recordings") as r:
                assert [x["name"] for x in (await r.json())["recordings"]] == ["t1.kfrec"]
            async with cs.get(base + "/api/config") as r:
                assert (await r.json())["network"]["bind"] == "127.0.0.1"
    finally:
        sock.close()
        await app.stop()


async def test_cli_help_and_misc_commands(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from kifive_hub.cli import COMMANDS, main

    assert main([]) == 0
    assert "export-skeleton" in capsys.readouterr().out
    for c in COMMANDS:
        with pytest.raises(SystemExit) as e:
            main([c, "--help"])
        assert e.value.code == 0
        assert "usage" in capsys.readouterr().out.lower()
    assert main(["--data-dir", str(tmp_path), "export-skeleton", "--out", str(tmp_path / "K.glb")]) == 0
    assert (tmp_path / "K.glb").read_bytes()[:4] == b"glTF"
    capsys.readouterr()
    assert main(["--data-dir", str(tmp_path), "config"]) == 0
    assert json.loads(capsys.readouterr().out)["network"]["udp_port"] == 39500
    assert main(["--data-dir", str(tmp_path), "board", "--paper", "A3", "--out", str(tmp_path / "b"), "--no-pdf"]) == 0
    assert (tmp_path / "b.png").is_file()
    assert main(["--data-dir", str(tmp_path), "models", "list", "--json"]) == 0
    assert main(["--data-dir", str(tmp_path), "replay", str(tmp_path / "missing.kfrec")]) == 1
    (tmp_path / "hub.toml").write_text("[network]\nudp_port = 'x'\n")
    assert main(["--data-dir", str(tmp_path), "config"]) == 2


def test_cli_help_texts_and_replay_by_name(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from kifive_hub.cli import main, replay_path
    from kifive_hub.recorder import RecordingWriter

    assert main([]) == 0
    out = capsys.readouterr().out
    assert "kifive-hub run --mode track" in out and "calibration.json is not changed" in out
    for cmd, text in (("sim", "--save-gt"), ("board", "kifive_charuco_<paper>_<cols>x<rows>_<square>mm"),
                      ("replay", ".kfrec may be left out")):
        with pytest.raises(SystemExit):
            main([cmd, "--help"])
        assert text in " ".join(capsys.readouterr().out.split()), cmd
    # `kifive-hub replay NAME`: NAME, recordings/NAME or recordings/NAME.kfrec
    rdir = tmp_path / "recordings"
    RecordingWriter(rdir / "take1.kfrec", {"layout_id": 1}).close()
    assert replay_path("take1", rdir) == rdir / "take1.kfrec"
    assert replay_path("take1.kfrec", rdir) == rdir / "take1.kfrec"
    assert replay_path(str(rdir / "take1.kfrec"), rdir) == rdir / "take1.kfrec"
    assert replay_path("take2", rdir) == Path("take2")
    assert main(["--data-dir", str(tmp_path), "replay", "take1", "--info"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] == str(rdir / "take1.kfrec")


async def test_sim_install_gt_does_not_replace_the_saved_calibration(tmp_path: Path) -> None:
    """`kifive-hub sim --install-gt` gives a running hub the true calibration for that run only (the
    operator's calibration.json stays, Revert goes back to it); `--save-gt` also saves it."""
    cfg = hub_config(tmp_path / "hub")
    own = Simulator(SimConfig(phones=2, seed=11)).ground_truth()
    own.save(cfg.calibration_path)
    before = cfg.calibration_path.read_bytes()
    seed, t0 = 3, now_ns()
    gt = Simulator(SimConfig(seed=seed, t0_ns=t0)).ground_truth()
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    try:
        for flag, source in (("--install-gt", "uploaded"), ("--save-gt", "file")):
            proc = await start_sim(app.udp.port, tmp_path / "sim", seed, t0, 30, flag, "--board-step", "none")
            try:
                for _ in range(200):
                    if app.calibration_summary()["source"] == source and app.engine.calibration.device_ids == gt.device_ids:
                        break
                    await asyncio.sleep(0.1)
            finally:
                out = await stop_proc(proc)
            assert app.calibration_summary()["source"] == source and app.engine.calibration.device_ids == gt.device_ids, out
            if flag == "--install-gt":
                assert "ground-truth calibration installed on the hub (not saved)" in out
                assert cfg.calibration_path.read_bytes() == before
                assert not (cfg.calibration_path.parent / "calibration_backups").exists()
                assert (await app.calibration_action("revert"))["calibrated"]
                assert app.engine.calibration.device_ids == own.device_ids
            else:
                assert "and saved as its calibration.json" in out
                assert Calibration.load(cfg.calibration_path).device_ids == gt.device_ids
                assert [f["kind"] for f in app.calibration_files()] == ["current", "backup"]
    finally:
        await app.stop()


# ============================================================================================ 4 floor from feet + refine
async def test_floor_from_feet_and_keypoint_refinement(tmp_path: Path) -> None:
    """Tracking-based calibration steps: the floor plane from walking (SPEC 9 step 3, alternative)
    and the bundle adjustment from body keypoints (step 4), on the ground-truth calibration with a
    perturbed camera."""
    import copy

    from kifive_hub.calibration.geometry import make_T

    seed = 6
    t0 = now_ns()
    truth = Simulator(SimConfig(phones=3, seed=seed, t0_ns=t0))
    gt = truth.ground_truth()
    cfg = hub_config(tmp_path, mode="track")
    start = copy.deepcopy(gt)
    cam = start.cameras[2]                                  # camera C off by 1.5 deg / 4 cm
    from kifive_hub.calibration.geometry import to_T

    dT = to_T(np.radians([0.8, -1.0, 0.6]), [0.03, -0.02, 0.02])
    T = dT @ make_T(cam.R, cam.t)
    cam.R, cam.t = T[:3, :3], T[:3, 3]
    start.save(cfg.calibration_path)
    app = HubApp(cfg, persist_settings=False)
    await app.start()
    proc = await start_sim(app.udp.port, tmp_path, seed, t0, 40)
    try:
        await asyncio.sleep(3.0)
        before = rot_angle_deg(app.engine.calibration.by_device(cam.device_id).R, gt.by_device(cam.device_id).R)
        r = await app.calibration_action("refine", {"duration_s": 8.0})
        assert r["ok"], r
        after_cal = app.engine.calibration
        c_after = after_cal.by_device(cam.device_id)
        rot_after = rot_angle_deg(c_after.R, gt.by_device(cam.device_id).R)
        cen_after = float(np.linalg.norm(c_after.center_w - gt.by_device(cam.device_id).center_w))
        print(f"\n[refine] camera C rotation error {before:.2f} -> {rot_after:.2f} deg, centre error "
              f"{np.linalg.norm(cam.center_w - gt.by_device(cam.device_id).center_w) * 100:.1f} -> {cen_after * 100:.1f} cm")
        assert rot_after < 0.5 * before and cen_after < 0.03
        r = await app.calibration_action("feet", {"duration_s": 6.0})
        assert r["ok"], r
        world = app.engine.calibration.world
        assert world["method"] == "feet"
        for g in gt.cameras:
            c = app.engine.calibration.by_device(g.device_id)
            print(f"[feet] {g.name}: camera height {c.center_w[2]:.3f} m (truth {g.center_w[2]:.3f} m)")
            assert abs(c.center_w[2] - g.center_w[2]) < 0.03
        st = app.state()
        assert st["wizard"]["capture"]["finished"] and st["calibration"]["source"] == "wizard"
    finally:
        await stop_proc(proc)
        await app.stop()
