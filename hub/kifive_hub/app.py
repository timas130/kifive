"""The hub application: one asyncio loop wiring phones, fusion, calibration, outputs and the dashboard.

:class:`HubApp` owns

* the UDP endpoint (:class:`~kifive_hub.net.udp.UdpHub`: phone registry, CONFIG / COMMAND, ping
  scheduler, FRAME intake) and the discovery beacon;
* the :class:`~kifive_hub.engine.FusionEngine`, stepped by the **fusion tick** at
  ``engine.output_fps`` on an absolute schedule (no drift; when the loop falls behind by more than
  two periods the schedule is re-anchored instead of bursting);
* the outputs (:class:`~kifive_hub.outputs.LiveLinkOutput`, optional
  :class:`~kifive_hub.outputs.VmcOutput`), sent from the tick;
* the :class:`~kifive_hub.calibration.session.CalibrationSession` (JPEG uploads -> detection in a
  thread pool; the wizard's compute steps run in a separate CPU executor so the loop keeps
  ticking). Every successful compute step is applied to the engine immediately ("live" result);
  *save* writes ``calibration.json``;
* the HTTP / WebSocket server (:mod:`kifive_hub.net.http`): status JSON at ``web.status_hz``, pose
  JSON at ``web.pose_hz``, commands from the dashboard (:meth:`HubApp.command`);
* the recorder (:mod:`kifive_hub.recorder`) tapping every incoming datagram;
* collectors for "floor from feet" and the keypoint refinement of the calibration.

:meth:`HubApp.run` starts everything and runs until SIGINT / SIGTERM (or ``stop_event``), then
shuts down in reverse order.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import signal
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from . import models as M
from . import skeleton as S
from .calibration.session import CalibrationSession
from .calibration.store import Calibration
from .config import (
    PHONE_MODES,
    DashboardSettings,
    HubConfig,
    config_to_dict,
    hub_identity,
)
from .engine import FusionEngine, PoseResult
from .layouts import get_layout
from .net.udp import (
    BeaconSender,
    Phone,
    UdpHub,
    beacon_payload,
    local_ip_toward,
    normalize_device_id,
)
from .outputs.livelink import LiveLinkOutput
from .outputs.vmc import VmcOutput
from .recorder import (
    ENGINE_EVENTS,
    RecordingWriter,
    default_recording_name,
    list_recordings,
)

__all__ = ["PHONE_COMMANDS", "HubApp", "jsonable"]

log = logging.getLogger(__name__)

#: COMMANDs a phone understands (SPEC 4.4).
PHONE_COMMANDS = ("identify", "lock_focus", "unlock_focus", "lock_exposure", "unlock_exposure", "reload_model",
                  "set_name", "snapshot")
UPLOAD_KINDS = ("calib", "preview", "snapshot")


def jsonable(v: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats by ``None`` (strict JSON)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, Path):
        return str(v)
    return v


def _pct(values: Any, qs: tuple[float, ...]) -> list[float | None]:
    a = np.fromiter(values, dtype=np.float64)
    if a.size == 0:
        return [None] * len(qs)
    return [round(float(x), 3) for x in np.percentile(a, qs)]


@dataclass
class Preview:
    """Latest JPEG of one phone for the dashboard (preview, calibration or snapshot upload)."""

    jpeg: bytes
    kind: str
    seq: int
    t_recv_ns: int
    capture_ts_ns: int
    t_hub_ns: int | None
    image_size: tuple[int, int] | None
    kpts: list | None              # keypoints of the FRAME captured with this image: [[x, y, c], ...]
    effective_ts_ns: int | None = None   # phone clock, middle of exposure (to find that FRAME)
    match_tries: int = 0

    def meta(self) -> dict:
        return {"seq": self.seq, "kind": self.kind, "t_hub_ns": self.t_hub_ns, "bytes": len(self.jpeg),
                "image_size": None if self.image_size is None else list(self.image_size), "kpts": self.kpts}


class _Collector:
    """Collects data from the fusion tick for a fixed time (floor from feet, keypoint refinement)."""

    def __init__(self, kind: str, duration_s: float, now_ns: int) -> None:
        self.kind = kind
        self.duration_ns = int(duration_s * 1e9)
        self.t0 = now_ns
        self.items: list = []
        self.device_ids: list[str] = []
        self.ticks = 0
        self.done: asyncio.Event = asyncio.Event()
        self.result: dict | None = None

    def progress(self, now_ns: int) -> float:
        return float(min(1.0, (now_ns - self.t0) / max(self.duration_ns, 1)))

    def status(self, now_ns: int) -> dict:
        return {"kind": self.kind, "progress": round(self.progress(now_ns), 3), "samples": len(self.items),
                "finished": self.done.is_set(), "result": self.result}


class HubApp:
    """See module docstring."""

    def __init__(self, cfg: HubConfig, *, calibration: Calibration | None = None, load_calibration: bool = True,
                 persist_settings: bool = True) -> None:
        self.cfg = cfg
        self.data_dir = Path(cfg.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.hub_id, self.hub_name = hub_identity(cfg)
        self.persist_settings = bool(persist_settings)
        self.settings = DashboardSettings.load(cfg.dashboard_settings_path) if persist_settings else DashboardSettings()
        self.settings.apply_to(cfg)
        self.layout = get_layout(cfg.hub.layout_id)
        self.started_ns = time.monotonic_ns()
        self.mode = cfg.phones.mode
        self.phone_modes: dict[str, str] = {}
        self.phone_overrides: dict[str, dict] = copy.deepcopy(cfg.phones.overrides)

        # calibration
        self.calibration_error: str | None = None
        if calibration is None and load_calibration:
            calibration = self._load_calibration_file()
        self.calibration: Calibration | None = calibration
        self.calibration_source = "file" if calibration is not None else None
        self.calibration_saved_path: str | None = (str(cfg.calibration_path)
                                                   if calibration is not None and cfg.calibration_path.is_file() else None)

        # engine
        self.engine = FusionEngine(cfg.engine, calibration, layout_id=cfg.hub.layout_id)
        self._base_min_cutoff = self.engine.filter.min_cutoff.copy()
        self._base_beta = self.engine.filter.beta.copy()
        self._base_delay = (self.engine.buffers.delay.min_ns, self.engine.buffers.delay.max_ns)
        self._apply_engine_settings()
        km = S.keypoint_model(self.layout)
        self._kp_bone = np.asarray(km.bone)

        # calibration wizard
        self._cpu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kf-cpu")
        self._calib_lock = asyncio.Lock()
        self.calib_busy: str | None = None
        self.calib = self._new_session(calibration)

        # network
        self.udp = UdpHub(cfg.network, config_for=self.phone_config, on_frame=self._on_frame,
                          on_datagram=self._on_datagram, on_event=self._on_phone_event)
        self.beacon: BeaconSender | None = None
        self.http_port: int = int(cfg.network.http_port)
        self._runner: Any = None
        self.ws_clients: set = set()
        self._ws_busy: set[int] = set()

        # outputs
        self.livelink: LiveLinkOutput | None = None
        self.vmc: VmcOutput | None = None
        self._make_outputs()

        # recording, previews, collectors
        self.recorder: RecordingWriter | None = None
        self.previews: dict[str, Preview] = {}
        self._preview_seq = 0
        self.collector: _Collector | None = None
        self.last_collector: dict | None = None

        # tick state / stats
        self.latest_pose: PoseResult | None = None
        self.pose_seq = 0
        self.ticks = 0
        self.poses = 0
        self._tick_times: deque[int] = deque(maxlen=240)
        self.step_ms: deque[float] = deque(maxlen=600)
        self.latency_ms: deque[float] = deque(maxlen=600)
        self.tick_late_ms: deque[float] = deque(maxlen=600)
        self.output_errors = 0
        self._tasks: list[asyncio.Task] = []
        self._stopping = False
        self.stop_event: asyncio.Event | None = None

    # ================================================================== setup helpers
    def _load_calibration_file(self) -> Calibration | None:
        p = self.cfg.calibration_path
        if not p.is_file():
            return None
        try:
            calib = Calibration.load(p)
            log.info("calibration loaded from %s (%d cameras, world %s)", p, len(calib.cameras),
                     calib.world.get("method"))
            return calib
        except (OSError, ValueError) as e:
            self.calibration_error = f"{p}: {e}"
            log.error("could not load calibration %s: %s", p, e)
            return None

    def _new_session(self, initial: Calibration | None) -> CalibrationSession:
        c = self.cfg.calibration
        record_dir = None
        if c.record_frames:
            record_dir = self.cfg.calib_frames_dir / time.strftime("%Y%m%d-%H%M%S")
        return CalibrationSession(c.board, self.data_dir, initial=initial, record_dir=record_dir,
                                  group_tolerance_ns=int(c.group_tolerance_ms * 1e6), target_views=c.target_views,
                                  min_views=c.min_views, floor_origin=c.floor_origin,
                                  board_thickness_m=c.board_thickness_m,
                                  provisional_camera_height_m=c.camera0_height_m)

    def _make_outputs(self) -> None:
        ll = self.cfg.outputs.livelink
        if self.livelink is not None:
            self.livelink.close()
            self.livelink = None
        if ll.enabled:
            self.livelink = LiveLinkOutput(ll.host, ll.port, ll.subject, ll.face_subject or None)
        vm = self.cfg.outputs.vmc
        if self.vmc is not None:
            self.vmc.close()
            self.vmc = None
        if vm.enabled:
            self.vmc = VmcOutput(vm.host, vm.port, vrm0=vm.vrm0, perfect_sync=vm.perfect_sync,
                                 send_upper_chest=vm.send_upper_chest)

    def _apply_engine_settings(self) -> None:
        s = self.settings
        st = float(np.clip(s.filter_strength, 0.1, 10.0))
        self.engine.filter.min_cutoff[:] = self._base_min_cutoff / st
        self.engine.filter.beta[:] = self._base_beta / st
        d = self.engine.buffers.delay
        if s.delay_ms is None:
            d.min_ns, d.max_ns = self._base_delay
        else:
            v = float(np.clip(s.delay_ms, 0.0, 1000.0)) * 1e6
            d.min_ns = d.max_ns = v
        mode = s.proportions_mode or self.cfg.engine.proportions_mode
        if mode in ("standard", "actor"):
            self.engine.cfg.proportions_mode = mode
            self.engine.solver.cfg.proportions_mode = mode

    def _save_settings(self) -> None:
        if not self.persist_settings:
            return
        try:
            self.settings.save(self.cfg.dashboard_settings_path)
        except OSError as e:
            log.warning("could not save dashboard settings: %s", e)

    # ================================================================== lifecycle
    async def start(self) -> None:
        """Bind the sockets and start the background tasks."""
        from .net.http import start_http

        self.stop_event = asyncio.Event()
        await self.udp.start()
        self._runner, self.http_port = await start_http(self, self.cfg.network.bind, self.cfg.network.http_port)
        n = self.cfg.network
        if n.beacon:
            self.beacon = BeaconSender(n.beacon_port, n.beacon_interval_s,
                                       lambda: beacon_payload(self.hub_id, self.hub_name, self.udp.port or 0, self.http_port),
                                       n.beacon_targets)
            self._tasks.append(asyncio.create_task(self.beacon.run(), name="kf-beacon"))
        self._tasks += [
            asyncio.create_task(self._tick_loop(), name="kf-tick"),
            asyncio.create_task(self._status_loop(), name="kf-ws-status"),
            asyncio.create_task(self._pose_loop(), name="kf-ws-pose"),
            asyncio.create_task(self._housekeeping_loop(), name="kf-housekeeping"),
        ]
        host = n.advertise_host or local_ip_toward("192.0.2.1")
        log.info("kifive hub %s (%s) ready: dashboard http://%s:%d/  UDP %d  mode %s  calibration %s",
                 self.hub_name, self.hub_id, host, self.http_port, self.udp.port, self.mode,
                 "loaded" if self.calibration is not None else "none")

    async def stop(self) -> None:
        """Graceful shutdown (idempotent)."""
        if self._stopping:
            return
        self._stopping = True
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        for ws in list(self.ws_clients):
            try:
                await ws.close()
            except Exception:
                pass
        self.ws_clients.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await self.udp.stop()
        if self.beacon is not None:
            self.beacon.close()
        self.stop_recording()
        for out in (self.livelink, self.vmc):
            if out is not None:
                out.close()
        self.calib.close()
        self._cpu.shutdown(wait=False, cancel_futures=True)
        log.info("hub stopped")

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Start, run until SIGINT / SIGTERM (or ``stop_event``), stop."""
        await self.start()
        ev = stop_event or self.stop_event
        loop = asyncio.get_running_loop()
        installed = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, ev.set)
                installed.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):   # Windows / non-main thread
                pass
        try:
            await ev.wait()
        finally:
            for sig in installed:
                loop.remove_signal_handler(sig)
            log.info("shutting down ...")
            await self.stop()

    # ================================================================== phones
    def phone_config(self, ph: Phone) -> dict:
        """CONFIG body for one phone (SPEC 4.4)."""
        p = self.cfg.phones
        o = self.phone_overrides.get(ph.device_id, {})
        host = self.cfg.network.advertise_host or (local_ip_toward(ph.addr[0]) if ph.addr else "127.0.0.1")
        return {
            "hub_id": self.hub_id,
            "hub_name": self.hub_name,
            "http_base": f"http://{host}:{self.http_port}",
            "mode": self.phone_modes.get(ph.device_id, self.mode),
            "camera": {"width": int(o.get("width", p.width)), "height": int(o.get("height", p.height)),
                       "fps": int(o.get("fps", p.fps))},
            "model_id": str(o.get("model_id", p.model_id)),
            "calib_interval_ms": int(o.get("calib_interval_ms", p.calib_interval_ms)),
            "preview_interval_ms": int(o.get("preview_interval_ms", p.preview_interval_ms)),
            "preview_max_width": int(o.get("preview_max_width", p.preview_max_width)),
            "jpeg_quality": int(o.get("jpeg_quality", p.jpeg_quality)),
        }

    def _on_phone_event(self, kind: str, ph: Phone) -> None:
        if kind == "new":
            name = self.settings.phone_names.get(ph.device_id) or self.phone_overrides.get(ph.device_id, {}).get("name")
            if name:
                ph.name_override = str(name)

    def _on_frame(self, ph: Phone, pkt: Any, t_cap: int, t_recv: int) -> None:
        self.engine.on_frame(pkt, t_cap, t_recv)

    def _on_datagram(self, data: bytes, t_ns: int) -> None:
        rec = self.recorder
        if rec is not None:
            rec.udp(data, t_ns)

    # ================================================================== uploads
    def handle_upload(self, device_id: str, headers: Any, body: bytes) -> tuple[int, str]:
        """``POST /api/phones/{device_id}/frame`` (SPEC 5). Returns ``(http_status, message)``."""
        did = normalize_device_id(device_id)
        if did is None:
            return 400, "bad device id"
        kind = (headers.get("X-KF-Kind") or "preview").strip().lower()
        if kind not in UPLOAD_KINDS:
            return 400, f"unknown X-KF-Kind {kind!r}"
        if len(body) < 4 or body[:2] != b"\xff\xd8":
            return 400, "body is not a JPEG"
        try:
            ts = int(headers.get("X-KF-Timestamp") or 0)
            exp = int(headers.get("X-KF-Exposure") or 0)
            skew = int(headers.get("X-KF-Skew") or 0)
            int(headers.get("X-KF-Seq") or 0)
        except ValueError:
            return 400, "bad X-KF-* header"
        now = time.monotonic_ns()
        ph = self.udp.phones.get(did)
        eff = ts + exp // 2 + skew // 2
        t_hub: int | None = None
        if ph is not None and ph.clock.ready and ts:
            t_hub = ph.clock.phone_to_hub(eff)
        if kind in ("calib", "snapshot"):
            if kind == "calib" and t_hub is None:
                # calibration frames need a capture time on the hub clock for synchronisation
                return 409, "phone clock not synchronised yet (send HELLO and answer SYNC_PING first)"
            self.calib.add_frame(did, t_hub if t_hub is not None else now, body,
                                 image_size=None if ph is None else ph.camera_size(),
                                 intrinsics_hint=None if ph is None else ph.intrinsics_hint(),
                                 name=None if ph is None else ph.name,
                                 distortion_hint=None if ph is None else ph.distortion_hint())
        if kind == "snapshot":
            self._save_snapshot(did, body)
        self._preview_seq += 1
        pv = Preview(jpeg=bytes(body), kind=kind, seq=self._preview_seq, t_recv_ns=now, capture_ts_ns=ts,
                     t_hub_ns=t_hub, image_size=None if ph is None else ph.camera_size(), kpts=None,
                     effective_ts_ns=eff if ts else None)
        self._match_preview(ph, pv)
        self.previews[did] = pv
        return 204, ""

    @staticmethod
    def _match_preview(ph: Phone | None, pv: Preview) -> None:
        """Attach the keypoints of the FRAME captured together with a preview image. The FRAME may
        arrive after the JPEG (inference is slower than JPEG encoding), so this is retried (up to 40
        times) whenever the dashboard status is built."""
        if ph is None or pv.kpts is not None or pv.effective_ts_ns is None or pv.match_tries > 40:
            return
        pv.match_tries += 1
        pkt = ph.frame_near(pv.effective_ts_ns, tol_ns=35_000_000)
        if pkt is not None and pkt.has_person:
            k = np.asarray(pkt.kpts, dtype=np.float64)
            pv.kpts = np.column_stack((np.round(k[:, :2], 1), np.round(k[:, 2], 2))).tolist()

    def _save_snapshot(self, did: str, jpeg: bytes) -> None:
        d = self.cfg.snapshots_dir / did
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{time.monotonic_ns() % 1_000_000_000:09d}.jpg"

        def write() -> None:
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(jpeg)

        try:
            asyncio.get_running_loop().run_in_executor(self._cpu, write)
        except RuntimeError:
            write()

    # ================================================================== fusion tick
    async def _tick_loop(self) -> None:
        period = int(round(1e9 / float(self.cfg.engine.output_fps)))
        next_t = time.monotonic_ns()
        while True:
            next_t += period
            delay = next_t - time.monotonic_ns()
            if delay > 0:
                await asyncio.sleep(delay / 1e9)
            elif delay < -2 * period:                       # fell behind (GC pause, suspended VM): re-anchor
                next_t = time.monotonic_ns()
            now = time.monotonic_ns()
            self.tick_late_ms.append((now - next_t) / 1e6)
            try:
                self.tick(now)
            except Exception:
                log.exception("fusion tick failed")

    def tick(self, now_ns: int) -> PoseResult | None:
        """One fusion step at hub time ``now_ns``: engine -> outputs -> collectors."""
        self.ticks += 1
        self._tick_times.append(now_ns)
        res = self.engine.step(now_ns)
        if res is None:
            return None
        self.poses += 1
        self.latest_pose = res
        self.pose_seq += 1
        self.step_ms.append(res.compute_ms)
        for out in (self.livelink, self.vmc):
            if out is None:
                continue
            try:
                out.send(res)
            except Exception:
                self.output_errors += 1
                log.exception("output failed")
        self.latency_ms.append((time.monotonic_ns() - res.timestamp_ns) / 1e6)
        if self.collector is not None and not self.collector.done.is_set():
            self._collect(res, now_ns)
        return res

    # ================================================================== collectors
    def _collect(self, res: PoseResult, now_ns: int) -> None:
        c = self.collector
        c.ticks += 1
        if c.kind == "feet":
            names = ("left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe")
            idx = [i for i in (self.layout.idx(n) for n in names) if i is not None]
            v = res.valid if res.valid is not None else np.isfinite(res.joints_w).all(axis=1)
            for i in idx:
                if v[i] and res.joint_conf[i] > 0.3:
                    c.items.append(res.joints_w[i].copy())
        elif c.kind == "refine":
            if c.ticks % max(1, int(round(self.cfg.engine.output_fps / 10.0))) == 0:      # ~10 Hz
                calib = self.engine.calibration
                if calib is None or calib.device_ids != c.device_ids:
                    c.result = {"ok": False, "error": "the calibration changed while recording"}
                    c.done.set()
                    return
                K = self.layout.num_kpts
                frame = np.full((len(c.device_ids), K, 3), np.nan)
                for ci, did in enumerate(c.device_ids):
                    kp, _info = self.engine.buffers.sample(did, res.timestamp_ns)
                    if kp is not None:
                        frame[ci] = kp
                c.items.append(frame)
        if now_ns - c.t0 >= c.duration_ns:
            c.done.set()

    async def _run_collector(self, kind: str, duration_s: float) -> dict:
        if self.collector is not None and not self.collector.done.is_set():
            return {"ok": False, "error": f"already recording ({self.collector.kind})"}
        if self.engine.calibration is None:
            return {"ok": False, "error": "no calibration in use"}
        c = _Collector(kind, duration_s, time.monotonic_ns())
        if kind == "refine":
            c.device_ids = list(self.engine.calibration.device_ids)
        self.collector = c
        try:
            await asyncio.wait_for(c.done.wait(), timeout=duration_s + 30.0)
        except TimeoutError:
            c.result = {"ok": False, "error": "timed out"}
        if c.result is not None:                     # aborted
            self.last_collector = c.status(time.monotonic_ns())
            self.collector = None
            return c.result
        loop = asyncio.get_running_loop()
        try:
            if kind == "feet":
                if len(c.items) < 30:
                    res = {"ok": False, "error": f"only {len(c.items)} foot points: walk around the volume in track mode"}
                else:
                    pts = np.asarray(c.items)
                    res = await loop.run_in_executor(self._cpu, lambda: self.calib.set_floor_from_points(pts, 0.02))
            else:
                if len(c.items) < 10:
                    res = {"ok": False, "error": "not enough tracked frames: track the actor for the whole recording"}
                else:
                    kp = np.stack(c.items, axis=1)                         # (C, F, K, 3)
                    body = [i for i in self.layout.body_indices]
                    res = await loop.run_in_executor(
                        self._cpu, lambda: self.calib.refine_from_keypoints(kp, joint_indices=body))
        except Exception as e:
            log.exception("%s computation failed", kind)
            res = {"ok": False, "error": str(e)}
        if res.get("ok"):
            self._apply_calibration(self.calib.result(), "wizard")
        c.result = jsonable(res)
        self.last_collector = c.status(time.monotonic_ns())
        self.collector = None
        return c.result

    # ================================================================== calibration
    def _apply_calibration(self, calib: Calibration | None, source: str) -> None:
        self.engine.set_calibration(calib)
        self.calibration = calib
        self.calibration_source = source if calib is not None else None
        if self.recorder is not None:
            self.recorder.calibration(calib, time.monotonic_ns())
        log.info("calibration in use: %s (%s)", "none" if calib is None else f"{len(calib.cameras)} cameras", source)

    async def calibration_action(self, action: str, args: dict | None = None) -> dict:
        """Wizard actions (``/api/calibration/{action}`` and the ``calibration`` command)."""
        args = args or {}
        loop = asyncio.get_running_loop()
        if action == "step":
            step = str(args.get("step", ""))
            try:
                self.calib.set_step(step)
            except ValueError as e:
                return {"ok": False, "error": str(e)}
            if step != "idle" and args.get("set_mode", True) and self.mode != "calibrate":
                self.set_mode("calibrate")
            return {"ok": True, "step": step}
        if action in ("feet", "floor_feet"):
            dur = float(args.get("duration_s", self.cfg.calibration.feet_capture_s))
            return await self._run_collector("feet", dur)
        if action == "refine":
            dur = float(args.get("duration_s", self.cfg.calibration.refine_capture_s))
            return await self._run_collector("refine", dur)
        if action == "cancel_capture":
            if self.collector is not None:
                self.collector.result = {"ok": False, "error": "cancelled"}
                self.collector.done.set()
            return {"ok": True}
        if action == "load":
            # install a calibration document (e.g. the simulator's ground truth, or a file picked in
            # the dashboard); with "save": true it also replaces calibration.json (with a backup)
            try:
                calib = Calibration.from_json(args.get("calibration"))
            except (ValueError, TypeError, KeyError) as e:
                return {"ok": False, "error": f"invalid calibration: {e}"}
            if not calib.cameras:
                return {"ok": False, "error": "the calibration has no cameras"}
            self.calib.close()
            self.calib = self._new_session(calib)
            if args.get("save"):
                path = await loop.run_in_executor(self._cpu, lambda: self.calib.save(self.cfg.calibration_path))
                self.calibration_saved_path = str(path)
            self._apply_calibration(calib, "file" if args.get("save") else "uploaded")
            return {"ok": True, "cameras": calib.device_ids, "saved": bool(args.get("save"))}
        if action == "apply":
            calib = self.calib.result()
            if calib is None:
                return {"ok": False, "error": "no calibration computed"}
            self._apply_calibration(calib, "wizard")
            return {"ok": True}
        if action == "revert":
            calib = self._load_calibration_file()
            self.calib.close()
            self.calib = self._new_session(calib)
            self._apply_calibration(calib, "file")
            return {"ok": True, "calibrated": calib is not None}
        if action == "reset":
            self.calib.reset(args.get("step"))
            if args.get("step") in (None, "extrinsics"):
                self._apply_calibration(self.calib.result(), "file" if self.calib.result() is not None else "none")
            return {"ok": True}
        if action not in ("intrinsics", "extrinsics", "floor", "floor_board", "save"):
            return {"ok": False, "error": f"unknown calibration action {action!r}"}
        if self._calib_lock.locked():
            return {"ok": False, "error": f"busy ({self.calib_busy})"}
        async with self._calib_lock:
            self.calib_busy = action
            try:
                if action == "intrinsics":
                    did = args.get("device_id")
                    res = await loop.run_in_executor(self._cpu, lambda: self.calib.compute_intrinsics(did))
                elif action == "extrinsics":
                    ref = args.get("ref_device")
                    ri = bool(args.get("refine_intrinsics", False))
                    res = await loop.run_in_executor(
                        self._cpu, lambda: self.calib.compute_extrinsics(ref_device=ref, refine_intrinsics=ri))
                    if res.get("ok"):
                        self._apply_calibration(self.calib.result(), "wizard")
                elif action in ("floor", "floor_board"):
                    res = await loop.run_in_executor(self._cpu, self.calib.set_floor_from_board)
                    if res.get("ok"):
                        self._apply_calibration(self.calib.result(), "wizard")
                else:                                            # save
                    calib = self.calib.result()
                    if calib is None:
                        return {"ok": False, "error": "nothing to save: compute the extrinsics first"}
                    path = await loop.run_in_executor(self._cpu, lambda: self.calib.save(self.cfg.calibration_path))
                    saved = Calibration.load(path)
                    self.calibration_saved_path = str(path)
                    self._apply_calibration(saved, "file")
                    res = {"ok": True, "path": str(path), "cameras": saved.device_ids, "world": saved.world}
            except Exception as e:
                log.exception("calibration %s failed", action)
                res = {"ok": False, "error": str(e)}
            finally:
                self.calib_busy = None
        return jsonable(res)

    def calibration_summary(self) -> dict:
        """Calibration in use (cameras for the 3D view frusta)."""
        calib = self.calibration
        out: dict[str, Any] = {"calibrated": calib is not None, "source": self.calibration_source,
                               "path": str(self.cfg.calibration_path), "saved_path": self.calibration_saved_path,
                               "error": self.calibration_error}
        if calib is None:
            return out
        cams = []
        for c in calib.cameras:
            cams.append({"device_id": c.device_id, "name": c.name, "image_size": list(c.image_size),
                         "K": c.K.round(3).tolist(), "R": c.R.round(6).tolist(), "t": c.t.round(5).tolist(),
                         "center": c.center_w.round(4).tolist(), "intrinsics_rms_px": round(c.intrinsics_rms_px, 3),
                         "extrinsics_rms_px": round(c.extrinsics_rms_px, 3)})
        out.update({"created": calib.created, "world": dict(calib.world), "board": calib.board.to_json(), "cameras": cams})
        return out

    # ================================================================== recording
    def start_recording(self, name: str | None = None) -> dict:
        if self.recorder is not None:
            return {"ok": False, "error": "already recording", "recording": self.recorder.stats()}
        fname = name or default_recording_name()
        if not fname.endswith(".kfrec"):
            fname += ".kfrec"
        if "/" in fname or "\\" in fname or fname.startswith("."):
            return {"ok": False, "error": "invalid file name"}
        path = self.cfg.recordings_dir / fname
        header = {"hub_id": self.hub_id, "hub_name": self.hub_name, "layout_id": self.layout.id,
                  "engine": self.cfg.engine.to_dict(), "output_fps": self.cfg.engine.output_fps,
                  "phones": {d: p.name for d, p in self.udp.phones.items()}}
        try:
            self.recorder = RecordingWriter(path, header, self.engine.calibration)
        except (OSError, FileExistsError) as e:
            return {"ok": False, "error": str(e)}
        log.info("recording to %s", path)
        return {"ok": True, "recording": self.recorder.stats()}

    def stop_recording(self) -> dict:
        rec = self.recorder
        if rec is None:
            return {"ok": False, "error": "not recording"}
        self.recorder = None
        rec.close()
        log.info("recording stopped: %s (%d datagrams, %.1f s)", rec.path, rec.datagrams,
                 (rec.t_last_ns - rec.t_start_ns) / 1e9)
        return {"ok": True, "recording": rec.stats()}

    # ================================================================== commands
    def set_mode(self, mode: str, device_id: str | None = None) -> dict:
        if mode not in PHONE_MODES:
            return {"ok": False, "error": f"mode must be one of {', '.join(PHONE_MODES)}"}
        if device_id:
            did = normalize_device_id(device_id)
            ph = self.udp.phones.get(did) if did else None
            if ph is None:
                return {"ok": False, "error": "unknown phone"}
            self.phone_modes[did] = mode
            self.udp.send_config(ph)
            return {"ok": True, "device_id": did, "mode": mode}
        self.mode = mode
        self.phone_modes.clear()
        n = self.udp.send_config_all()
        log.info("mode -> %s (%d phones)", mode, n)
        return {"ok": True, "mode": mode, "phones": n}

    async def command(self, msg: dict) -> dict:
        """Execute a dashboard / API command (``{"cmd": ..., ...}``). Always returns a JSON dict."""
        cmd = msg.get("cmd")
        try:
            return jsonable(await self._command(str(cmd), msg))
        except Exception as e:
            log.exception("command %r failed", cmd)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    async def _command(self, cmd: str, m: dict) -> dict:
        now = time.monotonic_ns()
        if cmd == "set_mode":
            return self.set_mode(str(m.get("mode")), m.get("device_id"))
        if cmd == "phone":
            did = normalize_device_id(m.get("device_id"))
            action = str(m.get("action", ""))
            if did is None or did not in self.udp.phones:
                return {"ok": False, "error": "unknown phone"}
            if action not in PHONE_COMMANDS:
                return {"ok": False, "error": f"unknown phone action {action!r}"}
            body: dict[str, Any] = {"cmd": action}
            if action == "set_name":
                name = str(m.get("name", "")).strip()
                if not name:
                    return {"ok": False, "error": "empty name"}
                body["name"] = name
                self.settings.phone_names[did] = name
                self.udp.phones[did].name_override = name
                self._save_settings()
            ok = self.udp.send_command(did, body)
            return {"ok": ok}
        if cmd == "set_phone_config":
            did = normalize_device_id(m.get("device_id"))
            if did is None or did not in self.udp.phones:
                return {"ok": False, "error": "unknown phone"}
            o = self.phone_overrides.setdefault(did, {})
            for k in ("model_id", "width", "height", "fps", "preview_interval_ms", "calib_interval_ms"):
                if m.get(k) is not None:
                    o[k] = m[k]
            self.udp.send_config(self.udp.phones[did])
            return {"ok": True, "overrides": o}
        if cmd == "forget_phone":
            did = normalize_device_id(m.get("device_id"))
            return {"ok": bool(did) and self.udp.forget(did)}
        if cmd == "set_output":
            return self._set_output(m)
        if cmd == "set_delay":
            v = m.get("ms")
            self.settings.delay_ms = None if v is None or v == "auto" else float(v)
            self._apply_engine_settings()
            self._save_settings()
            return {"ok": True, "delay_ms": self.settings.delay_ms}
        if cmd == "set_filter":
            self.settings.filter_strength = float(np.clip(float(m.get("strength", 1.0)), 0.1, 10.0))
            self._apply_engine_settings()
            self._save_settings()
            return {"ok": True, "strength": self.settings.filter_strength}
        if cmd == "set_proportions_mode":
            mode = str(m.get("mode"))
            if mode not in ("standard", "actor"):
                return {"ok": False, "error": "mode must be standard or actor"}
            self.settings.proportions_mode = mode
            self._apply_engine_settings()
            self._save_settings()
            return {"ok": True, "mode": mode}
        if cmd in ENGINE_EVENTS:
            if cmd == "capture_proportions":
                self.engine.capture_proportions()
            elif cmd == "neutral_face":
                self.engine.reset_face_neutral()
            else:
                self.engine.reset()
            if self.recorder is not None:
                self.recorder.event(cmd, now)
            return {"ok": True}
        if cmd == "record_start":
            return self.start_recording(m.get("name"))
        if cmd == "record_stop":
            return self.stop_recording()
        if cmd == "calibration":
            return await self.calibration_action(str(m.get("action", "")), m)
        if cmd == "state":
            return {"ok": True, "state": self.state()}
        return {"ok": False, "error": f"unknown command {cmd!r}"}

    def _set_output(self, m: dict) -> dict:
        which = m.get("output")
        if which == "livelink":
            c = self.cfg.outputs.livelink
            keys = ("enabled", "host", "port", "subject", "face_subject")
            store = self.settings.livelink
        elif which == "vmc":
            c = self.cfg.outputs.vmc
            keys = ("enabled", "host", "port", "vrm0", "perfect_sync", "send_upper_chest")
            store = self.settings.vmc
        else:
            return {"ok": False, "error": "output must be livelink or vmc"}
        for k in keys:
            if k not in m or m[k] is None:
                continue
            cur = getattr(c, k)
            v = m[k]
            if isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int):
                v = int(v)
                if not 0 < v < 65536:
                    return {"ok": False, "error": "port out of range"}
            else:
                v = str(v).strip()
                if k in ("host", "subject") and not v:
                    return {"ok": False, "error": f"{k} must not be empty"}
            setattr(c, k, v)
            store[k] = v
        self._make_outputs()
        self._save_settings()
        return {"ok": True, which: config_to_dict(c)}

    # ================================================================== state for the dashboard
    def _phone_json(self, ph: Phone, now: int) -> dict:
        d = ph.to_json(now)
        cam = self.calibration.by_device(ph.device_id) if self.calibration is not None else None
        size = ph.camera_size()
        if cam is None:
            d["calibration"] = "missing"
        elif size is not None and not cam.matches_image_size(*size):
            d["calibration"] = "size_mismatch"
        else:
            d["calibration"] = "ok"
        pv = self.previews.get(ph.device_id)
        if pv is not None:
            self._match_preview(ph, pv)
        d["preview"] = None if pv is None else pv.meta()
        if pv is not None and pv.kind in ("calib", "snapshot"):
            ov = self.calib.overlay(ph.device_id)
            if ov.get("t_hub_ns") is not None and pv.t_hub_ns is not None and abs(ov["t_hub_ns"] - pv.t_hub_ns) < 1_000_000:
                d["preview"]["corners"] = ov.get("corners")
        d["mode_override"] = self.phone_modes.get(ph.device_id)
        return d

    def engine_state(self) -> dict:
        now = time.monotonic_ns()
        ticks = [t for t in self._tick_times if now - t <= 2e9]
        tick_hz = (len(ticks) - 1) / ((ticks[-1] - ticks[0]) / 1e9) if len(ticks) > 2 and ticks[-1] > ticks[0] else 0.0
        st = self.engine.stats()
        st.pop("swapped", None)
        p_step = _pct(self.step_ms, (50.0, 95.0))
        p_lat = _pct(self.latency_ms, (50.0, 95.0))
        p_late = _pct(self.tick_late_ms, (50.0, 99.0))
        res = self.latest_pose
        return {**st, "tick_hz": round(tick_hz, 2), "ticks": self.ticks, "poses": self.poses,
                "step_ms_p50": p_step[0], "step_ms_p95": p_step[1],
                "latency_ms_p50": p_lat[0], "latency_ms_p95": p_lat[1],
                "tick_late_ms_p50": p_late[0], "tick_late_ms_p99": p_late[1],
                "output_fps": self.cfg.engine.output_fps,
                "pose_age_ms": None if res is None else (now - res.timestamp_ns) / 1e6,
                "per_camera": {} if res is None else res.per_camera,
                "contacts": None if res is None else list(res.contacts),
                "settings": {"delay_ms": self.settings.delay_ms, "filter_strength": self.settings.filter_strength,
                             "proportions_mode": self.engine.cfg.proportions_mode}}

    def outputs_state(self) -> dict:
        ll, vm = self.cfg.outputs.livelink, self.cfg.outputs.vmc
        return {"livelink": {**config_to_dict(ll), "stats": None if self.livelink is None else self.livelink.stats()},
                "vmc": {**config_to_dict(vm), "stats": None if self.vmc is None else self.vmc.stats()},
                "errors": self.output_errors}

    def state(self) -> dict:
        """Full hub state (``GET /api/state``, WebSocket ``status``)."""
        now = time.monotonic_ns()
        phones = sorted(self.udp.phones.values(), key=lambda p: (not p.online, p.name.lower(), p.device_id))
        wiz = self.calib.status()
        wiz["busy"] = self.calib_busy
        wiz["capture"] = (self.collector.status(now) if self.collector is not None else self.last_collector)
        return jsonable({
            "type": "status",
            "hub": {"id": self.hub_id, "name": self.hub_name, "version": __version__,
                    "uptime_s": round((now - self.started_ns) / 1e9, 1), "mode": self.mode,
                    "udp_port": self.udp.port, "http_port": self.http_port, "data_dir": str(self.data_dir),
                    "config_path": None if self.cfg.config_path is None else str(self.cfg.config_path),
                    "layout_id": self.layout.id, "model_id": self.cfg.phones.model_id,
                    "time_ns": now},
            "phones": [self._phone_json(p, now) for p in phones],
            "engine": self.engine_state(),
            "outputs": self.outputs_state(),
            "calibration": self.calibration_summary(),
            "wizard": wiz,
            "recording": None if self.recorder is None else self.recorder.stats(),
            "network": self.udp.stats(),
        })

    def skeleton_info(self) -> dict:
        """Static data for the 3D view (``GET /api/skeleton``, WebSocket ``hello``)."""
        lay = self.layout
        return {"bones": list(S.BONES), "parents": list(S.PARENTS), "layout_id": lay.id, "num_kpts": lay.num_kpts,
                "kpt_names": list(lay.names), "flip_pairs": [list(p) for p in lay.flip_pairs],
                "body_edges": _body_edges(lay), "hand_edges": _hand_edges(lay),
                "curve_names": list(S.CURVE_NAMES), "face0": 23 if lay.id == 1 else None}

    def _bone_conf(self, res: PoseResult) -> np.ndarray:
        """Per-bone confidence for colouring: mean confidence of the bone's keypoints; bones without
        keypoints take the mean of their children (then their parent's value)."""
        n = S.NUM_BONES
        conf = res.joint_conf
        v = res.valid if res.valid is not None else np.ones(conf.shape, bool)
        s = np.bincount(self._kp_bone, weights=np.where(v, conf, 0.0), minlength=n)
        c = np.bincount(self._kp_bone, weights=v.astype(float), minlength=n)
        out = np.full(n, np.nan)
        has = c > 0
        out[has] = s[has] / c[has]
        for i in range(n - 1, 0, -1):                        # children before parents
            if np.isnan(out[i]):
                kids = [k for k in S.children_of(i) if not np.isnan(out[k])]
                if kids:
                    out[i] = float(np.mean(out[kids]))
        for i in range(n):
            if np.isnan(out[i]):
                p = S.PARENTS[i]
                out[i] = out[p] if p >= 0 and not np.isnan(out[p]) else 0.0
        return out

    def pose_message(self, res: PoseResult) -> dict:
        """Compact pose for the dashboard 3D view."""
        valid = res.valid if res.valid is not None else np.isfinite(res.joints_w).all(axis=1)
        J = np.round(res.joints_w, 3)
        joints = [[float(x), float(y), float(z)] if ok else None for (x, y, z), ok in zip(J.tolist(), valid.tolist())]
        return {"type": "pose", "seq": self.pose_seq, "t": res.timestamp_ns / 1e9,
                "delay_ms": round(res.delay_ns / 1e6, 2),
                "bones": np.round(res.bone_global_pos, 3).tolist(),
                "bone_conf": np.round(self._bone_conf(res), 2).tolist(),
                "observed": None if res.bone_observed is None else res.bone_observed.astype(int).tolist(),
                "joints": joints, "jconf": np.round(res.joint_conf, 2).tolist(),
                "curves": {k: round(float(v), 3) for k, v in res.curves.items()},
                "contacts": [bool(res.contacts[0]), bool(res.contacts[1])]}

    # ================================================================== WebSocket push
    async def broadcast(self, text: str, *, skip_busy: bool = False) -> None:
        """Send ``text`` to every dashboard. With ``skip_busy`` a client whose previous send has not
        completed is skipped (pose frames are dropped for slow clients instead of queueing)."""
        clients = [ws for ws in list(self.ws_clients) if not (skip_busy and id(ws) in self._ws_busy)]
        if clients:
            await asyncio.gather(*(self._send_ws(ws, text) for ws in clients))

    async def _send_ws(self, ws: Any, text: str) -> None:
        if ws.closed:
            self.ws_clients.discard(ws)
            return
        self._ws_busy.add(id(ws))
        try:
            await asyncio.wait_for(ws.send_str(text), timeout=2.0)
        except Exception:
            self.ws_clients.discard(ws)
        finally:
            self._ws_busy.discard(id(ws))

    async def _status_loop(self) -> None:
        period = 1.0 / float(self.cfg.web.status_hz)
        while True:
            await asyncio.sleep(period)
            if not self.ws_clients:
                continue
            try:
                text = json.dumps(self.state(), separators=(",", ":"))
            except Exception:
                log.exception("status serialisation failed")
                continue
            await self.broadcast(text)

    async def _pose_loop(self) -> None:
        period = 1.0 / float(self.cfg.web.pose_hz)
        last = -1
        while True:
            await asyncio.sleep(period)
            res = self.latest_pose
            if res is None or self.pose_seq == last or not self.ws_clients:
                continue
            last = self.pose_seq
            try:
                text = json.dumps(self.pose_message(res), separators=(",", ":"))
            except Exception:
                log.exception("pose serialisation failed")
                continue
            await self.broadcast(text, skip_busy=True)

    async def _housekeeping_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self.recorder is not None:
                self.recorder.flush()
            # forget previews of phones that left long ago
            now = time.monotonic_ns()
            for did in list(self.previews):
                ph = self.udp.phones.get(did)
                if ph is None or not ph.online and now - ph.last_seen_ns > 600e9:
                    self.previews.pop(did, None)

    # ================================================================== misc
    def models_index(self) -> dict:
        return M.index_json(self.data_dir)

    def recordings(self) -> list[dict]:
        return list_recordings(self.cfg.recordings_dir)


def _body_edges(lay: Any) -> list[list[int]]:
    """Skeleton edges between body / feet keypoints for 2D overlays."""
    pairs = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
             ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
             ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
             ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
             ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"), ("left_big_toe", "left_small_toe"),
             ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"), ("right_big_toe", "right_small_toe"),
             ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"),
             ("head", "neck"), ("neck", "hip")]
    out = []
    for a, b in pairs:
        ia, ib = lay.idx(a), lay.idx(b)
        if ia is not None and ib is not None:
            out.append([ia, ib])
    return out


def _hand_edges(lay: Any) -> list[list[int]]:
    out = []
    for side in ("left", "right"):
        base = lay.idx(f"{side}_hand_0")
        if base is None:
            continue
        for f in range(5):
            chain = [0] + [1 + 4 * f + k for k in range(4)]
            for a, b in zip(chain[:-1], chain[1:]):
                out.append([base + a, base + b])
    return out
