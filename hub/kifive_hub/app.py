"""The hub application: one asyncio loop wiring phones, fusion, calibration, outputs and the dashboard.

:class:`HubApp` owns

* the UDP endpoint (:class:`~kifive_hub.net.udp.UdpHub`: phone registry, CONFIG / COMMAND, ping
  scheduler, FRAME intake) and the discovery beacon;
* the :class:`~kifive_hub.engine.FusionEngine`, stepped by the **fusion tick** at
  ``engine.output_fps`` on an absolute schedule (no drift; when the loop falls behind by more than
  two periods the schedule is re-anchored instead of bursting). On Windows the asyncio timers wake
  only on the 15.6 ms system tick, so the tick is paced by a :class:`Metronome` thread there (and
  the process asks for 1 ms timer resolution); elsewhere by asyncio;
* the outputs (:class:`~kifive_hub.outputs.LiveLinkOutput`, optional
  :class:`~kifive_hub.outputs.VmcOutput`), sent from the tick;
* the :class:`~kifive_hub.calibration.session.CalibrationSession` (JPEG uploads -> detection in a
  thread pool; the wizard's compute steps run in a separate CPU executor so the loop keeps
  ticking). Every successful compute step is applied to the engine immediately ("live" result);
  *save* writes ``calibration.json``;
* the HTTP / WebSocket server (:mod:`kifive_hub.net.http`): status JSON at ``web.status_hz``, pose
  JSON at ``web.pose_hz``, commands from the dashboard (:meth:`HubApp.command`);
* the recorder (:mod:`kifive_hub.recorder`) tapping every incoming datagram (a write error ends
  the recording, never the phone intake);
* collectors for "floor from feet" and the keypoint refinement of the calibration;
* the model choices: the hub's model store is re-read every ``MODEL_SCAN_INTERVAL_S``; the
  dashboard sets the model of all phones (``set_model``) or of one phone (``set_phone_config``),
  both kept in ``dashboard.json``, and is warned (as is the log) about configured models missing
  from the store and phones that need an a16w8 variant the hub does not have.

Every hub timestamp comes from :func:`kifive_hub.clock.now_ns` (SPEC 2.2).

:meth:`HubApp.run` starts everything and runs until SIGINT / SIGTERM (or ``stop_event``), then
shuts down: running captures end, the recording is closed, then the HTTP side (in-flight requests
get 2 s), the background tasks and the sockets.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import re
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from . import clock
from . import models as M
from . import skeleton as S
from .calibration.session import CalibrationSession, saved_calibration_path, saved_calibrations
from .calibration.store import Calibration
from .config import (
    PHONE_CONFIG_KEYS,
    PHONE_MODES,
    ConfigError,
    DashboardSettings,
    HubConfig,
    check_phone_setting,
    config_to_dict,
    hub_identity,
    resolve_data_dir,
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
from .outputs.target import resolve_ipv4_async
from .outputs.vmc import VmcOutput
from .recorder import (
    ENGINE_EVENTS,
    SETTINGS_EVENT,
    RecordingWriter,
    apply_engine_settings,
    default_recording_name,
    list_recordings,
)

__all__ = ["PHONE_COMMANDS", "HubApp", "Metronome", "jsonable"]

log = logging.getLogger(__name__)

#: COMMANDs a phone understands (SPEC 4.4).
PHONE_COMMANDS = ("identify", "lock_focus", "unlock_focus", "lock_exposure", "unlock_exposure", "reload_model",
                  "set_name", "snapshot")
UPLOAD_KINDS = ("calib", "preview", "snapshot")
#: A calibration JPEG whose capture time (mapped to hub time) lies further in the future or the
#: past than this cannot be right (SPEC 2.2: unconverted UNKNOWN timestamp source, clock jump).
UPLOAD_MAX_FUTURE_NS = 100_000_000
UPLOAD_MAX_AGE_NS = 10_000_000_000
#: The hub's model store (``<data_dir>/models``) is re-read this often (models fetched while the
#: hub runs appear in the dashboard's Model choices and clear the "not in the model store" warning).
MODEL_SCAN_INTERVAL_S = 5.0
#: Recording file names: no directory, drive or leading dot.
_RECORDING_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}")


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


class Metronome:
    """Calls ``callback(deadline_ns)`` on an asyncio loop every ``period_ns``, paced by a thread.

    asyncio cannot hold 60 Hz on Windows: the ProactorEventLoop waits in
    GetQueuedCompletionStatus, which wakes only on the 15.6 ms system timer tick, so a 16.7 ms
    period becomes pairs of ticks about 31 ms apart. This thread sleeps with ``time.sleep`` (a
    high-resolution waitable timer on Windows since Python 3.11) until ``spin_ns`` before each
    deadline (absolute, on the hub clock), yields until the deadline, then hands the tick to the
    loop with ``call_soon_threadsafe``, which wakes the loop at once. A deadline is skipped while
    the previous tick has not run yet; after a stall of more than two periods the schedule is
    re-anchored instead of bursting."""

    def __init__(self, period_ns: int, callback: Any, *, spin_ns: int = 1_000_000) -> None:
        self.period_ns = int(period_ns)
        self.callback = callback
        self.spin_ns = int(spin_ns)
        self.skipped = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._thread = threading.Thread(target=self._run, name="kf-metronome", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        next_t = clock.now_ns()
        while not self._stop.is_set():
            next_t += self.period_ns
            now = clock.now_ns()
            if now - next_t > 2 * self.period_ns:      # stalled (suspended VM, debugger): re-anchor
                next_t = now
            if next_t - self.spin_ns > now:
                time.sleep((next_t - self.spin_ns - now) / 1e9)
            while clock.now_ns() < next_t:
                time.sleep(0)                          # yields the GIL to the event loop
            if self._pending:
                self.skipped += 1
                continue
            self._pending = True
            try:
                self._loop.call_soon_threadsafe(self._fire, next_t)
            except RuntimeError:                       # the loop is closed
                return

    def _fire(self, deadline_ns: int) -> None:
        self._pending = False
        if not self._stop.is_set():
            self.callback(deadline_ns)


def set_timer_resolution(fine: bool) -> bool:
    """Windows: ``timeBeginPeriod(1)`` / ``timeEndPeriod(1)``. With 1 ms resolution the asyncio
    waits of this process (ping, liveness, dashboard loops) are no longer rounded up to the
    15.6 ms system tick (per process since Windows 10 2004). Returns ``True`` when applied; a
    no-op elsewhere."""
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        winmm = ctypes.WinDLL("winmm")
        return (winmm.timeBeginPeriod if fine else winmm.timeEndPeriod)(1) == 0     # TIMERR_NOERROR
    except (OSError, AttributeError) as e:
        log.warning("cannot change the timer resolution: %s", e)
        return False


#: Processing rate below which a tracking phone is flagged (frames per second).
LOW_FPS = 20.0
#: A tracking phone that processes fewer than this fraction of the frames its camera delivers
#: (STATUS ``fps`` / ``camera_fps``) is flagged: its processing thread cannot keep up.
CAMERA_FPS_FRACTION = 0.8
#: Battery level (%) at or below which a phone that is not charging is flagged (as on the phone).
LOW_BATTERY_PCT = 15.0
#: Gaps between a phone's processed frames (STATUS ``interval_max_ms``) longer than this many
#: camera frame periods are flagged.
MAX_GAP_PERIODS = 3.0
#: Pose model run (STATUS ``pose_ms``) above which a phone on the NPU (``qnn-htp``) is flagged:
#: the HTP runs the pose model in about 2-8 ms.
NPU_POSE_MS = 15.0
#: STATUS ``thermal_headroom`` (``PowerManager.getThermalHeadroom``, 1.0 = SEVERE throttling) from
#: which a phone is flagged.
THERMAL_HEADROOM_WARN = 0.9


def _pos(v: Any) -> float | None:
    """``v`` as a float if it is a finite number > 0 (dashboard rows: ``None`` = not reported)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        return None
    return float(v)


def _ms_text(v: float) -> str:
    return f"{v:.1f}" if v < 1.0 else f"{v:.0f}"


def phone_timing_summary(d: dict) -> str | None:
    """One compact line for the dashboard with where a phone's time goes, from its STATUS
    ``stats`` (``d`` = :meth:`Phone.to_json`). Newer apps report the stages: ``pose 4 ms · crop
    1 ms · det 45 ms async · 59/60 fps`` (pose model run, crop sampling, frame copy and decode when
    they take 1 ms or more, the person detector, which runs on its own thread, and processed /
    camera frames per second). Older apps: ``model 57 ms · det 268 ms`` (time per frame, and the
    detector, which runs on the processing thread). ``None`` when the phone reports nothing beyond
    ``infer_ms`` (the dashboard's Infer column)."""
    tm = d.get("timings_ms") or {}
    pose = _pos(tm.get("pose_ms"))
    parts: list[str] = []
    if pose is not None:
        parts.append(f"pose {_ms_text(pose)} ms")
        for key, label, always in (("sample_ms", "crop", True), ("copy_ms", "copy", False),
                                   ("decode_ms", "dec", False)):
            v = _pos(tm.get(key))
            if v is not None and (always or v >= 1.0):
                parts.append(f"{label} {_ms_text(v)} ms")
    det = _pos(tm.get("det_ms"))
    if det is not None:
        infer = _pos(d.get("infer_ms"))
        if pose is None and infer is not None:
            parts.append(f"model {_ms_text(infer)} ms")
        parts.append(f"det {_ms_text(det)} ms" + (" async" if pose is not None else ""))
    fps, cam = _pos(d.get("phone_fps")), _pos(d.get("camera_fps"))
    if fps is not None and cam is not None:
        parts.append(f"{fps:.0f}/{cam:.0f} fps")
    return " · ".join(parts) or None


def phone_perf_warnings(d: dict, fs: dict | None, delay_max_ms: float) -> list[dict]:
    """Why an online phone may make the pose flicker or lag (dashboard), one warning per cause
    (``{"level", "text", "cause"}``).

    What the phone reports in STATUS (all optional, older apps omit them; always checked): a
    debuggable build (``debuggable``), battery saver (``power_save``) or a battery at most
    ``LOW_BATTERY_PCT`` and not charging (one warning, ``cause`` "battery"), a thermal headroom of
    ``THERMAL_HEADROOM_WARN`` or more, a pose model slower than ``NPU_POSE_MS`` on the NPU
    (``pose_ms``, ``model.backend`` "qnn-htp").

    What it does to the frames, while the phone streams FRAMEs: it processes fewer than
    ``CAMERA_FPS_FRACTION`` of its camera's frames (``fps`` / ``camera_fps``) or the hub receives
    fewer than ``LOW_FPS`` frames per second (track mode; one warning, ``cause`` "fps"), its
    frames come irregularly (gaps the hub measures from the FRAME capture times,
    ``fs["irregular"]``, or that the phone reports, ``interval_max_ms`` > ``MAX_GAP_PERIODS``
    camera frame periods; one warning, ``cause`` "irregular"), it needs more output delay than the
    adaptive delay may use (``cause`` "delay").

    ``d`` is the phone's dashboard row (:meth:`Phone.to_json`), ``fs`` its engine statistics
    (:meth:`FusionEngine.device_stats`)."""
    out: list[dict] = []

    def warn(cause: str, text: str) -> None:
        out.append({"level": "warn", "text": text, "cause": cause})

    state = d.get("state")
    streaming = state in ("track", "preview")
    tm = d.get("timings_ms") or {}
    pose = _pos(tm.get("pose_ms"))          # reported by apps whose detector runs on its own thread
    # ---- causes the phone reports
    if d.get("debuggable") is True:
        warn("debuggable", "debuggable APK: slow; install the current app (a debuggable build runs the app's code "
             "several times slower)")
    bat = d.get("battery_pct")
    low_bat = (isinstance(bat, (int, float)) and not isinstance(bat, bool) and bat <= LOW_BATTERY_PCT
               and d.get("charging") is False)
    if d.get("power_save") is True:
        warn("battery", "battery saver is on: Android throttles the camera, CPU and NPU"
             + (f" (battery {bat:.0f} % and not charging: connect a charger)" if low_bat else ""))
    elif low_bat:
        warn("battery", f"battery {bat:.0f} % and not charging: connect a charger (a low battery turns on the "
             "battery saver, which throttles the phone)")
    head = d.get("thermal_headroom")
    if isinstance(head, (int, float)) and not isinstance(head, bool) and head >= THERMAL_HEADROOM_WARN:
        warn("thermal", f"thermal headroom {head:.2f}: the phone " + ("is throttling" if head >= 1.0 else
             "is about to throttle") + " (1.0 = severe); cool it (fan, screen off, out of the sun) or use 30 fps")
    if pose is not None and pose > NPU_POSE_MS and (d.get("model") or {}).get("backend") == "qnn-htp":
        warn("npu", f"NPU slower than expected: pose model {pose:.0f} ms on qnn-htp (2-8 ms expected)")
    # ---- what it does to the frames
    fps = _pos(d.get("fps"))                 # FRAMEs/s the hub receives
    phone_fps, cam_fps = _pos(d.get("phone_fps")), _pos(d.get("camera_fps"))
    age = d.get("last_frame_age_ms")
    frames_flowing = age is not None and age < 1000.0 and (fs is None or (fs.get("frames") or 0) >= 30)
    if state == "track" and frames_flowing:
        effect = ": fast motion is tracked less accurately and the output delay grows"
        if phone_fps is not None and cam_fps is not None and phone_fps < CAMERA_FPS_FRACTION * cam_fps:
            warn("fps", f"processes only {phone_fps:.0f} of the {cam_fps:.0f} frames/s its camera delivers" + effect)
        elif fps is not None and fps < LOW_FPS:
            warn("fps", f"processes only {fps:.0f} frames/s (under {LOW_FPS:.0f})" + effect)
    iv = (fs or {}).get("interval_ms")
    piv = d.get("phone_interval_ms") or {}
    p_max = _pos(piv.get("max"))
    cam_cfg = _pos((d.get("camera") or {}).get("fps")) or cam_fps
    period = None if cam_cfg is None else 1000.0 / cam_cfg
    phone_gaps = state == "track" and p_max is not None and period is not None and p_max > MAX_GAP_PERIODS * period
    if streaming and fs is not None and fs.get("irregular") and iv:
        text = f"irregular frames: gaps up to {iv['max']:.0f} ms (median {iv['p50']:.0f} ms, p90 {iv['p90']:.0f} ms)"
        det = _pos(tm.get("det_ms"))
        if phone_gaps:
            text += f"; the phone's own processing stalls (gaps up to {p_max:.0f} ms there)"
        elif p_max is not None and state == "track":
            text += (f"; the phone processes its frames regularly (gaps up to {p_max:.0f} ms there): frames are lost "
                     "or late on the network")
        elif pose is None and det is not None and det >= 50.0 and iv["max"] >= 2.0 * iv["p50"]:
            text += (f"; the person detector ({det:.0f} ms) probably blocks the pose processing: update the kifive "
                     "app (it runs the detector on its own thread)")
        warn("irregular", text)
    elif phone_gaps:
        q = [f"{name} {v:.0f} ms" for name, v in (("median", _pos(piv.get("p50"))), ("p90", _pos(piv.get("p90"))))
             if v is not None]
        warn("irregular", f"irregular frames on the phone: gaps up to {p_max:.0f} ms" + (f" ({', '.join(q)})" if q else "")
             + f", more than {MAX_GAP_PERIODS:.0f} camera frames ({MAX_GAP_PERIODS * period:.0f} ms)")
    if streaming and fs is not None and fs.get("delay_limited") and fs.get("delay_need_ms") is not None:
        lat = fs.get("latency_p90_ms")
        ivp = iv["p90"] if iv else None
        parts = ([f"latency p90 {lat:.0f} ms"] if lat is not None else []) + (
            [f"frame interval p90 {ivp:.0f} ms"] if ivp is not None else [])
        warn("delay", f"needs a {fs['delay_need_ms']:.0f} ms output delay"
             + (f" ({' + '.join(parts)})" if parts else "")
             + f" but the delay is limited to {delay_max_ms:.0f} ms (engine.delay_max_ms): its late frames are "
             "held or bridged from the other phones")
    return out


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
        self.started_ns = clock.now_ns()
        self.mode = cfg.phones.mode
        self.phone_modes: dict[str, str] = {}
        self.phone_overrides: dict[str, dict] = copy.deepcopy(cfg.phones.overrides)
        # models: the hub's model store (id -> meta.json), re-read by the housekeeping loop
        self.local_models: dict[str, dict] = self._scan_models() or {}
        self._models_scanned_ns = clock.now_ns()
        self._logged_warnings: set[str] = set()
        same_dir = resolve_data_dir(None).expanduser().resolve() == self.data_dir.expanduser().resolve()
        self._cli = "kifive-hub" if same_dir else f'kifive-hub --data-dir "{self.data_dir}"'

        # calibration
        self.calibration_error: str | None = None
        if calibration is None and load_calibration:
            calibration = self._load_calibration_file()
        self.calibration: Calibration | None = calibration
        self.calibration_source = "file" if calibration is not None else None
        self.calibration_saved_path: str | None = (str(cfg.calibration_path)
                                                   if calibration is not None and cfg.calibration_path.is_file() else None)
        self.calibration_loaded_from: str | None = None     # a backup loaded from the dashboard (not saved)

        # recording (before the engine settings, which are recorded when they change)
        self.recorder: RecordingWriter | None = None
        self.recording_error: dict | None = None

        # engine
        self.engine = FusionEngine(cfg.engine, calibration, layout_id=cfg.hub.layout_id)
        self._apply_engine_settings()
        km = S.keypoint_model(self.layout)
        self._kp_bone = np.asarray(km.bone)

        # calibration wizard
        self._cpu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kf-cpu")
        self._calib_lock = asyncio.Lock()
        self.calib_busy: str | None = None
        self.calib_last: dict | None = None            # last wizard compute result (for reconnecting dashboards)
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

        # previews, collectors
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
        self._bg_tasks: set[asyncio.Task] = set()      # dashboard commands, not tied to one WebSocket
        self._stopping = False
        self.stop_event: asyncio.Event | None = None
        # fusion tick pacing: "thread" (Metronome) or "asyncio" (see module docstring)
        self.tick_pacer = "thread" if sys.platform == "win32" else "asyncio"
        self._metronome: Metronome | None = None
        self._timer_resolution = False

    # ================================================================== setup helpers
    def _scan_models(self) -> dict[str, dict] | None:
        """``meta.json`` of every complete model in the hub's model store by id (``None`` when the
        store cannot be read)."""
        try:
            return {m["id"]: m for m in M.list_local(self.data_dir)}
        except OSError as e:
            log.warning("cannot list the models in %s: %s", M.models_root(self.data_dir), e)
            return None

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

    def _make_outputs(self, which: str | None = None, ip: str | None = None) -> None:
        """(Re)build the outputs from the configuration (``which``: only ``"livelink"`` or
        ``"vmc"``). ``ip``: the target host of ``which``, already resolved; otherwise a host name is
        resolved in the background and the output drops packets until it is."""
        if which in (None, "livelink"):
            ll = self.cfg.outputs.livelink
            if self.livelink is not None:
                self.livelink.close()
                self.livelink = None
            if ll.enabled:
                self.livelink = LiveLinkOutput(ll.host, ll.port, ll.subject, ll.face_subject or None,
                                               sockaddr=None if ip is None else (ip, ll.port))
        if which in (None, "vmc"):
            vm = self.cfg.outputs.vmc
            if self.vmc is not None:
                self.vmc.close()
                self.vmc = None
            if vm.enabled:
                self.vmc = VmcOutput(vm.host, vm.port, vrm0=vm.vrm0, perfect_sync=vm.perfect_sync,
                                     send_upper_chest=vm.send_upper_chest,
                                     sockaddr=None if ip is None else (ip, vm.port))

    def engine_settings(self) -> dict:
        """The dashboard engine settings in effect (recorded with every take)."""
        s = self.settings
        return {"filter_strength": s.filter_strength, "delay_ms": s.delay_ms,
                "proportions_mode": s.proportions_mode or self.cfg.engine.proportions_mode}

    def _apply_engine_settings(self) -> None:
        apply_engine_settings(self.engine, self.engine_settings())
        self._record(lambda rec, t: rec.event(SETTINGS_EVENT, t, **self.engine_settings()))

    def _save_settings(self) -> None:
        if not self.persist_settings:
            return
        try:
            self.settings.save(self.cfg.dashboard_settings_path)
        except OSError as e:
            log.warning("could not save dashboard settings: %s", e)

    def spawn(self, coro: Any, name: str | None = None) -> asyncio.Task:
        """Run ``coro`` as a hub task: kept until done, cancelled only by :meth:`stop` (dashboard
        commands keep running when their WebSocket closes)."""
        t = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(t)
        t.add_done_callback(self._bg_tasks.discard)
        return t

    # ================================================================== lifecycle
    async def start(self) -> None:
        """Bind the sockets and start the background tasks."""
        from .net.http import start_http

        self.stop_event = asyncio.Event()
        self._timer_resolution = set_timer_resolution(True)
        await self.udp.start()
        self._runner, self.http_port = await start_http(self, self.cfg.network.bind, self.cfg.network.http_port)
        n = self.cfg.network
        if n.beacon:
            self.beacon = BeaconSender(n.beacon_port, n.beacon_interval_s,
                                       lambda: beacon_payload(self.hub_id, self.hub_name, self.udp.port or 0, self.http_port),
                                       n.beacon_targets)
            self._tasks.append(asyncio.create_task(self.beacon.run(), name="kf-beacon"))
        period = int(round(1e9 / float(self.cfg.engine.output_fps)))
        if self.tick_pacer == "thread":
            self._metronome = Metronome(period, self._tick_at)
            self._metronome.start(asyncio.get_running_loop())
        else:
            self._tasks.append(asyncio.create_task(self._tick_loop(period), name="kf-tick"))
        self._tasks += [
            asyncio.create_task(self._status_loop(), name="kf-ws-status"),
            asyncio.create_task(self._pose_loop(), name="kf-ws-pose"),
            asyncio.create_task(self._housekeeping_loop(), name="kf-housekeeping"),
        ]
        host = n.advertise_host or local_ip_toward("192.0.2.1")
        log.info("kifive hub %s (%s) ready: dashboard http://%s:%d/  UDP %d  mode %s  calibration %s",
                 self.hub_name, self.hub_id, host, self.http_port, self.udp.port, self.mode,
                 "loaded" if self.calibration is not None else "none")
        self._log_model_warnings()

    async def stop(self) -> None:
        """Graceful shutdown (idempotent): a running capture ends (HTTP requests waiting for it
        return), the recording is closed first (a second Ctrl+C cannot lose it), then dashboards
        and HTTP (in-flight requests such as model downloads get 2 s), tasks and sockets."""
        if self._stopping:
            return
        self._stopping = True
        c = self.collector
        if c is not None and not c.done.is_set():
            c.result = {"ok": False, "error": "the hub is stopping"}
            c.done.set()
        if self.recorder is not None:
            self.stop_recording()
        for ws in list(self.ws_clients):
            try:
                await ws.close()
            except Exception:
                pass
        self.ws_clients.clear()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._metronome is not None:
            self._metronome.stop()
            self._metronome = None
        tasks = [*self._tasks, *self._bg_tasks]
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        await self.udp.stop()
        if self.beacon is not None:
            self.beacon.close()
        for out in (self.livelink, self.vmc):
            if out is not None:
                out.close()
        self.calib.close()
        self._cpu.shutdown(wait=False, cancel_futures=True)
        if self._timer_resolution:
            set_timer_resolution(False)
            self._timer_resolution = False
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
    def phone_value(self, device_id: str, key: str, *, warn: bool = True) -> Any:
        """One CONFIG setting of a phone: its override, else the ``[phones]`` value (or the
        dashboard's model of all phones). Overrides are validated when they are set; one that is
        not valid (any more) is skipped here instead of failing."""
        o = self.phone_overrides.get(device_id, {})
        if key in o:
            try:
                return check_phone_setting(key, o[key], self.layout.id)
            except ConfigError as e:
                if warn:
                    log.warning("phone %s: ignoring override: %s", device_id, e)
        return getattr(self.cfg.phones, key)

    def phone_config(self, ph: Phone) -> dict:
        """CONFIG body for one phone (SPEC 4.4)."""

        def value(key: str) -> Any:
            return self.phone_value(ph.device_id, key)

        host = self.cfg.network.advertise_host or (local_ip_toward(ph.addr[0]) if ph.addr else "127.0.0.1")
        return {
            "hub_id": self.hub_id,
            "hub_name": self.hub_name,
            "http_base": f"http://{host}:{self.http_port}",
            "mode": self.phone_modes.get(ph.device_id, self.mode),
            "camera": {"width": value("width"), "height": value("height"), "fps": value("fps")},
            "model_id": value("model_id"),
            "calib_interval_ms": value("calib_interval_ms"),
            "preview_interval_ms": value("preview_interval_ms"),
            "preview_max_width": value("preview_max_width"),
            "jpeg_quality": value("jpeg_quality"),
        }

    def _on_phone_event(self, kind: str, ph: Phone) -> None:
        if kind == "new":
            name = self.settings.phone_names.get(ph.device_id) or self.phone_overrides.get(ph.device_id, {}).get("name")
            if name:
                ph.name_override = str(name)
        elif kind == "clock_reset":
            # frames mapped with the old clock model must not mix with the new ones (SPEC 7.1)
            self.engine.reset_device(ph.device_id)

    def _on_frame(self, ph: Phone, pkt: Any, t_cap: int, t_recv: int) -> None:
        self.engine.on_frame(pkt, t_cap, t_recv)

    def _on_datagram(self, data: bytes, t_ns: int) -> None:
        rec = self.recorder
        if rec is not None:
            try:
                rec.udp(data, t_ns)
            except OSError as e:
                self._recording_failed(rec, e)

    # ================================================================== recording helpers
    def _record(self, write: Any) -> None:
        """``write(recorder, now_ns)`` when recording; a write error ends the recording, never the caller."""
        rec = self.recorder
        if rec is None:
            return
        try:
            write(rec, clock.now_ns())
        except OSError as e:
            self._recording_failed(rec, e)

    def _recording_failed(self, rec: RecordingWriter, e: OSError) -> None:
        """A recording write failed (disk full, removed drive): stop recording, keep everything else."""
        if self.recorder is rec:
            self.recorder = None
        rec.close()
        self.recording_error = {"name": rec.path.name, "path": str(rec.path), "error": str(e),
                                "datagrams": rec.datagrams}
        log.error("recording %s stopped after %d datagrams: %s", rec.path, rec.datagrams, e)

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
            slot_h = (headers.get("X-KF-Slot") or "").strip()
            slot = int(slot_h) if slot_h else None          # hub-time slot of a calib upload (SPEC 9)
            if slot is not None and not -(1 << 63) <= slot < (1 << 63):
                raise ValueError(slot_h)
        except ValueError:
            return 400, "bad X-KF-* header"
        now = clock.now_ns()
        ph = self.udp.phones.get(did)
        eff = ts + exp // 2 + skew // 2
        t_hub: int | None = None
        if ph is not None and ph.clock.ready and ts:
            t_hub = ph.clock.phone_to_hub(eff)
        if kind in ("calib", "snapshot"):
            if kind == "calib":
                # calibration frames need a capture time on the hub clock for synchronisation
                if t_hub is None:
                    return 409, "phone clock not synchronised yet (send HELLO and answer SYNC_PING first)"
                if t_hub - now > UPLOAD_MAX_FUTURE_NS or now - t_hub > UPLOAD_MAX_AGE_NS \
                        or self.engine.device_stats().get(did, {}).get("bad_time_recent"):
                    return 409, ("capture timestamps do not match the hub clock (camera timestamp source UNKNOWN "
                                 "not converted, or a clock jump)")
            self.calib.add_frame(did, t_hub if t_hub is not None else now, body,
                                 image_size=None if ph is None else ph.camera_size(),
                                 intrinsics_hint=None if ph is None else ph.intrinsics_hint(),
                                 name=None if ph is None else ph.name,
                                 distortion_hint=None if ph is None else ph.distortion_hint(),
                                 slot=slot if kind == "calib" else None,
                                 upright_deg=None if ph is None else ph.upright_deg())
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
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{clock.now_ns() % 1_000_000_000:09d}.jpg"

        def write() -> None:
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(jpeg)

        try:
            asyncio.get_running_loop().run_in_executor(self._cpu, write)
        except RuntimeError:
            write()

    # ================================================================== fusion tick
    async def _tick_loop(self, period: int) -> None:
        """asyncio pacing of the fusion tick (every platform but Windows, see :class:`Metronome`)."""
        next_t = clock.now_ns()
        while True:
            next_t += period
            delay = next_t - clock.now_ns()
            if delay > 0:
                await asyncio.sleep(delay / 1e9)
            elif delay < -2 * period:                       # fell behind (GC pause, suspended VM): re-anchor
                next_t = clock.now_ns()
            self._tick_at(next_t)

    def _tick_at(self, deadline_ns: int) -> None:
        now = clock.now_ns()
        self.tick_late_ms.append((now - deadline_ns) / 1e6)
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
        self.latency_ms.append((clock.now_ns() - res.timestamp_ns) / 1e6)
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
                    kp, _info = self.engine.sample_keypoints(did, res.timestamp_ns)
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
        c = _Collector(kind, duration_s, clock.now_ns())
        if kind == "refine":
            c.device_ids = list(self.engine.calibration.device_ids)
        self.collector = c
        try:
            await asyncio.wait_for(c.done.wait(), timeout=duration_s + 30.0)
        except TimeoutError:
            c.result = {"ok": False, "error": "timed out"}
        if c.result is not None:                     # aborted
            self.last_collector = c.status(clock.now_ns())
            self.collector = None
            return c.result
        loop = asyncio.get_running_loop()
        try:
            if kind == "feet":
                if len(c.items) < 30:
                    res = {"ok": False, "error": f"only {len(c.items)} foot points: walk around the volume in track mode"}
                else:
                    pts = np.asarray(c.items)
                    # "up" for the fit without a floor world: the phones' upright rotations
                    upright = {did: ph.upright_deg() for did, ph in self.udp.phones.items()}
                    res = await loop.run_in_executor(
                        self._cpu, lambda: self.calib.set_floor_from_points(pts, 0.02, upright_deg=upright))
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
        self.last_collector = c.status(clock.now_ns())
        self.collector = None
        return c.result

    # ================================================================== calibration
    def _apply_calibration(self, calib: Calibration | None, source: str, loaded_from: str | None = None) -> None:
        self.engine.set_calibration(calib)
        self.calibration = calib
        self.calibration_source = source if calib is not None else None
        self.calibration_loaded_from = loaded_from
        self._record(lambda rec, t: rec.calibration(calib, t))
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
            # install a calibration: a document ({"calibration": {...}}, e.g. the simulator's ground
            # truth) or a saved file ({"file": name}: calibration.json or one of its backups as listed
            # by GET /api/calibration/files, the dashboard's Load control). It is used at once; only
            # with "save": true does it replace calibration.json (whose old version is backed up)
            if self._calib_lock.locked():
                return {"ok": False, "error": f"busy ({self.calib_busy})"}
            name = args.get("file")
            if name is not None:
                p = saved_calibration_path(self.cfg.calibration_path, name)
                if p is None:
                    return {"ok": False, "error": f"no saved calibration {name!r}"}
                try:
                    calib = await loop.run_in_executor(None, Calibration.load, p)
                except (OSError, ValueError, TypeError, KeyError) as e:
                    return {"ok": False, "error": f"cannot load {name}: {e}"}
            else:
                try:
                    calib = Calibration.from_json(args.get("calibration"))
                except (ValueError, TypeError, KeyError) as e:
                    return {"ok": False, "error": f"invalid calibration: {e}"}
            if not calib.cameras:
                return {"ok": False, "error": "the calibration has no cameras"}
            save = bool(args.get("save"))
            self.calib.close()
            self.calib = self._new_session(calib)
            source, loaded_from = ("loaded", name) if name is not None else ("uploaded", None)
            if save:
                path = await loop.run_in_executor(self._cpu, lambda: self.calib.save(self.cfg.calibration_path))
                self.calibration_saved_path = str(path)
                source, loaded_from = "file", None
            elif name == self.cfg.calibration_path.name:         # the file itself: as "revert"
                self.calibration_saved_path = str(self.cfg.calibration_path)
                source, loaded_from = "file", None
            self._apply_calibration(calib, source, loaded_from)
            return {"ok": True, "cameras": calib.device_ids, "saved": save, "file": name}
        if action == "apply":
            calib = self.calib.result()
            if calib is None:
                return {"ok": False, "error": "no calibration computed"}
            self._apply_calibration(calib, "wizard")
            self.calib_last = {"action": "apply", "ok": True}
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
                    # needs_confirm: the solve would drop phones of the calibration in use or replace
                    # its floor world by a provisional one; the dashboard asks first ("apply")
                    if res.get("ok") and not res.get("needs_confirm"):
                        self._apply_calibration(self.calib.result(), "wizard")
                elif action in ("floor", "floor_board"):
                    res = await loop.run_in_executor(self._cpu, self.calib.set_floor_from_board)
                    if res.get("ok"):
                        self._apply_calibration(self.calib.result(), "wizard")
                else:                                            # save
                    calib = self.calib.result()
                    if calib is None:
                        return {"ok": False, "error": "nothing to save: compute the extrinsics first"}
                    try:
                        path = await loop.run_in_executor(self._cpu, lambda: self.calib.save(self.cfg.calibration_path))
                    except RuntimeError as e:            # refused: recomputed intrinsics are not in the result yet
                        res = {"ok": False, "error": str(e)}
                    else:
                        saved = Calibration.load(path)
                        self.calibration_saved_path = str(path)
                        self._apply_calibration(saved, "file")
                        res = {"ok": True, "path": str(path), "cameras": saved.device_ids, "world": saved.world}
            except Exception as e:
                log.exception("calibration %s failed", action)
                res = {"ok": False, "error": str(e)}
            finally:
                self.calib_busy = None
        res = jsonable(res)
        self.calib_last = {"action": action, **res}
        return res

    def calibration_files(self) -> list[dict]:
        """``calibration.json`` and its backups, newest first (``GET /api/calibration/files``, the
        dashboard's Load control); reads every file, so call it off the event loop."""
        return saved_calibrations(self.cfg.calibration_path)

    def calibration_summary(self) -> dict:
        """Calibration in use (cameras for the 3D view frusta). ``source``: ``"file"`` (saved as
        ``calibration.json``), ``"wizard"`` (computed, not saved), ``"loaded"`` (a backup loaded
        from the dashboard, ``loaded_from``), ``"uploaded"`` (a document, e.g. the simulator's)."""
        calib = self.calibration
        out: dict[str, Any] = {"calibrated": calib is not None, "source": self.calibration_source,
                               "path": str(self.cfg.calibration_path), "saved_path": self.calibration_saved_path,
                               "loaded_from": self.calibration_loaded_from, "error": self.calibration_error}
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
        fname = str(name) if name else default_recording_name()
        if not fname.endswith(".kfrec"):
            fname += ".kfrec"
        if not _RECORDING_NAME.fullmatch(fname[:-len(".kfrec")]):
            return {"ok": False, "error": "invalid file name: use letters, digits, '.', '_' and '-' (no leading '.')"}
        rdir = self.cfg.recordings_dir
        path = rdir / fname
        if path.resolve().parent != rdir.resolve():
            return {"ok": False, "error": "invalid file name"}
        header = {"hub_id": self.hub_id, "hub_name": self.hub_name, "layout_id": self.layout.id,
                  "engine": self.cfg.engine.to_dict(), "output_fps": self.cfg.engine.output_fps,
                  "phones": {d: p.name for d, p in self.udp.phones.items()},
                  # replay starts from the live state: dashboard settings and every phone's clock sync
                  "settings": self.engine_settings(),
                  "clocks": {d: [list(x) for x in p.pong_log] for d, p in self.udp.phones.items() if p.pong_log}}
        try:
            self.recorder = RecordingWriter(path, header, self.engine.calibration)
        except OSError as e:
            return {"ok": False, "error": str(e)}
        self.recording_error = None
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
        if rec.error:
            self.recording_error = {"name": rec.path.name, "path": str(rec.path), "error": rec.error,
                                    "datagrams": rec.datagrams}
            return {"ok": False, "error": f"the recording may be incomplete: {rec.error}", "recording": rec.stats()}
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
        if cmd == "set_model":
            try:
                mid, note = self._check_model_choice(m.get("model_id"), "model_id")
            except ConfigError as e:
                return {"ok": False, "error": str(e)}
            self.cfg.phones.model_id = mid
            self.settings.model_id = mid
            self._save_settings()
            n = self.udp.send_config_all()
            log.info("model of all phones -> %s (%d phones)", mid, n)
            return {"ok": True, "model_id": mid, "phones": n, **({"warning": note} if note else {})}
        if cmd == "set_phone_config":
            did = normalize_device_id(m.get("device_id"))
            if did is None or did not in self.udp.phones:
                return {"ok": False, "error": "unknown phone"}
            new: dict[str, Any] = {}
            notes = []
            for k in PHONE_CONFIG_KEYS:            # validated before anything is stored
                v = m.get(k)
                if v is None:
                    continue
                if isinstance(v, str) and v == "":   # remove the override: the phone gets the global value
                    new[k] = None
                    continue
                try:
                    if k == "model_id":
                        new[k], note = self._check_model_choice(v, k)
                        if note:
                            notes.append(note)
                    else:
                        new[k] = check_phone_setting(k, v, self.layout.id)
                except ConfigError as e:
                    return {"ok": False, "error": str(e)}
            o = self.phone_overrides.setdefault(did, {})
            for k, v in new.items():
                if v is None:
                    o.pop(k, None)
                else:
                    o[k] = v
            if new:
                self.settings.phone_config.setdefault(did, {}).update(new)
                self._save_settings()
            sent = self.udp.send_config(self.udp.phones[did])
            return {"ok": True, "overrides": o, "sent": sent, **({"warning": "; ".join(notes)} if notes else {})}
        if cmd == "forget_phone":
            did = normalize_device_id(m.get("device_id"))
            return {"ok": bool(did) and self.udp.forget(did)}
        if cmd == "set_output":
            return await self._set_output(m)
        if cmd == "set_delay":
            v = m.get("ms")
            if v is None or v == "auto":
                delay = None
            else:
                delay = _finite(v)
                if delay is None:
                    return {"ok": False, "error": "ms must be a finite number of milliseconds, null or \"auto\""}
                delay = float(np.clip(delay, 0.0, 1000.0))
            self.settings.delay_ms = delay
            self._apply_engine_settings()
            self._save_settings()
            return {"ok": True, "delay_ms": self.settings.delay_ms}
        if cmd == "set_filter":
            st = _finite(m.get("strength", 1.0))
            if st is None:
                return {"ok": False, "error": "strength must be a finite number"}
            self.settings.filter_strength = float(np.clip(st, 0.1, 10.0))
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
            self._record(lambda rec, t: rec.event(cmd, t))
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

    async def _set_output(self, m: dict) -> dict:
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
        new: dict[str, Any] = {}
        for k in keys:                                   # validate everything before storing anything
            if k not in m or m[k] is None:
                continue
            cur = getattr(c, k)
            v = m[k]
            if isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
                    return {"ok": False, "error": f"{k} must be an integer"}
                v = int(v)
                if not 0 < v < 65536:
                    return {"ok": False, "error": "port out of range"}
            else:
                v = str(v).strip()
                if k in ("host", "subject") and not v:
                    return {"ok": False, "error": f"{k} must not be empty"}
            new[k] = v
        host, port = new.get("host", c.host), new.get("port", c.port)
        ip = None
        if new.get("enabled", c.enabled):
            try:      # never resolve per packet: a name is checked here, off the loop (3 s at most)
                ip = await resolve_ipv4_async(host, port, timeout_s=3.0)
            except OSError as e:
                return {"ok": False, "error": f"cannot resolve host {host!r}: {e}"}
        for k, v in new.items():
            setattr(c, k, v)
            store[k] = v
        self._make_outputs(which, ip)
        self._save_settings()
        return {"ok": True, which: config_to_dict(c)}

    # ================================================================== models
    def _check_model_choice(self, value: Any, where: str) -> tuple[str, str | None]:
        """Validate a model chosen in the dashboard (``set_model``, ``set_phone_config``): a model of
        the hub's model store or of the catalogue (``kifive-hub models list``) whose keypoint layout
        is the hub's. Returns ``(model_id, note)``, the note telling how to get a catalogue model
        that is not in the store yet; raises :class:`ConfigError`."""
        mid = check_phone_setting("model_id", value, self.layout.id, where)
        if not M.is_model_id(mid):
            raise ConfigError(f"{where}: invalid model id {mid!r}")
        meta = self.local_models.get(mid)
        if meta is not None:
            lay = meta.get("layout_id")
            if lay != self.layout.id:
                raise ConfigError(f"{where} {mid!r} outputs keypoint layout {lay} but the hub fuses layout "
                                  f"{self.layout.id}: set hub.layout_id = {lay} (and restart the hub) or choose a "
                                  f"layout-{self.layout.id} model")
            return mid, None
        if M.catalog_layout_id(mid) is None:
            raise ConfigError(f"{where}: unknown model {mid!r}: it is neither in the hub's model store "
                              f"({M.models_root(self.data_dir)}) nor in the catalogue")
        return mid, f"{mid} is not in the hub's model store yet: {self._model_fix(mid)}"

    def _model_fix(self, mid: str) -> str:
        """How to put model ``mid`` into the hub's model store."""
        base, prec = M.split_variant_id(mid)
        if base not in M.CATALOG:
            return f"copy its directory into {M.models_root(self.data_dir)}"
        if prec == "fp32":
            return f"{self._cli} models fetch {mid}"
        if base in self.local_models:
            return f"{self._cli} models quantize {base}"
        return f"{self._cli} models fetch {base}, then {self._cli} models quantize {base}"

    def _phone_label(self, device_id: str) -> str:
        ph = self.udp.phones.get(device_id)
        if ph is not None:
            return ph.name
        name = self.settings.phone_names.get(device_id) or self.phone_overrides.get(device_id, {}).get("name")
        return str(name) if name else device_id[-6:]

    def model_warnings(self) -> list[dict]:
        """Problems of the configured models (``[phones] model_id`` or the dashboard's model of all
        phones, and every per-phone model): not in the hub's model store (phones that do not have
        the model cannot load it), or a keypoint layout that is not the hub's. ``[{"level", "text"}]``."""
        users: dict[str, list[str]] = {self.cfg.phones.model_id: ["all phones"]}
        for did in sorted(self.phone_overrides):
            mid = self.phone_overrides[did].get("model_id")
            if isinstance(mid, str) and M.is_model_id(mid):
                users.setdefault(mid, []).append(self._phone_label(did))
        out: list[dict] = []
        for mid, who in users.items():
            meta = self.local_models.get(mid)
            if meta is None:
                out.append({"level": "warn", "text": f"model {mid} ({', '.join(who)}) is not in the hub's model store "
                                                     f"{M.models_root(self.data_dir)}: phones that do not have it cannot "
                                                     f"load it; {self._model_fix(mid)}"})
            elif meta.get("layout_id") != self.layout.id:
                out.append({"level": "bad", "text": f"model {mid} ({', '.join(who)}) outputs keypoint layout "
                                                    f"{meta.get('layout_id')} but the hub fuses layout {self.layout.id}: "
                                                    "its frames are not fused (phones.model_id / hub.layout_id)"})
        return out

    def _phone_model_warnings(self, ph: Phone) -> list[dict]:
        """Model problems a phone reports in STATUS (SPEC 4.3, 5.2): it needs the a16w8 variant of
        its model and the hub does not have it (its SoC has no fp16 on the NPU, or the fp32 model
        fell back to the CPU), or a model error (``model.error``: load / download failure, or why
        the NPU was not used)."""
        m = ph.model_status()
        want = self.phone_value(ph.device_id, "model_id", warn=False)
        base, prec = M.split_variant_id(want)
        running = m.get("precision") or (M.split_variant_id(m["id"])[1] if m.get("id") else "fp32")
        soc, err = ph.info.get("soc"), m.get("error")
        why = None
        if prec == "fp32" and running not in M.QUANTIZED_PRECISIONS:
            if M.soc_needs_quantized(soc):
                why = f"its NPU ({soc}) has no fp16, so fp32 models do not run on it"
            elif m.get("backend") == "cpu" and m.get("loaded") and err:
                why = f"{m.get('id') or want} failed on the NPU and runs on the CPU ({err})"
        if why is not None:
            try:
                vid = M.variant_id(base)
            except ValueError:
                vid = None
            if vid is not None and vid not in self.local_models:
                return [{"level": "warn", "text": f"needs the a16w8 model {vid}: {why}; the hub does not have it: "
                                                  f"{self._model_fix(vid)}"}]
        if err:
            where = " (runs on the CPU)" if m.get("backend") == "cpu" and m.get("loaded") else ""
            return [{"level": "warn", "text": f"model {m.get('id') or want}{where}: {err}"}]
        return []

    def models_state(self) -> dict:
        """The dashboard's Model choices: ``choices`` (the models in the hub's store, a16w8 variants
        and models of another keypoint layout labelled, plus configured models that are not in the
        store), the model of all phones and :meth:`model_warnings`."""
        local = self.local_models
        with_variant = {M.split_variant_id(mid)[0] for mid in local if M.split_variant_id(mid)[1] != "fp32"}
        choices = []
        for mid, meta in local.items():
            lay = meta.get("layout_id")
            base = meta.get("base_id") if isinstance(meta.get("base_id"), str) else None
            prec = meta.get("precision", "fp32")
            notes = [f"{prec} of {base}"] if base else (["+ a16w8"] if mid in with_variant else [])
            if lay != self.layout.id:
                notes.append(f"layout {lay}: needs hub.layout_id = {lay}")
            choices.append({"id": mid, "name": meta.get("name"), "layout_id": lay, "precision": prec, "base_id": base,
                            "local": True, "usable": lay == self.layout.id,
                            "label": mid + (f" ({'; '.join(notes)})" if notes else "")})
        configured = [self.cfg.phones.model_id] + [o.get("model_id") for o in self.phone_overrides.values()]
        for mid in dict.fromkeys(configured):
            if isinstance(mid, str) and mid not in local:
                choices.append({"id": mid, "name": None, "layout_id": M.catalog_layout_id(mid), "precision": None,
                                "base_id": None, "local": False, "usable": True, "label": f"{mid} (not on the hub)"})
        return {"model_id": self.cfg.phones.model_id, "layout_id": self.layout.id,
                "store": str(M.models_root(self.data_dir)), "choices": choices, "warnings": self.model_warnings()}

    def _log_model_warnings(self) -> None:
        """Log each model warning (configuration, online phones) once when it appears."""
        texts = [w["text"] for w in self.model_warnings()]
        for ph in self.udp.phones.values():
            if ph.online:
                texts += [f"phone {ph.name} ({ph.device_id}): {w['text']}" for w in self._phone_model_warnings(ph)]
        for t in texts:
            if t not in self._logged_warnings:
                log.warning("%s", t)
        self._logged_warnings = set(texts)

    async def _rescan_models(self) -> None:
        loop = asyncio.get_running_loop()
        found = await loop.run_in_executor(None, self._scan_models)
        if found is not None:
            self.local_models = found

    # ================================================================== state for the dashboard
    def _phone_warnings(self, ph: Phone, d: dict, fs: dict | None) -> list[dict]:
        """Problems of one phone for the dashboard: ``{"level": "bad" | "warn" | "info", "text"}``
        from its STATUS and the engine's per-phone FRAME statistics (SPEC 2.2, 5)."""
        out: list[dict] = []
        if fs is not None and fs.get("bad_time_recent"):
            out.append({"level": "bad", "text": "capture timestamps do not match the hub clock (camera timestamp "
                                                "source UNKNOWN not converted, or a clock jump): frames dropped"})
        lay = fs.get("layout_id") if fs is not None else None
        if lay is None:
            lay = ph.model_layout_id()
        if lay is not None and lay != self.layout.id:
            out.append({"level": "bad", "text": f"model layout {lay} does not match the hub layout {self.layout.id}: "
                                                "its frames are not fused (phones.model_id / hub.layout_id)"})
        if (d["camera"].get("timestamp_source") or "").upper() == "UNKNOWN":
            conv = d.get("ts_converted")
            if conv is False:
                out.append({"level": "warn", "text": "camera timestamp source UNKNOWN and the timestamps are not "
                                                     "converted to elapsedRealtime: update the kifive app"})
            else:
                out.append({"level": "info", "text": "camera timestamp source UNKNOWN" + (
                    ": timestamps converted to elapsedRealtime" if conv else "")})
        if fs is not None and fs.get("uncalibrated"):
            out.append({"level": "warn", "text": "needs calibration (resolution changed)" if fs.get("in_calibration")
                        else "not calibrated: not used for the pose"})
        out += self._phone_model_warnings(ph)
        if d.get("online"):
            out += phone_perf_warnings(d, fs, self.engine.buffers.delay.max_ns / 1e6)
        return out

    def _phone_json(self, ph: Phone, now: int, fusion: dict | None = None) -> dict:
        d = ph.to_json(now)
        d["fusion"] = fusion
        d["warnings"] = self._phone_warnings(ph, d, fusion)
        d["timing"] = phone_timing_summary(d)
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
        d["model_override"] = self.phone_overrides.get(ph.device_id, {}).get("model_id")
        d["model_wanted"] = self.phone_value(ph.device_id, "model_id", warn=False)
        return d

    def engine_state(self) -> dict:
        now = clock.now_ns()
        ticks = [t for t in self._tick_times if now - t <= 2e9]
        tick_hz = (len(ticks) - 1) / ((ticks[-1] - ticks[0]) / 1e9) if len(ticks) > 2 and ticks[-1] > ticks[0] else 0.0
        st = self.engine.stats()
        st.pop("swapped", None)
        p_step = _pct(self.step_ms, (50.0, 95.0))
        p_lat = _pct(self.latency_ms, (50.0, 95.0))
        p_late = _pct(self.tick_late_ms, (50.0, 99.0))
        res = self.latest_pose
        warnings = []
        if st.get("delay_limited") and st.get("delay_need_ms") is not None:
            warnings.append({"level": "warn", "text": f"output delay at its maximum ({st['delay_max_ms']:.0f} ms) but the "
                             f"phones need {st['delay_need_ms']:.0f} ms: late frames are held or bridged from fewer "
                             "phones (see the phone warnings; engine.delay_max_ms)"})
        return {**st, "warnings": warnings, "tick_hz": round(tick_hz, 2), "ticks": self.ticks, "poses": self.poses,
                "step_ms_p50": p_step[0], "step_ms_p95": p_step[1],
                "latency_ms_p50": p_lat[0], "latency_ms_p95": p_lat[1],
                "tick_late_ms_p50": p_late[0], "tick_late_ms_p99": p_late[1],
                "output_fps": self.cfg.engine.output_fps,
                "pose_age_ms": None if res is None else (now - res.timestamp_ns) / 1e6,
                "per_camera": {} if res is None else res.per_camera,
                "contacts": None if res is None else list(res.contacts),
                "settings": self.engine_settings()}

    def outputs_state(self) -> dict:
        ll, vm = self.cfg.outputs.livelink, self.cfg.outputs.vmc
        return {"livelink": {**config_to_dict(ll), "stats": None if self.livelink is None else self.livelink.stats()},
                "vmc": {**config_to_dict(vm), "stats": None if self.vmc is None else self.vmc.stats()},
                "errors": self.output_errors}

    def state(self) -> dict:
        """Full hub state (``GET /api/state``, WebSocket ``status``)."""
        now = clock.now_ns()
        phones = sorted(self.udp.phones.values(), key=lambda p: (not p.online, p.name.lower(), p.device_id))
        fusion = self.engine.device_stats(now)
        wiz = self.calib.status()
        wiz["busy"] = self.calib_busy
        wiz["last"] = self.calib_last
        wiz["capture"] = (self.collector.status(now) if self.collector is not None else self.last_collector)
        return jsonable({
            "type": "status",
            "hub": {"id": self.hub_id, "name": self.hub_name, "version": __version__,
                    "uptime_s": round((now - self.started_ns) / 1e9, 1), "mode": self.mode,
                    "udp_port": self.udp.port, "http_port": self.http_port, "data_dir": str(self.data_dir),
                    "config_path": None if self.cfg.config_path is None else str(self.cfg.config_path),
                    "layout_id": self.layout.id, "model_id": self.cfg.phones.model_id,
                    "time_ns": now},
            "phones": [self._phone_json(p, now, fusion.get(p.device_id)) for p in phones],
            "engine": self.engine_state(),
            "outputs": self.outputs_state(),
            "calibration": self.calibration_summary(),
            "models": self.models_state(),
            "wizard": wiz,
            "recording": None if self.recorder is None else self.recorder.stats(),
            "recording_error": self.recording_error,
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
        """Compact pose for the dashboard 3D view (strict JSON: non-finite values become null)."""
        valid = res.valid if res.valid is not None else np.isfinite(res.joints_w).all(axis=1)
        J = np.round(res.joints_w, 3)
        joints = [[float(x), float(y), float(z)] if ok else None for (x, y, z), ok in zip(J.tolist(), valid.tolist())]
        return jsonable({"type": "pose", "seq": self.pose_seq, "t": res.timestamp_ns / 1e9,
                "delay_ms": round(res.delay_ns / 1e6, 2),
                "bones": np.round(res.bone_global_pos, 3).tolist(),
                "bone_conf": np.round(self._bone_conf(res), 2).tolist(),
                "observed": None if res.bone_observed is None else res.bone_observed.astype(int).tolist(),
                "joints": joints, "jconf": np.round(res.joint_conf, 2).tolist(),
                "curves": {k: round(float(v), 3) for k, v in res.curves.items()},
                "contacts": [bool(res.contacts[0]), bool(res.contacts[1])]})

    # ================================================================== WebSocket push
    async def broadcast(self, text: str, *, skip_busy: bool = True) -> None:
        """Send ``text`` to every dashboard. With ``skip_busy`` a client whose previous send has not
        completed is skipped (its frames are dropped instead of queueing, and one slow client does
        not hold up the others)."""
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
        except Exception as e:
            # a stalled client is closed (the browser then reconnects) rather than silently
            # dropped from the push list while its socket stays open
            self.ws_clients.discard(ws)
            log.info("closing a dashboard WebSocket that stopped receiving: %s", type(e).__name__)
            self.spawn(self._close_ws(ws), name="kf-ws-close")
        finally:
            self._ws_busy.discard(id(ws))

    @staticmethod
    async def _close_ws(ws: Any) -> None:
        try:
            await asyncio.wait_for(ws.close(code=1011, message=b"too slow"), timeout=2.0)
        except Exception:
            pass

    async def _status_loop(self) -> None:
        period = 1.0 / float(self.cfg.web.status_hz)
        while True:
            await asyncio.sleep(period)
            if not self.ws_clients:
                continue
            try:
                text = json.dumps(self.state(), separators=(",", ":"), allow_nan=False)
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
                text = json.dumps(self.pose_message(res), separators=(",", ":"), allow_nan=False)
            except Exception:
                log.exception("pose serialisation failed")
                continue
            await self.broadcast(text)

    async def _housekeeping_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            self._record(lambda rec, t: rec.flush())
            if clock.now_ns() - self._models_scanned_ns >= MODEL_SCAN_INTERVAL_S * 1e9:
                self._models_scanned_ns = clock.now_ns()
                await self._rescan_models()
            self._log_model_warnings()
            # forget previews of phones that left long ago
            now = clock.now_ns()
            for did in list(self.previews):
                ph = self.udp.phones.get(did)
                if ph is None or not ph.online and now - ph.last_seen_ns > 600e9:
                    self.previews.pop(did, None)

    # ================================================================== misc
    def models_index(self) -> dict:
        return M.index_json(self.data_dir)

    def recordings(self) -> list[dict]:
        return list_recordings(self.cfg.recordings_dir)


def _finite(v: Any) -> float | None:
    """A number from a command (JSON): ``float(v)`` when finite, else ``None`` (NaN / inf / text)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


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
