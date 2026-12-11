"""Calibration wizard state machine driven by the dashboard / HTTP API (SPEC 9, hub-interfaces.md).

Steps: ``intrinsics`` -> ``extrinsics`` -> ``floor`` -> save (``idle`` = ignore uploads).

* :meth:`CalibrationSession.add_frame` is called for every calibration JPEG upload (``X-KF-Kind:
  calib``/``snapshot``) with the frame's effective capture time already converted to hub time
  and the upload's ``X-KF-Slot``. It returns immediately; decoding and ChArUco detection run in a
  thread pool. Each frame is tagged with the step that was active when it arrived. Frames are
  dropped (and counted) when more than ``max_pending`` are queued.
* Intrinsics views are selected online per phone (:class:`ViewSelector`: >= 12 corners, coverage
  grid 8x6 + pose diversity); :meth:`compute_intrinsics` runs ``calibrateCamera`` per phone.
  New intrinsics of a camera that is in the current result make the extrinsics stale, and
  :meth:`save` refuses until the extrinsics are computed again.
* :meth:`compute_extrinsics` groups the extrinsics-step detections of all phones (same upload
  slot within 40 ms, else 15 ms or still-board grouping, see :func:`group_synchronised`) and runs
  the multi-camera solver. When a calibration is already in use (loaded or computed before), the
  new solve is placed in its world through the phones that did not move and phones without new
  views keep their poses; otherwise the provisional world frame is camera 0 (level, oriented by
  the phone's upright rotation, 1.5 m high) until a floor is set. Starting a new extrinsics
  capture after a solve discards the frames of the previous capture.
* :meth:`set_floor_from_board` uses the floor-step detections (board lying on the floor, any
  number of frames per phone, no synchronisation needed because the board is static; entering
  the floor step discards older floor frames and only the most recent board placement counts);
  :meth:`set_floor_from_points` uses triangulated ankle/heel points from tracking.
* :meth:`save` writes ``data_dir/calibration.json`` atomically and keeps timestamped backups of
  the previous file in ``data_dir/calibration_backups/``; :func:`saved_calibrations` lists the
  file and its backups (the dashboard's *Load* control).
* :meth:`status` is a cheap JSON-able progress report (per camera counts, coverage, RMS, hints);
  the number of synchronised extrinsics groups is recounted in the thread pool after uploads.

All public methods are thread-safe. ``compute_*`` / ``set_floor_*`` are CPU-bound (up to a few
seconds) and should be called from a worker thread by an asyncio app.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import logging
import math
import os
import re
import shutil
import threading
from collections.abc import Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import clock
from .detect import BoardDetection, BoardDetector
from .extrinsics import (
    GROUP_TOLERANCE_NS,
    SLOT_TOLERANCE_NS,
    ExtrinsicsError,
    ExtrinsicsResult,
    SyncGroup,
    calibrate_extrinsics,
    estimate_static_board_pose,
    group_synchronised,
)
from .geometry import inv_T, make_T
from .intrinsics import (
    GRID,
    IntrinsicsError,
    IntrinsicsResult,
    ViewSelector,
    calibrate_intrinsics,
    camera_matrix_from_hint,
)
from .refine import RefineError, refine_with_keypoints
from .store import BoardConfig, Calibration, CameraCalib
from .world import (
    WorldFrameError,
    align_with_calibration,
    transform_calibration,
    up_hint_from_cameras,
    up_hint_from_upright,
    world_from_camera0,
    world_from_floor_board,
    world_from_floor_points,
)

__all__ = ["CalibrationSession", "STEPS", "BACKUP_DIR_NAME", "CALIBRATION_FILE_NAME", "saved_calibration_path",
           "saved_calibrations"]

log = logging.getLogger(__name__)

STEPS = ("idle", "intrinsics", "extrinsics", "floor")
CALIBRATION_FILE_NAME = "calibration.json"
BACKUP_DIR_NAME = "calibration_backups"
#: While uploads arrive, the extrinsics groups are recounted at most this often.
GROUP_COUNT_INTERVAL_S = 0.5


@dataclass
class _Frame:
    t_hub_ns: int
    step: str
    det: BoardDetection | None
    slot: int | None = None


@dataclass
class _Device:
    device_id: str
    name: str
    order: int
    image_size: tuple[int, int] | None = None
    K_hint: np.ndarray | None = None
    dist_hint: np.ndarray | None = None
    frames: list[_Frame] = field(default_factory=list)
    received: int = 0
    decoded: int = 0
    decode_failed: int = 0
    detected: int = 0
    dropped: int = 0
    selector: ViewSelector | None = None
    intrinsics: IntrinsicsResult | None = None
    intrinsics_error: str | None = None
    last_t_hub_ns: int | None = None
    last_corners: int = 0
    last_overlay: list[list[float]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    upright_deg: float | None = None


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _up_hint(calib: Calibration, upright: Mapping[str, float], points: np.ndarray) -> tuple[np.ndarray, str]:
    """Rough world "up" for fitting the floor to foot points, and where it came from."""
    if calib.world.get("method") in ("board_floor", "feet"):
        return np.array([0.0, 0.0, 1.0]), "world"
    up = up_hint_from_upright(calib.cameras, upright)
    if up is not None:
        return up, "upright"
    if calib.world.get("method") == "camera0" and calib.world.get("camera0_upright_deg") is not None:
        return np.array([0.0, 0.0, 1.0]), "camera0"
    return up_hint_from_cameras(calib.cameras, points), "cameras"


class CalibrationSession:
    """See module docstring."""

    def __init__(self, board: BoardConfig, data_dir: Path, executor: Executor | None = None, *,
                 initial: Calibration | None = None, group_tolerance_ns: int = GROUP_TOLERANCE_NS,
                 slot_tolerance_ns: int = SLOT_TOLERANCE_NS, max_pending: int = 64,
                 record_dir: Path | None = None, target_views: int = 25, min_views: int = 8,
                 floor_origin: str = "board_origin", board_thickness_m: float = 0.0,
                 provisional_camera_height_m: float = 1.5, max_backups: int = 20):
        self.board = BoardConfig.from_json(board.to_json())
        self.data_dir = Path(data_dir)
        self._own_executor = executor is None
        self._executor: Executor = executor or ThreadPoolExecutor(max_workers=max(1, min(4, os.cpu_count() or 1)),
                                                                   thread_name_prefix="kf-calib")
        self._detector = BoardDetector(self.board)
        self.group_tolerance_ns = int(group_tolerance_ns)
        self.slot_tolerance_ns = int(slot_tolerance_ns)
        self.max_pending = int(max_pending)
        self.record_dir = None if record_dir is None else Path(record_dir)
        self.target_views = int(target_views)
        self.min_views = int(min_views)
        self.floor_origin = floor_origin
        self.board_thickness_m = float(board_thickness_m)
        self.provisional_camera_height_m = float(provisional_camera_height_m)
        self.max_backups = int(max_backups)

        self._lock = threading.RLock()
        self._idle = threading.Condition(self._lock)
        self._pending = 0
        self._gen = {s: 0 for s in STEPS}
        self._step = "idle"
        self._devices: dict[str, _Device] = {}
        self._initial = copy.deepcopy(initial) if initial is not None else None
        self._calib: Calibration | None = copy.deepcopy(initial) if initial is not None else None
        self._ext: ExtrinsicsResult | None = None                   # solve of the current extrinsics frames
        self._ext_summary: dict | None = None
        self._intr_pending: set[str] = set()                        # new intrinsics not in the result yet
        self._floor_summary: dict | None = None
        self._refine_summary: dict | None = None
        self._last_error: str | None = None
        self._saved_path: str | None = None
        self._ext_version = 0                                       # bumped when the extrinsics frames change
        self._groups = (0, 0, 0, 0)          # (version, groups, still groups, slot groups) of the extrinsics frames
        self._grouping = False                                      # a group count is queued or running
        self._grouped_at = -math.inf                                # clock.now_s() when the last count started
        self._disp_cache: dict = {}                                 # corner displacements (group_synchronised)
        self._recorded_cameras = ""
        if self.record_dir is not None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            (self.record_dir / "board.json").write_text(json.dumps(self.board.to_json(), indent=2) + "\n")

    # ================================================================== frame intake
    def add_frame(self, device_id: str, t_hub_ns: int, jpeg: bytes, image_size: tuple[int, int] | None = None,
                  intrinsics_hint=None, *, name: str | None = None, distortion_hint=None, slot: int | None = None,
                  upright_deg: float | None = None) -> None:
        """Queue a calibration JPEG for decoding and detection (returns immediately).

        ``t_hub_ns``: effective capture time in hub time (SPEC 2.2). ``image_size``: the phone's
        configured size (checked against the decoded image). ``intrinsics_hint``:
        ``[fx, fy, cx, cy, s]`` from HELLO/STATUS (initial guess for calibrateCamera). ``slot``:
        the upload's hub-time slot (``X-KF-Slot``), ``None`` when the phone sent none.
        ``upright_deg``: the phone's ``upright_rotation_deg`` from STATUS (orients the provisional
        world and the floor-from-feet fit).
        """
        did = str(device_id).lower()
        with self._lock:
            dev = self._device(did, name)
            dev.received += 1
            theta = _finite(upright_deg)
            if theta is not None:
                dev.upright_deg = theta % 360.0
            if intrinsics_hint is not None:
                K = camera_matrix_from_hint(intrinsics_hint, image_size)
                if K is not None:
                    dev.K_hint = K
            if distortion_hint is not None:
                d = np.asarray(distortion_hint, np.float64).reshape(-1)
                if d.size >= 5 and np.all(np.isfinite(d[:5])):
                    dev.dist_hint = d[:5].copy()
            step = self._step
            if step == "idle":
                return
            if self._pending >= self.max_pending:
                dev.dropped += 1
                return
            self._pending += 1
            gen = self._gen[step]
        try:
            self._executor.submit(self._process, did, int(t_hub_ns), bytes(jpeg), step, gen, image_size,
                                  None if slot is None else int(slot))
        except RuntimeError:                                # executor shut down
            with self._lock:
                self._pending -= 1
                dev.dropped += 1
                self._idle.notify_all()

    def _device(self, did: str, name: str | None = None) -> _Device:
        dev = self._devices.get(did)
        if dev is None:
            cam = self._initial.by_device(did) if self._initial is not None else None
            # Camera order (and so the reference camera): the initial calibration's order first,
            # then first arrival.
            order = self._initial.device_ids.index(did) if cam is not None else 10_000 + len(self._devices)
            dev = _Device(device_id=did, name=name or (cam.name if cam else did), order=order)
            self._devices[did] = dev
        elif name:
            dev.name = name
        return dev

    def _process(self, did: str, t_hub_ns: int, jpeg: bytes, step: str, gen: int,
                 image_size: tuple[int, int] | None, slot: int | None) -> None:
        try:
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            det = None if img is None else self._detector.detect(img)
            if self.record_dir is not None and img is not None:
                self._record(did, t_hub_ns, jpeg, step, slot)
            with self._lock:
                if gen != self._gen[step]:
                    return                                   # step was reset while this frame was queued
                dev = self._device(did)
                if img is None:
                    dev.decode_failed += 1
                    return
                dev.decoded += 1
                size = (int(img.shape[1]), int(img.shape[0]))
                if image_size is not None and tuple(int(v) for v in image_size) != size:
                    self._note(dev, f"upload is {size[0]}x{size[1]} but the phone reported "
                                    f"{int(image_size[0])}x{int(image_size[1])}")
                if dev.image_size is not None and dev.image_size != size:
                    self._note(dev, f"resolution changed {dev.image_size[0]}x{dev.image_size[1]} -> "
                                    f"{size[0]}x{size[1]}: earlier frames discarded")
                    if any(f.step == "extrinsics" for f in dev.frames):
                        self._ext_frames_changed(removed=True)
                    dev.frames.clear()
                    dev.selector = None
                    dev.intrinsics = None
                    self._intr_pending.discard(did)
                if dev.image_size != size:
                    dev.image_size = size
                    dev.selector = None
                dev.last_t_hub_ns = t_hub_ns
                dev.last_corners = 0 if det is None else len(det)
                dev.last_overlay = [] if det is None else det.corners.round(2).tolist()
                if det is None:
                    return
                dev.detected += 1
                dev.frames.append(_Frame(t_hub_ns, step, det, slot))
                if step == "extrinsics":
                    self._ext_frames_changed()
                if step in ("intrinsics", "extrinsics"):
                    if dev.selector is None:
                        dev.selector = ViewSelector(size, GRID, K_guess=dev.K_hint)
                    dev.selector.consider(det)
        except Exception as e:                                # never let a bad upload kill the pool
            log.exception("calibration frame processing failed")
            with self._lock:
                self._last_error = f"frame processing failed: {e}"
        finally:
            with self._lock:
                self._pending -= 1
                self._kick_grouping()
                if self._pending == 0:
                    self._idle.notify_all()

    def _record(self, did: str, t_hub_ns: int, jpeg: bytes, step: str, slot: int | None) -> None:
        """Save an upload in the offline folder layout (see ``offline.py``); keeps ``cameras.json`` current."""
        d = self.record_dir / step / did
        d.mkdir(parents=True, exist_ok=True)
        (d / (f"{t_hub_ns}.jpg" if slot is None else f"slot{slot}_{t_hub_ns}.jpg")).write_bytes(jpeg)
        with self._lock:
            cams = {k: {"name": v.name,
                        "intrinsics_hint": None if v.K_hint is None else [v.K_hint[0, 0], v.K_hint[1, 1], v.K_hint[0, 2],
                                                                          v.K_hint[1, 2], 0.0],
                        "distortion_hint": None if v.dist_hint is None else v.dist_hint.tolist(),
                        "upright_deg": v.upright_deg}
                    for k, v in self._devices.items()}
            text = json.dumps(_jsonable(cams), indent=2) + "\n"
            if text == self._recorded_cameras:
                return
            self._recorded_cameras = text
            tmp = self.record_dir / f"cameras.json.{threading.get_ident()}.tmp"
            tmp.write_text(text)
            os.replace(tmp, self.record_dir / "cameras.json")

    def _note(self, dev: _Device, msg: str) -> None:
        log.info("calibration %s: %s", dev.device_id, msg)
        dev.messages.append(msg)
        del dev.messages[:-5]

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until all queued frames are processed and the extrinsics groups are counted;
        ``False`` on timeout."""
        deadline = None if timeout is None else clock.now_s() + timeout
        with self._idle:
            while True:
                self._kick_grouping(now=True)
                if self._pending == 0:
                    return True
                remaining = None if deadline is None else deadline - clock.now_s()
                if remaining is not None and remaining <= 0:
                    return False
                self._idle.wait(remaining)

    def close(self) -> None:
        """Shut down the thread pool if the session created it."""
        if self._own_executor:
            self._executor.shutdown(wait=True)

    # ================================================================== steps
    def set_step(self, step: str) -> None:
        """``"intrinsics"`` | ``"extrinsics"`` | ``"floor"`` | ``"idle"``.

        Entering ``"floor"`` from another step starts a new floor capture: earlier floor frames are
        discarded (the board is laid down anew). Entering ``"extrinsics"`` after the current
        extrinsics frames were solved starts a new capture as well, so frames from before a phone
        was moved are not mixed in; the computed result stays until the next compute.
        """
        if step not in STEPS:
            raise ValueError(f"unknown calibration step {step!r} (one of {', '.join(STEPS)})")
        with self._lock:
            if step != self._step:
                if step == "floor":
                    self._clear_frames("floor")
                elif step == "extrinsics" and self._ext is not None:
                    self._clear_frames("extrinsics")
                    self._ext = None
            self._step = step
            self._kick_grouping(now=True)

    @property
    def step(self) -> str:
        with self._lock:
            return self._step

    def reset(self, step: str | None = None) -> None:
        """Clear one step's frames and results (``None`` = everything; the result reverts to the
        initial calibration)."""
        with self._lock:
            if step is None:
                for s in STEPS:
                    self._gen[s] += 1
                self._devices.clear()
                self._calib = copy.deepcopy(self._initial)
                self._ext = None
                self._ext_summary = self._floor_summary = self._refine_summary = None
                self._intr_pending.clear()
                self._last_error = None
                self._step = "idle"
                self._ext_frames_changed(removed=True)
            elif step == "intrinsics":
                for dev in self._devices.values():
                    dev.intrinsics = None
                    dev.intrinsics_error = None
                self._clear_frames("intrinsics")
                self._intr_pending.clear()
            elif step == "extrinsics":
                self._clear_frames("extrinsics")
                self._ext = None
                self._ext_summary = self._floor_summary = self._refine_summary = None
                self._calib = copy.deepcopy(self._initial)
                self._intr_pending = {d for d, dev in self._devices.items()
                                      if dev.intrinsics is not None and self._intrinsics_differ(d, dev.intrinsics)}
            elif step == "floor":
                self._clear_frames("floor")
                self._floor_summary = None
            elif step != "idle":
                raise ValueError(f"unknown calibration step {step!r}")
            self._kick_grouping(now=True)

    def _clear_frames(self, step: str) -> None:
        """(Lock held.) Discard one step's frames, including those still queued for detection."""
        self._gen[step] += 1
        for dev in self._devices.values():
            dev.frames = [f for f in dev.frames if f.step != step]
            if step in ("intrinsics", "extrinsics"):
                self._rebuild_selector(dev)
        if step == "extrinsics":
            self._ext_frames_changed(removed=True)

    def _ext_frames_changed(self, removed: bool = False) -> None:
        """(Lock held.) The extrinsics frames changed: their groups must be recounted; after a
        removal the cached corner displacements are dropped as well."""
        self._ext_version += 1
        if removed:
            self._disp_cache = {}

    def _group(self, frames: dict, cache: dict) -> list[SyncGroup]:
        return group_synchronised(frames, self.group_tolerance_ns, slot_tolerance_ns=self.slot_tolerance_ns,
                                  cache=cache)

    def _kick_grouping(self, now: bool = False) -> None:
        """(Lock held.) Recount the extrinsics groups in the thread pool if the frames changed.

        One count at a time, and (unless ``now``) at most every :data:`GROUP_COUNT_INTERVAL_S`;
        new uploads, :meth:`status` and :meth:`flush` ask for the next one. Counted as pending
        work, so :meth:`flush` waits for it.
        """
        if self._grouping or self._groups[0] == self._ext_version:
            return
        if not now and clock.now_s() - self._grouped_at < GROUP_COUNT_INTERVAL_S:
            return
        self._grouping = True
        self._grouped_at = clock.now_s()
        self._pending += 1
        try:
            self._executor.submit(self._count_groups)
        except RuntimeError:                                # executor shut down
            self._grouping = False
            self._pending -= 1

    def _count_groups(self) -> None:
        with self._lock:
            version = self._ext_version
            frames = self._frames_for("extrinsics")
            cache = self._disp_cache
        try:
            groups = self._group(frames, cache) if any(frames.values()) else []
            counts = (len(groups), sum(g.static for g in groups), sum(g.slot is not None for g in groups))
        except Exception:                                    # never let a bad frame stop the counting
            log.exception("calibration grouping failed")
            counts = None
        with self._lock:
            self._groups = (version, *(self._groups[1:] if counts is None else counts))
            self._grouping = False
            self._kick_grouping()
            self._pending -= 1
            if self._pending == 0:
                self._idle.notify_all()

    def _rebuild_selector(self, dev: _Device) -> None:
        if dev.image_size is None:
            dev.selector = None
            return
        dev.selector = ViewSelector(dev.image_size, GRID, K_guess=dev.K_hint)
        for f in dev.frames:
            if f.step in ("intrinsics", "extrinsics") and f.det is not None:
                dev.selector.consider(f.det)

    # ================================================================== intrinsics
    def compute_intrinsics(self, device_id: str | None = None) -> dict:
        """Calibrate the intrinsics of one phone (or all phones with views). Returns
        ``{"ok": bool, "cameras": {device_id: result or {"error": ...}}}``."""
        self.flush()
        with self._lock:
            ids = [str(device_id).lower()] if device_id is not None else sorted(self._devices, key=lambda d: self._devices[d].order)
            jobs = []
            for did in ids:
                dev = self._devices.get(did)
                if dev is None:
                    jobs.append((did, None, None, None, None))
                    continue
                views = list(dev.selector.views) if dev.selector is not None else []
                jobs.append((did, views, dev.image_size, dev.K_hint, dev.dist_hint))
        out: dict[str, dict] = {}
        for did, views, size, K_hint, d_hint in jobs:
            if views is None:
                out[did] = {"error": "no frames from this phone"}
                continue
            try:
                res = calibrate_intrinsics(views, size, K_guess=K_hint, dist_guess=d_hint if K_hint is not None else None,
                                           min_views=self.min_views)
                out[did] = _jsonable(res.to_json())
                with self._lock:
                    dev = self._devices.get(did)
                    if dev is not None and dev.image_size == size:
                        dev.intrinsics, dev.intrinsics_error = res, None
                        if self._intrinsics_differ(did, res):
                            self._intr_pending.add(did)
                        else:
                            self._intr_pending.discard(did)
            except IntrinsicsError as e:
                out[did] = {"error": str(e)}
                with self._lock:
                    if did in self._devices:
                        self._devices[did].intrinsics_error = str(e)
        ok = bool(out) and all("error" not in v for v in out.values())
        return {"ok": ok, "cameras": out}

    def _intrinsics_differ(self, did: str, res: IntrinsicsResult) -> bool:
        """(Lock held.) The result has camera ``did`` with intrinsics other than ``res``."""
        cam = None if self._calib is None else self._calib.by_device(did)
        if cam is None:
            return False
        return (tuple(cam.image_size) != tuple(res.image_size) or not np.allclose(cam.K, res.K, rtol=0.0, atol=1e-9)
                or not np.allclose(cam.dist, np.ravel(res.dist)[:5], rtol=0.0, atol=1e-12))

    def _intrinsics_for(self, dev: _Device) -> tuple[np.ndarray, np.ndarray, float, str] | None:
        """Best available intrinsics for a phone: computed now > initial calibration (same size)."""
        if dev.intrinsics is not None and dev.intrinsics.image_size == dev.image_size:
            r = dev.intrinsics
            return r.K, r.dist, r.rms_px, "computed"
        if self._initial is not None:
            cam = self._initial.by_device(dev.device_id)
            if cam is not None and (dev.image_size is None or tuple(cam.image_size) == tuple(dev.image_size)):
                return cam.K, cam.dist, cam.intrinsics_rms_px, "initial"
        return None

    # ================================================================== extrinsics
    def _frames_for(self, step: str) -> dict[str, list[tuple[int, BoardDetection, int | None]]]:
        return {did: [(f.t_hub_ns, f.det, f.slot) for f in dev.frames if f.step == step and f.det is not None]
                for did, dev in self._devices.items()}

    def compute_extrinsics(self, ref_device: str | None = None, refine_intrinsics: bool = False,
                           auto_intrinsics: bool = True, merge: bool = True) -> dict:
        """Solve camera poses from the extrinsics-step frames (see module docstring).

        Phones without intrinsics are calibrated first from their selected views when
        ``auto_intrinsics``. With ``merge`` and a current result (a loaded or earlier calibration),
        the solve is placed in that result's world through the phones that did not move
        (:func:`align_with_calibration`) and its phones without new views are carried over.
        Returns a JSON-able summary (``ok``, per-camera RMS, groups, ``cameras_added`` /
        ``cameras_moved`` / ``cameras_carried_over`` / ``cameras_dropped``, ...); ``needs_confirm``
        is set when the result drops phones of the current result or replaces its floor world
        by a provisional one (``warning`` says why), so an app should not put it in use unasked.
        """
        self.flush()
        if auto_intrinsics:
            with self._lock:
                need = [d.device_id for d in self._devices.values()
                        if self._intrinsics_for(d) is None and any(f.step == "extrinsics" for f in d.frames)]
            for did in need:
                self.compute_intrinsics(did)
        with self._lock:
            frames = self._frames_for("extrinsics")
            devs = sorted((d for d in self._devices.values() if frames.get(d.device_id)), key=lambda d: d.order)
            intr, missing = {}, []
            for d in devs:
                v = self._intrinsics_for(d)
                if v is None:
                    missing.append(d.device_id)
                else:
                    intr[d.device_id] = v
            names = {d.device_id: d.name for d in self._devices.values()}
            sizes = {d.device_id: d.image_size for d in devs}
            upright = {d.device_id: d.upright_deg for d in devs}
            base = copy.deepcopy(self._calib) if merge and self._calib is not None and self._calib.cameras else None
            cache = self._disp_cache
        if missing:
            return self._fail("extrinsics", f"no intrinsics for {', '.join(missing)}: run the intrinsics step first")
        if len(devs) < 2:
            return self._fail("extrinsics", "need extrinsics frames from at least two phones")
        device_ids = [d.device_id for d in devs]
        if ref_device is not None and str(ref_device).lower() in device_ids:
            ref = str(ref_device).lower()
        else:
            ref = device_ids[0]
        groups = self._group({k: frames[k] for k in device_ids}, cache)
        try:
            ext = calibrate_extrinsics(groups, {k: (v[0], v[1]) for k, v in intr.items()}, device_ids=device_ids,
                                       ref=ref, refine_intrinsics=refine_intrinsics,
                                       names={d: names.get(d) or d for d in device_ids})
        except ExtrinsicsError as e:
            return self._fail("extrinsics", str(e), groups=len(groups))

        old_ids = [] if base is None else base.device_ids
        if base is not None:
            for c in base.cameras:
                names.setdefault(c.device_id, c.name)
        T_new = dict(zip(ext.device_ids, ext.T_cam_ref))
        T_world_ref, align = (None, None) if base is None else align_with_calibration(T_new, base)
        aligned = T_world_ref is not None
        if aligned:
            world = dict(base.world)
        else:
            theta = upright.get(ref)
            T_world_ref = world_from_camera0(np.eye(4), self.provisional_camera_height_m, theta or 0.0)
            world = {"method": "camera0", "floor_z": 0.0, "camera0_height_m": self.provisional_camera_height_m}
            if theta is not None:
                world["camera0_upright_deg"] = theta
        cams = {}
        for i, did in enumerate(ext.device_ids):
            T_cw = T_new[did] @ inv_T(T_world_ref)
            cams[did] = CameraCalib(device_id=did, name=names[did], image_size=sizes[did], K=ext.K[i], dist=ext.dist[i],
                                    R=T_cw[:3, :3], t=T_cw[:3, 3], intrinsics_rms_px=float(intr[did][2]),
                                    extrinsics_rms_px=float(ext.per_camera_rms_px[did]))
        carried = [c.device_id for c in base.cameras if c.device_id not in cams] if aligned else []
        for did in carried:
            cams[did] = copy.deepcopy(base.by_device(did))
        ids = ([d for d in old_ids if d in cams] + [d for d in ext.device_ids if d not in old_ids]) if aligned \
            else list(ext.device_ids)
        calib = Calibration(cameras=[cams[d] for d in ids], board=copy.deepcopy(self.board), world=world)

        dropped = [d for d in old_ids if d not in cams]
        moved = [] if align is None else align["moved"]
        world_reset = base is not None and not aligned and base.world.get("method") != "camera0"

        def label(dids: list[str]) -> str:
            return ", ".join(names.get(d) or d for d in dids)

        warnings = list(ext.warnings)                # views left out / cameras with few fitting views
        if align is not None and align["ambiguous"]:
            warnings.append(f"{label(align['common'])} no longer match the calibration in use and no two of them "
                            "agree, so it is unknown which phones moved: show the board to more phones that did not "
                            "move as well")
        if dropped:
            warnings.append(f"{label(dropped)} dropped (no views in this capture)")
        if world_reset:
            warnings.append(f"the {base.world.get('method')} world of the calibration in use is replaced by a "
                            "provisional one")
        if align is not None and align["single"]:
            warnings.append(f"placed in the existing world through {label(align['aligned_on'])} alone: if that phone "
                            "moved as well, capture the board with more phones")
        if moved:
            warnings.append(f"{label(moved)} moved since the calibration in use: new poses")
        with self._lock:
            stale = [d for d in carried if d in self._intr_pending]
        if stale:
            warnings.append(f"the new intrinsics of {label(stale)} are not used: no views of them in this capture")
        summary = _jsonable({"ok": True, **ext.to_json(), "groups": len(groups),
                             "static_groups": sum(1 for g in groups if g.static),
                             "slot_groups": sum(1 for g in groups if g.slot is not None),
                             "intrinsics_source": {k: v[3] for k, v in intr.items()},
                             "world_method": world["method"], "world_kept": aligned,
                             "aligned_on": [] if align is None else align["aligned_on"],
                             "cameras_added": [d for d in ext.device_ids if d not in old_ids],
                             "cameras_moved": moved, "cameras_carried_over": carried, "cameras_dropped": dropped,
                             "needs_confirm": bool(dropped) or world_reset,
                             **({"warning": "; ".join(warnings)} if warnings else {})})
        with self._lock:
            self._ext = ext
            self._ext_summary = summary
            self._intr_pending &= set(carried)            # solved phones use their new intrinsics
            self._calib = calib
            if not aligned:
                self._floor_summary = None
            self._refine_summary = None
            self._last_error = None
            has_floor = any(f.step == "floor" for d in self._devices.values() for f in d.frames)
        if has_floor:
            fl = self.set_floor_from_board()
            summary = {**summary, "floor": fl}
        return summary

    def _fail(self, what: str, msg: str, **extra) -> dict:
        with self._lock:
            self._last_error = f"{what}: {msg}"
            if what == "extrinsics":
                self._ext_summary = {"ok": False, "error": msg, **extra}
            elif what == "floor":
                self._floor_summary = {"ok": False, "error": msg, **extra}
        return {"ok": False, "error": msg, **extra}

    # ================================================================== world frame
    def set_floor_from_board(self) -> dict:
        """World frame from the floor-step detections (board lying flat, printed side up; when it was
        laid down in several places, the most recent placement)."""
        self.flush()
        with self._lock:
            calib = copy.deepcopy(self._calib)
            frames = self._frames_for("floor")
        if calib is None:
            return self._fail("floor", "no extrinsic calibration yet")
        obs, times = [], []
        for did, lst in frames.items():
            cam = calib.by_device(did)
            if cam is None or not lst:
                continue
            if lst[0][1].image_size != tuple(cam.image_size):
                continue
            c = calib.device_ids.index(did)
            for t, det, _ in lst:
                obs.append((c, det))
                times.append(t)
        if not obs:
            return self._fail("floor", "the floor board was not detected by any calibrated phone")
        K = [c.K for c in calib.cameras]
        D = [c.dist for c in calib.cameras]
        T_cw = [make_T(c.R, c.t) for c in calib.cameras]           # "ref" = the current world frame
        try:
            T_w_board, info = estimate_static_board_pose(obs, K, D, T_cw, times=times)
        except ExtrinsicsError as e:
            return self._fail("floor", str(e))
        T_new_old = world_from_floor_board(T_w_board, self.board, self.floor_origin, self.board_thickness_m)
        world = {"method": "board_floor", "floor_z": 0.0, "origin": self.floor_origin,
                 "board_thickness_m": self.board_thickness_m}
        new = transform_calibration(calib, T_new_old, world)
        heights = {c.device_id: float(c.center_w[2]) for c in new.cameras}
        summary = {"ok": True, "method": "board_floor", "rms_px": info["rms_px"], "views_used": info["views_used"],
                   "views_total": info["views_total"], "placements": info["placements"],
                   "cameras": [calib.cameras[i].device_id for i in info["cameras"]], "camera_heights_m": heights}
        warnings = []
        if info["placements"] > 1:
            warnings.append(f"the board was seen in {info['placements']} places: the most recent one is used "
                            f"({info['views_used']} of {info['views_total']} views); Reset clears older floor frames")
        elif info["views_used"] < 0.8 * info["views_total"]:
            warnings.append(f"only {info['views_used']} of {info['views_total']} views agree on the board pose: "
                            "did the board move?")
        if min(heights.values()) <= 0.0:
            warnings.append("a camera ended up below the floor: was the board lying printed side up?")
        if warnings:
            summary["warning"] = "; ".join(warnings)
        with self._lock:
            self._calib = new
            self._floor_summary = _jsonable(summary)
        return _jsonable(summary)

    def set_floor_from_points(self, foot_points_w: np.ndarray, foot_height_m: float = 0.0,
                              upright_deg: Mapping[str, float] | None = None) -> dict:
        """World frame from a plane fitted to ankle/heel points (current world coordinates, metres).

        The fit needs a rough "up": the current world's +Z after a floor step, otherwise the
        phones' upright rotations (``upright_deg``: ``{device_id: upright_rotation_deg}`` from
        STATUS, added to those received with uploads).
        """
        with self._lock:
            calib = copy.deepcopy(self._calib)
            upright = {d.device_id: d.upright_deg for d in self._devices.values() if d.upright_deg is not None}
        for did, v in (upright_deg or {}).items():
            theta = _finite(v)
            if theta is not None:
                upright[str(did).lower()] = theta % 360.0
        if calib is None:
            return self._fail("floor", "no calibration yet")
        pts = np.asarray(foot_points_w, np.float64).reshape(-1, 3)
        up, hint = _up_hint(calib, upright, pts)
        try:
            origin = "keep" if calib.world.get("method") == "board_floor" else "centroid"
            T_new_old, info = world_from_floor_points(pts, up, origin=origin, foot_height_m=foot_height_m)
        except WorldFrameError as e:
            return self._fail("floor", str(e))
        world = {"method": "feet", "floor_z": 0.0, "foot_height_m": float(foot_height_m)}
        new = transform_calibration(calib, T_new_old, world)
        summary = _jsonable({"ok": True, "method": "feet", "up_hint": hint, **info,
                             "camera_heights_m": {c.device_id: float(c.center_w[2]) for c in new.cameras}})
        with self._lock:
            self._calib = new
            self._floor_summary = summary
        return summary

    # ================================================================== keypoint refinement
    def refine_from_keypoints(self, keypoints: np.ndarray, conf: np.ndarray | None = None, **kwargs) -> dict:
        """Optional: refine the current calibration from synchronised body keypoints
        (``(C, F, J, 2|3)`` in the order of ``result().cameras``); see :func:`refine_with_keypoints`."""
        with self._lock:
            calib = copy.deepcopy(self._calib)
        if calib is None:
            return {"ok": False, "error": "no calibration yet"}
        try:
            res = refine_with_keypoints(calib, keypoints, conf, **kwargs)
        except RefineError as e:
            return {"ok": False, "error": str(e)}
        summary = _jsonable({"ok": True, **res.to_json()})
        with self._lock:
            self._calib = res.calibration
            self._refine_summary = summary
        return summary

    # ================================================================== results
    def result(self) -> Calibration | None:
        """The current calibration (a copy), or ``None``."""
        with self._lock:
            return copy.deepcopy(self._calib)

    def save(self, path: Path | None = None, force: bool = False) -> Path:
        """Write the current calibration (default ``data_dir/calibration.json``); an existing file is
        first copied to ``data_dir/calibration_backups/calibration-<UTC time>.json``.

        Raises ``RuntimeError`` (unless ``force``) while intrinsics computed in this session are not
        in the result: saving would silently keep the old ones.
        """
        with self._lock:
            calib = copy.deepcopy(self._calib)
            stale = [self._devices[d].name for d in sorted(self._intr_pending, key=lambda d: self._devices[d].order)]
        if calib is None:
            raise RuntimeError("nothing to save: no calibration has been computed")
        if stale and not force:
            raise RuntimeError(f"the intrinsics of {', '.join(stale)} were recomputed but the calibration still has "
                               "the old ones: compute the extrinsics again (or reset the intrinsics step to keep the "
                               "old ones)")
        path = Path(path) if path is not None else self.data_dir / CALIBRATION_FILE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            bdir = path.parent / BACKUP_DIR_NAME
            bdir.mkdir(parents=True, exist_ok=True)
            # never overwrite an earlier backup: the wall clock can return the same time twice
            # (15.6 ms steps on Windows with Python < 3.13); a later save still sorts later
            t = _dt.datetime.now(_dt.timezone.utc)
            while (dest := bdir / f"{path.stem}-{t.strftime('%Y%m%dT%H%M%S.%fZ')}{path.suffix}").exists():
                t += _dt.timedelta(microseconds=1)
            shutil.copy2(path, dest)
            backups = sorted(bdir.glob(f"{path.stem}-*{path.suffix}"))
            for old in backups[: max(0, len(backups) - self.max_backups)]:
                try:
                    old.unlink()
                except OSError:
                    pass
        calib.created = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        calib.save(path)
        with self._lock:
            self._saved_path = str(path)
        return path

    def overlay(self, device_id: str) -> dict:
        """Corners of the phone's latest detection (for drawing on the dashboard preview)."""
        with self._lock:
            dev = self._devices.get(str(device_id).lower())
            if dev is None:
                return {"device_id": device_id, "corners": []}
            return {"device_id": dev.device_id, "t_hub_ns": dev.last_t_hub_ns, "corners": list(dev.last_overlay),
                    "image_size": None if dev.image_size is None else list(dev.image_size)}

    def status(self) -> dict:
        """JSON-able progress for the dashboard (cheap: the extrinsics group counts are those of the
        last count in the thread pool, which follows new uploads within a fraction of a second)."""
        with self._lock:
            cams = {}
            for dev in sorted(self._devices.values(), key=lambda d: d.order):
                sel = dev.selector
                counts = sel.coverage_counts() if sel is not None else np.zeros((GRID[1], GRID[0]), int)
                cov = float(np.count_nonzero(counts)) / counts.size
                by_step = {s: sum(1 for f in dev.frames if f.step == s) for s in ("intrinsics", "extrinsics", "floor")}
                intr = dev.intrinsics.to_json() if dev.intrinsics is not None else None
                if intr is not None:
                    intr.pop("K", None)
                cam = self._calib.by_device(dev.device_id) if self._calib is not None else None
                hints = []
                n_views = len(sel) if sel is not None else 0
                if self._step == "intrinsics":
                    if n_views < self.target_views:
                        hints.append(f"{n_views}/{self.target_views} views: keep moving the board")
                    border = [counts[0, :].any(), counts[-1, :].any(), counts[:, 0].any(), counts[:, -1].any()]
                    if n_views >= 5 and not all(border):
                        hints.append("bring the board close to the image edges and corners")
                    if dev.last_t_hub_ns is not None and dev.last_corners == 0:
                        hints.append("board not detected in the latest frame")
                if dev.intrinsics is not None:
                    rel = dev.intrinsics.std.get("fx", 0.0) / max(dev.intrinsics.K[0, 0], 1e-9)
                    if rel > 0.003:
                        hints.append(f"focal length uncertain (+-{100 * rel:.1f} %): add close-up views with the "
                                     "board tilted 30-50 deg")
                cams[dev.device_id] = {
                    "name": dev.name,
                    "image_size": None if dev.image_size is None else list(dev.image_size),
                    "received": dev.received, "decoded": dev.decoded, "decode_failed": dev.decode_failed,
                    "detected": dev.detected, "dropped": dev.dropped, "frames": by_step,
                    "views_selected": n_views, "views_target": self.target_views,
                    "coverage": cov, "coverage_grid": counts.tolist(),
                    "selector_rejected": dict(sel.rejected) if sel is not None else {},
                    "intrinsics": intr, "intrinsics_error": dev.intrinsics_error,
                    "intrinsics_rms_px": None if intr is None else intr["rms_px"],
                    "extrinsics_rms_px": None if cam is None else cam.extrinsics_rms_px,
                    "intrinsics_not_in_result": dev.device_id in self._intr_pending,
                    "has_hint": dev.K_hint is not None, "upright_deg": dev.upright_deg,
                    "last": {"t_hub_ns": dev.last_t_hub_ns, "corners": dev.last_corners},
                    "hints": hints, "messages": list(dev.messages),
                }
            self._kick_grouping()
            _, n_groups, n_static, n_slot = self._groups
            calib = self._calib
            return _jsonable({
                "step": self._step,
                "board": self.board.to_json(),
                "pending": self._pending,
                "cameras": cams,
                "extrinsics": {**(self._ext_summary or {}), "groups_available": n_groups, "static_groups": n_static,
                               "slot_groups": n_slot, "stale": bool(self._intr_pending)},
                "floor": self._floor_summary,
                "refine": self._refine_summary,
                "world": None if calib is None else dict(calib.world),
                "ready": calib is not None,
                "result_cameras": [] if calib is None else [c.device_id for c in calib.cameras],
                "saved_path": self._saved_path,
                "error": self._last_error,
            })


# ============================================================================================
# saved calibrations (calibration.json and its backups)
# ============================================================================================


def _backup_pattern(path: Path) -> re.Pattern:
    """File names :meth:`CalibrationSession.save` gives the backups of ``path``."""
    return re.compile(re.escape(path.stem) + r"-[0-9]{8}T[0-9]{6}(?:\.[0-9]{1,6})?Z" + re.escape(path.suffix))


def saved_calibration_path(path: Path, name: str) -> Path | None:
    """The file behind ``name`` of :func:`saved_calibrations`: ``path.name`` (the calibration
    file itself) or ``calibration_backups/<backup file name>``; ``None`` for any other name or a
    file that does not exist (no other file can be reached this way)."""
    path = Path(path)
    if not isinstance(name, str):
        return None
    if name == path.name:
        p = path
    else:
        head, sep, fname = name.partition("/")
        if head != BACKUP_DIR_NAME or not sep or not _backup_pattern(path).fullmatch(fname):
            return None
        p = path.parent / BACKUP_DIR_NAME / fname
    return p if p.is_file() else None


def saved_calibrations(path: Path) -> list[dict]:
    """The calibration file ``path`` (``calibration.json``) followed by its backups in
    ``calibration_backups/``, newest first. Each entry: ``name`` (for
    :func:`saved_calibration_path`), ``kind`` (``"current"`` | ``"backup"``), ``created`` (the
    document's save time, UTC ISO 8601), ``modified`` (file time, UTC), ``bytes``, ``cameras``,
    ``device_ids``, ``names``, ``world`` (method) and ``error`` (a file that does not load)."""
    path = Path(path)
    files: list[tuple[str, str, Path]] = []
    if path.is_file():
        files.append((path.name, "current", path))
    bdir = path.parent / BACKUP_DIR_NAME
    if bdir.is_dir():
        pat = _backup_pattern(path)
        backups = sorted((p for p in bdir.iterdir() if pat.fullmatch(p.name) and p.is_file()),
                         key=lambda p: p.name, reverse=True)
        files += [(f"{BACKUP_DIR_NAME}/{p.name}", "backup", p) for p in backups]
    out = []
    for name, kind, p in files:
        entry: dict[str, Any] = {"name": name, "kind": kind, "created": None, "modified": None, "bytes": None,
                                 "cameras": None, "device_ids": [], "names": [], "world": None, "error": None}
        try:
            st = p.stat()
            entry["bytes"] = st.st_size
            entry["modified"] = _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            calib = Calibration.load(p)
        except (OSError, ValueError, TypeError, KeyError) as e:
            entry["error"] = str(e) or type(e).__name__
        else:
            entry.update(created=calib.created or None, cameras=len(calib.cameras), device_ids=calib.device_ids,
                         names=[c.name for c in calib.cameras], world=calib.world.get("method"))
        out.append(entry)
    return out
