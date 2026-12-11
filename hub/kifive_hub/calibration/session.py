"""Calibration wizard state machine driven by the dashboard / HTTP API (SPEC 9, hub-interfaces.md).

Steps: ``intrinsics`` -> ``extrinsics`` -> ``floor`` -> save (``idle`` = ignore uploads).

* :meth:`CalibrationSession.add_frame` is called for every calibration JPEG upload (``X-KF-Kind:
  calib``/``snapshot``) with the frame's effective capture time already converted to hub time. It
  returns immediately; decoding and ChArUco detection run in a thread pool. Each frame is tagged
  with the step that was active when it arrived. Frames are dropped (and counted) when more than
  ``max_pending`` are queued.
* Intrinsics views are selected online per phone (:class:`ViewSelector`: >= 12 corners, coverage
  grid 8x6 + pose diversity); :meth:`compute_intrinsics` runs ``calibrateCamera`` per phone.
* :meth:`compute_extrinsics` groups the extrinsics-step detections of all phones by hub time
  (15 ms, plus still-board grouping, see :func:`group_synchronised`) and runs the multi-camera
  solver; the provisional world frame is camera 0 (level, 1.5 m high) until a floor is set.
* :meth:`set_floor_from_board` uses the floor-step detections (board lying on the floor, any
  number of frames per phone, no synchronisation needed because the board is static);
  :meth:`set_floor_from_points` uses triangulated ankle/heel points from tracking.
* :meth:`save` writes ``data_dir/calibration.json`` atomically and keeps timestamped backups of
  the previous file in ``data_dir/calibration_backups/``.
* :meth:`status` is a JSON-able progress report (per camera counts, coverage, RMS, hints).

All public methods are thread-safe. ``compute_*`` / ``set_floor_*`` are CPU-bound (up to a few
seconds) and should be called from a worker thread by an asyncio app.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import logging
import os
import shutil
import threading
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detect import BoardDetection, BoardDetector
from .extrinsics import (
    GROUP_TOLERANCE_NS,
    ExtrinsicsError,
    ExtrinsicsResult,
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
    transform_calibration,
    up_hint_from_cameras,
    world_from_camera0,
    world_from_floor_board,
    world_from_floor_points,
)

__all__ = ["CalibrationSession", "STEPS", "BACKUP_DIR_NAME", "CALIBRATION_FILE_NAME"]

log = logging.getLogger(__name__)

STEPS = ("idle", "intrinsics", "extrinsics", "floor")
CALIBRATION_FILE_NAME = "calibration.json"
BACKUP_DIR_NAME = "calibration_backups"


@dataclass
class _Frame:
    t_hub_ns: int
    step: str
    det: BoardDetection | None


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


class CalibrationSession:
    """See module docstring."""

    def __init__(self, board: BoardConfig, data_dir: Path, executor: Executor | None = None, *,
                 initial: Calibration | None = None, group_tolerance_ns: int = GROUP_TOLERANCE_NS,
                 max_pending: int = 64, record_dir: Path | None = None, target_views: int = 25,
                 min_views: int = 8, floor_origin: str = "board_origin", board_thickness_m: float = 0.0,
                 provisional_camera_height_m: float = 1.5, max_backups: int = 20):
        self.board = BoardConfig.from_json(board.to_json())
        self.data_dir = Path(data_dir)
        self._own_executor = executor is None
        self._executor: Executor = executor or ThreadPoolExecutor(max_workers=max(1, min(4, os.cpu_count() or 1)),
                                                                   thread_name_prefix="kf-calib")
        self._detector = BoardDetector(self.board)
        self.group_tolerance_ns = int(group_tolerance_ns)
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
        self._ext: ExtrinsicsResult | None = None
        self._ext_summary: dict | None = None
        self._ext_stale = False
        self._floor_summary: dict | None = None
        self._refine_summary: dict | None = None
        self._last_error: str | None = None
        self._saved_path: str | None = None
        self._groups_cache: tuple[int, int, int] | None = None     # (version, groups, static groups)
        self._version = 0
        self._recorded_cameras = ""
        if self.record_dir is not None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            (self.record_dir / "board.json").write_text(json.dumps(self.board.to_json(), indent=2) + "\n")

    # ================================================================== frame intake
    def add_frame(self, device_id: str, t_hub_ns: int, jpeg: bytes, image_size: tuple[int, int] | None = None,
                  intrinsics_hint=None, *, name: str | None = None, distortion_hint=None) -> None:
        """Queue a calibration JPEG for decoding and detection (returns immediately).

        ``t_hub_ns``: effective capture time in hub time (SPEC 2.2). ``image_size``: the phone's
        configured size (checked against the decoded image). ``intrinsics_hint``:
        ``[fx, fy, cx, cy, s]`` from HELLO/STATUS (initial guess for calibrateCamera).
        """
        did = str(device_id).lower()
        with self._lock:
            dev = self._device(did, name)
            dev.received += 1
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
            self._executor.submit(self._process, did, int(t_hub_ns), bytes(jpeg), step, gen, image_size)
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
                 image_size: tuple[int, int] | None) -> None:
        try:
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            det = None if img is None else self._detector.detect(img)
            if self.record_dir is not None and img is not None:
                self._record(did, t_hub_ns, jpeg, step)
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
                    dev.frames.clear()
                    dev.selector = None
                    dev.intrinsics = None
                if dev.image_size != size:
                    dev.image_size = size
                    dev.selector = None
                dev.last_t_hub_ns = t_hub_ns
                dev.last_corners = 0 if det is None else len(det)
                dev.last_overlay = [] if det is None else det.corners.round(2).tolist()
                if det is None:
                    return
                dev.detected += 1
                dev.frames.append(_Frame(t_hub_ns, step, det))
                self._version += 1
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
                if self._pending == 0:
                    self._idle.notify_all()

    def _record(self, did: str, t_hub_ns: int, jpeg: bytes, step: str) -> None:
        """Save an upload in the offline folder layout (see ``offline.py``); keeps ``cameras.json`` current."""
        d = self.record_dir / step / did
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{t_hub_ns}.jpg").write_bytes(jpeg)
        with self._lock:
            cams = {k: {"name": v.name,
                        "intrinsics_hint": None if v.K_hint is None else [v.K_hint[0, 0], v.K_hint[1, 1], v.K_hint[0, 2],
                                                                          v.K_hint[1, 2], 0.0],
                        "distortion_hint": None if v.dist_hint is None else v.dist_hint.tolist()}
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
        """Wait until all queued frames are processed; ``False`` on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._idle:
            while self._pending > 0:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._idle.wait(remaining)
        return True

    def close(self) -> None:
        """Shut down the thread pool if the session created it."""
        if self._own_executor:
            self._executor.shutdown(wait=True)

    # ================================================================== steps
    def set_step(self, step: str) -> None:
        """``"intrinsics"`` | ``"extrinsics"`` | ``"floor"`` | ``"idle"``."""
        if step not in STEPS:
            raise ValueError(f"unknown calibration step {step!r} (one of {', '.join(STEPS)})")
        with self._lock:
            self._step = step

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
                self._ext_stale = False
                self._last_error = None
                self._step = "idle"
            elif step == "intrinsics":
                self._gen[step] += 1
                for dev in self._devices.values():
                    dev.frames = [f for f in dev.frames if f.step != "intrinsics"]
                    dev.selector = None
                    dev.intrinsics = None
                    dev.intrinsics_error = None
                    self._rebuild_selector(dev)
            elif step == "extrinsics":
                self._gen[step] += 1
                for dev in self._devices.values():
                    dev.frames = [f for f in dev.frames if f.step != "extrinsics"]
                    self._rebuild_selector(dev)
                self._ext = None
                self._ext_summary = self._floor_summary = self._refine_summary = None
                self._ext_stale = False
                self._calib = copy.deepcopy(self._initial)
            elif step == "floor":
                self._gen[step] += 1
                for dev in self._devices.values():
                    dev.frames = [f for f in dev.frames if f.step != "floor"]
                self._floor_summary = None
            elif step != "idle":
                raise ValueError(f"unknown calibration step {step!r}")
            self._version += 1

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
                        if self._ext is not None and did in self._ext.device_ids:
                            self._ext_stale = True
            except IntrinsicsError as e:
                out[did] = {"error": str(e)}
                with self._lock:
                    if did in self._devices:
                        self._devices[did].intrinsics_error = str(e)
        ok = bool(out) and all("error" not in v for v in out.values())
        return {"ok": ok, "cameras": out}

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
    def _frames_for(self, step: str) -> dict[str, list[tuple[int, BoardDetection]]]:
        return {did: [(f.t_hub_ns, f.det) for f in dev.frames if f.step == step and f.det is not None]
                for did, dev in self._devices.items()}

    def compute_extrinsics(self, ref_device: str | None = None, refine_intrinsics: bool = False,
                           auto_intrinsics: bool = True) -> dict:
        """Solve camera poses from the extrinsics-step frames (see module docstring).

        Phones without intrinsics are calibrated first from their selected views when
        ``auto_intrinsics``. Returns a JSON-able summary (``ok``, per-camera RMS, groups, ...).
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
            names = {d.device_id: d.name for d in devs}
            sizes = {d.device_id: d.image_size for d in devs}
        if missing:
            return self._fail("extrinsics", f"no intrinsics for {', '.join(missing)}: run the intrinsics step first")
        if len(devs) < 2:
            return self._fail("extrinsics", "need extrinsics frames from at least two phones")
        device_ids = [d.device_id for d in devs]
        if ref_device is not None and str(ref_device).lower() in device_ids:
            ref = str(ref_device).lower()
        else:
            ref = device_ids[0]
        groups = group_synchronised({k: frames[k] for k in device_ids}, self.group_tolerance_ns)
        try:
            ext = calibrate_extrinsics(groups, {k: (v[0], v[1]) for k, v in intr.items()}, device_ids=device_ids,
                                       ref=ref, refine_intrinsics=refine_intrinsics)
        except ExtrinsicsError as e:
            return self._fail("extrinsics", str(e), groups=len(groups))
        T_world_ref = world_from_camera0(np.eye(4), self.provisional_camera_height_m)
        cams = []
        for i, did in enumerate(ext.device_ids):
            T_cw = ext.T_cam_ref[i] @ inv_T(T_world_ref)
            cams.append(CameraCalib(device_id=did, name=names[did], image_size=sizes[did], K=ext.K[i], dist=ext.dist[i],
                                    R=T_cw[:3, :3], t=T_cw[:3, 3], intrinsics_rms_px=float(intr[did][2]),
                                    extrinsics_rms_px=float(ext.per_camera_rms_px[did])))
        calib = Calibration(cameras=cams, board=copy.deepcopy(self.board),
                            world={"method": "camera0", "floor_z": 0.0,
                                   "camera0_height_m": self.provisional_camera_height_m})
        summary = _jsonable({"ok": True, **ext.to_json(), "groups": len(groups),
                             "static_groups": sum(1 for g in groups if g.static),
                             "intrinsics_source": {k: v[3] for k, v in intr.items()}})
        with self._lock:
            self._ext = ext
            self._ext_summary = summary
            self._ext_stale = False
            self._calib = calib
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
        """World frame from the floor-step detections (board lying flat, printed side up)."""
        self.flush()
        with self._lock:
            calib = copy.deepcopy(self._calib)
            frames = self._frames_for("floor")
        if calib is None:
            return self._fail("floor", "no extrinsic calibration yet")
        obs, cam_ids = [], []
        for did, lst in frames.items():
            cam = calib.by_device(did)
            if cam is None or not lst:
                continue
            if lst[0][1].image_size != tuple(cam.image_size):
                continue
            c = [c.device_id for c in calib.cameras].index(did)
            for _, det in lst:
                obs.append((c, det))
            cam_ids.append(did)
        if not obs:
            return self._fail("floor", "the floor board was not detected by any calibrated phone")
        K = [c.K for c in calib.cameras]
        D = [c.dist for c in calib.cameras]
        T_cw = [make_T(c.R, c.t) for c in calib.cameras]           # "ref" = the current world frame
        try:
            T_w_board, info = estimate_static_board_pose(obs, K, D, T_cw)
        except ExtrinsicsError as e:
            return self._fail("floor", str(e))
        T_new_old = world_from_floor_board(T_w_board, self.board, self.floor_origin, self.board_thickness_m)
        world = {"method": "board_floor", "floor_z": 0.0, "origin": self.floor_origin,
                 "board_thickness_m": self.board_thickness_m}
        new = transform_calibration(calib, T_new_old, world)
        heights = {c.device_id: float(c.center_w[2]) for c in new.cameras}
        summary = {"ok": True, "method": "board_floor", "rms_px": info["rms_px"], "views_used": info["views_used"],
                   "views_total": info["views_total"], "cameras": [calib.cameras[i].device_id for i in info["cameras"]],
                   "camera_heights_m": heights}
        if min(heights.values()) <= 0.0:
            summary["warning"] = "a camera ended up below the floor: was the board lying printed side up?"
        with self._lock:
            self._calib = new
            self._floor_summary = _jsonable(summary)
        return _jsonable(summary)

    def set_floor_from_points(self, foot_points_w: np.ndarray, foot_height_m: float = 0.0) -> dict:
        """World frame from a plane fitted to ankle/heel points (current world coordinates, metres)."""
        with self._lock:
            calib = copy.deepcopy(self._calib)
        if calib is None:
            return self._fail("floor", "no calibration yet")
        pts = np.asarray(foot_points_w, np.float64).reshape(-1, 3)
        try:
            up = up_hint_from_cameras(calib.cameras, pts)
            origin = "keep" if calib.world.get("method") == "board_floor" else "centroid"
            T_new_old, info = world_from_floor_points(pts, up, origin=origin, foot_height_m=foot_height_m)
        except WorldFrameError as e:
            return self._fail("floor", str(e))
        world = {"method": "feet", "floor_z": 0.0, "foot_height_m": float(foot_height_m)}
        new = transform_calibration(calib, T_new_old, world)
        summary = _jsonable({"ok": True, "method": "feet", **info,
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

    def save(self, path: Path | None = None) -> Path:
        """Write the current calibration (default ``data_dir/calibration.json``); an existing file is
        first copied to ``data_dir/calibration_backups/calibration-<UTC time>.json``."""
        calib = self.result()
        if calib is None:
            raise RuntimeError("nothing to save: no calibration has been computed")
        path = Path(path) if path is not None else self.data_dir / CALIBRATION_FILE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            bdir = path.parent / BACKUP_DIR_NAME
            bdir.mkdir(parents=True, exist_ok=True)
            stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            shutil.copy2(path, bdir / f"{path.stem}-{stamp}{path.suffix}")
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

    def _group_counts(self) -> tuple[int, int]:
        if self._groups_cache is not None and self._groups_cache[0] == self._version:
            return self._groups_cache[1], self._groups_cache[2]
        frames = self._frames_for("extrinsics")
        groups = group_synchronised(frames, self.group_tolerance_ns) if sum(map(len, frames.values())) else []
        n, ns = len(groups), sum(1 for g in groups if g.static)
        self._groups_cache = (self._version, n, ns)
        return n, ns

    def status(self) -> dict:
        """JSON-able progress for the dashboard."""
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
                    "has_hint": dev.K_hint is not None,
                    "last": {"t_hub_ns": dev.last_t_hub_ns, "corners": dev.last_corners},
                    "hints": hints, "messages": list(dev.messages),
                }
            n_groups, n_static = self._group_counts()
            calib = self._calib
            return _jsonable({
                "step": self._step,
                "board": self.board.to_json(),
                "pending": self._pending,
                "cameras": cams,
                "extrinsics": {**(self._ext_summary or {}), "groups_available": n_groups, "static_groups": n_static,
                               "stale": self._ext_stale},
                "floor": self._floor_summary,
                "refine": self._refine_summary,
                "world": None if calib is None else dict(calib.world),
                "ready": calib is not None,
                "result_cameras": [] if calib is None else [c.device_id for c in calib.cameras],
                "saved_path": self._saved_path,
                "error": self._last_error,
            })
