"""A PC webcam or a video file acting as a kifive phone (``kifive-hub virtual-phone``).

The camera frames go through :class:`~kifive_hub.pose2d.TopDownPose2D` - the Python reference of
the phone pipeline (SPEC 4.7) on ONNX Runtime - and the result is sent to the hub with the real
protocol (:class:`~kifive_hub.net.phone.PhoneClient`): HELLO / STATUS, clock-sync pongs, 2D
keypoint FRAMEs and JPEG uploads (preview / calibration / snapshot). So webcams can stand in for
phones, be calibrated with the dashboard wizard and be mixed with real phones.

Threads: a capture thread grabs frames (for a video file: paced to the file's frame rate, looping
with ``--loop``), an inference thread always takes the newest frame (older frames are dropped,
like ``acquireLatestImage`` on the phone), and JPEG encoding runs in a worker thread; the asyncio
loop does the networking.

Timing: the phone clock is this PC's hub clock (:func:`kifive_hub.clock.now_ns`, high resolution
on every platform); a frame's capture timestamp is the time ``read()`` returned minus
``capture_latency_ms`` (USB transfer + driver, default 30 ms; the exposure is unknown, so
``exposure_ns`` and ``rolling_skew_ns`` are 0). Webcam timing is far less precise than Camera2's
sensor timestamps; expect more fusion jitter than with phones. In calibrate mode the uploads follow
the hub-time slots like a phone's (``X-KF-Slot``, SPEC 9 step 2).

Models: the CONFIG's ``model_id`` is used when it is present in the local data dir; otherwise it
is downloaded from the hub (``GET /models/{id}/...``, sha256-checked) like a phone does, falling
back to ``--model``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import models as M
from . import protocol as P
from .clock import now_ns, now_s
from .config import DEFAULT_DATA_DIR
from .net.phone import PhoneClient

__all__ = ["VirtualPhoneConfig", "VirtualPhone", "default_device_id"]

log = logging.getLogger(__name__)


def default_device_id(source: str) -> str:
    """A stable device id per machine and source (so the calibration finds the camera again)."""
    import socket

    h = hashlib.sha256(f"kifive-virtual-phone|{socket.gethostname()}|{source}".encode()).hexdigest()
    return h[:16]


@dataclass
class VirtualPhoneConfig:
    source: str = "0"                     # webcam index or a video file / URL
    hub: tuple[str, int] = ("127.0.0.1", P.PORT_UDP)
    name: str = ""
    device_id: str = ""
    model_id: str = M.DEFAULT_MODEL_ID     # used until / unless the hub's CONFIG names another local model
    data_dir: Path = DEFAULT_DATA_DIR             # the hub's default data dir (models)
    upright_deg: float = 0.0              # rotation that makes the person upright (SPEC 4.7)
    loop: bool = False                    # loop a video file
    capture_latency_ms: float = 30.0
    providers: list[str] | None = None    # ONNX Runtime providers (default CPU)
    threads: int | None = None            # ORT intra-op threads
    fov_deg: float = 70.0                 # horizontal field of view for the intrinsics hint (0 = none)


class VirtualPhone(PhoneClient):
    """See module docstring."""

    def __init__(self, cfg: VirtualPhoneConfig) -> None:
        self.vcfg = cfg
        did = cfg.device_id or default_device_id(cfg.source)
        name = cfg.name or (f"Webcam {cfg.source}" if cfg.source.isdigit() else Path(cfg.source).stem)
        super().__init__(did, name, cfg.hub, clock_ns=now_ns, net=None, device_model="pc-camera",
                         soc="cpu")
        self.data_dir = Path(cfg.data_dir).expanduser()
        self._cap: cv2.VideoCapture | None = None
        self._frame_lock = threading.Lock()
        self._frame: tuple[int, int, np.ndarray] | None = None   # (seq, capture ts, BGR image)
        self._frame_cv = threading.Condition(self._frame_lock)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._pose: Any = None
        self._pose_model_id: str | None = None
        self._pose_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.width = 0
        self.height = 0
        self.cap_fps = 0.0
        self.frame_seq = 0
        self.frames_sent = 0
        self.dropped = 0
        self.infer_ms = 0.0
        self.det_ms = 0.0
        self._sent_times: list[int] = []
        self._snapshot = False
        self._upload_busy = False
        self.model_error: str | None = None
        self._downloading: set[str] = set()
        self._consumed = -1

    # ------------------------------------------------------------------ capture
    def _open(self) -> cv2.VideoCapture:
        src: Any = int(self.vcfg.source) if self.vcfg.source.isdigit() else self.vcfg.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source {self.vcfg.source!r}")
        if isinstance(src, int):
            w, h = int(self.cam_cfg("width", 1280)), int(self.cam_cfg("height", 720))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, float(self.cam_cfg("fps", 30)))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        return cap

    def _capture_thread(self) -> None:
        is_file = not self.vcfg.source.isdigit()
        period = 1.0 / max(self.cap_fps, 1.0)
        next_t = now_s()
        seq = 0
        lat_ns = int(self.vcfg.capture_latency_ms * 1e6)
        while not self._stop.is_set():
            cap = self._cap
            if cap is None:
                time.sleep(0.05)
                continue
            if is_file:
                delay = next_t - now_s()
                if delay > 0:
                    time.sleep(delay)
                next_t = max(next_t + period, now_s() - period)
            ok, img = cap.read()
            t = now_ns()
            if not ok:
                if is_file and self.vcfg.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if is_file:
                    log.info("virtual phone %s: end of %s", self.name, self.vcfg.source)
                    self._stop.set()
                    break
                time.sleep(0.01)
                continue
            seq += 1
            with self._frame_cv:
                if self._frame is not None and self._frame[0] != self._consumed:
                    self.dropped += 1
                self._frame = (seq, t - lat_ns, img)
                self._frame_cv.notify_all()

    def latest_frame(self, after_seq: int = -1, timeout: float = 0.5) -> tuple[int, int, np.ndarray] | None:
        with self._frame_cv:
            self._frame_cv.wait_for(lambda: self._stop.is_set() or (self._frame is not None and self._frame[0] != after_seq),
                                    timeout)
            return self._frame if self._frame is not None and self._frame[0] != after_seq else None

    # ------------------------------------------------------------------ model
    def _local_model_dir(self, model_id: str) -> Path | None:
        d = M.models_root(self.data_dir) / model_id
        return d if M.model_file(self.data_dir, model_id, "meta.json") is not None else None

    async def _download_model(self, model_id: str) -> bool:
        """Fetch a model from the hub (``/models/{id}/...``) into the local data dir."""
        if not self.http_base or self._session is None or model_id in self._downloading:
            return False
        self._downloading.add(model_id)
        dest = M.model_dir(self.data_dir, model_id)
        tmp = dest.with_name(dest.name + ".download")
        try:
            meta = await self.get_json(f"/models/{model_id}/meta.json")
            if not isinstance(meta, dict):
                return False
            tmp.mkdir(parents=True, exist_ok=True)
            for part in ("pose", "det"):
                info = meta.get(part)
                if not isinstance(info, dict):
                    continue
                log.info("virtual phone: downloading %s/%s from the hub", model_id, info["file"])
                h = hashlib.sha256()
                async with self._session.get(f"{self.http_base}/models/{model_id}/{info['file']}") as r:
                    if r.status != 200:
                        return False
                    f = await asyncio.to_thread(open, tmp / info["file"], "wb")
                    try:
                        async for chunk in r.content.iter_chunked(1 << 20):
                            await asyncio.to_thread(f.write, chunk)
                            h.update(chunk)
                    finally:
                        f.close()
                if info.get("sha256") and h.hexdigest() != info["sha256"]:
                    log.error("virtual phone: sha256 mismatch for %s/%s", model_id, info["file"])
                    return False
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            if dest.exists():
                import shutil

                shutil.rmtree(dest)
            os.replace(tmp, dest)
            return True
        except Exception as e:
            log.error("virtual phone: model download failed: %s", e)
            return False
        finally:
            self._downloading.discard(model_id)

    def _load_model(self, model_id: str) -> bool:
        d = self._local_model_dir(model_id)
        if d is None:
            return False
        from .pose2d import TopDownPose2D

        try:
            pose = TopDownPose2D(d, providers=self.vcfg.providers, intra_op_num_threads=self.vcfg.threads)
        except Exception as e:
            self.model_error = str(e)
            log.error("virtual phone: cannot load %s: %s", model_id, e)
            return False
        with self._pose_lock:
            self._pose = pose
            self._pose_model_id = model_id
        self.model_error = None
        log.info("virtual phone %s: model %s loaded (layout %d)", self.name, model_id, pose.meta.get("layout_id", 1))
        return True

    async def _ensure_model(self, model_id: str) -> None:
        if self._pose_model_id == model_id:
            return
        loop = asyncio.get_running_loop()
        if self._local_model_dir(model_id) is None:
            await self._download_model(model_id)
        if not await loop.run_in_executor(None, self._load_model, model_id) and self._pose is None:
            await loop.run_in_executor(None, self._load_model, self.vcfg.model_id)

    # ------------------------------------------------------------------ inference
    def _infer_thread(self) -> None:
        last = -1
        while not self._stop.is_set():
            if self.state not in ("track", "preview"):
                time.sleep(0.05)
                continue
            fr = self.latest_frame(last)
            if fr is None:
                continue
            seq, ts, img = fr
            self._consumed = seq
            last = seq
            with self._pose_lock:
                pose = self._pose
            if pose is None:
                time.sleep(0.05)
                continue
            r = pose.process_bgr(img, self.vcfg.upright_deg)
            self.infer_ms = r.infer_ms
            self.det_ms = r.det_ms
            self.frame_seq = (self.frame_seq + 1) & 0xFFFFFFFF
            h, w = img.shape[:2]
            flags = P.FLAG_TS_REALTIME | (P.FLAG_PERSON if r.person else 0)
            if self.vcfg.upright_deg % 360 != 0:
                flags |= P.FLAG_ROTATED_CROP
            pkt = P.FramePacket(device_id=self.device_id, frame_seq=self.frame_seq, capture_ts_ns=ts, exposure_ns=0,
                                rolling_skew_ns=0, image_w=w, image_h=h, layout_id=int(pose.meta.get("layout_id", 1)),
                                infer_time_ms=r.infer_ms, person_score=r.score, bbox=tuple(r.bbox), flags=flags,
                                kpts=r.keypoints)
            data = P.encode_frame(pkt)
            loop = self._loop
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(self._raw_send, data)
                self.frames_sent += 1
                self._sent_times.append(ts)

    # ------------------------------------------------------------------ uploads
    async def _upload_loop(self) -> None:
        last_ns = 0
        last_seq = -1
        loop = asyncio.get_running_loop()
        while True:
            mode = self.state
            kind, interval = None, 0.0
            if self._snapshot:
                kind = "snapshot"
            elif mode == "calibrate":
                kind, interval = "calib", float(self.cfg("calib_interval_ms", 250))
            elif mode == "preview" or (mode == "track" and float(self.cfg("preview_interval_ms", 500)) > 0):
                kind, interval = "preview", max(50.0, float(self.cfg("preview_interval_ms", 500)))
            slotted = kind == "calib" and self.hub_offset_ns() is not None
            now = now_ns()
            if kind is None or (kind != "snapshot" and not slotted and now - last_ns < interval * 1e6) \
                    or self._upload_busy:
                await asyncio.sleep(0.02)
                continue
            fr = await loop.run_in_executor(None, self.latest_frame, last_seq, 0.2)
            if fr is None:
                continue
            seq, ts, img = fr
            last_seq, last_ns = seq, now
            slot = None
            if slotted:
                # synchronised uploads: only the frame of a new hub-time slot (SPEC 9 step 2)
                slot = self.calib_slot(ts, 1e9 / max(self.cap_fps, 1.0))
                if slot is None:
                    continue
                self.last_calib_slot = slot
            if kind == "snapshot":
                self._snapshot = False
            maxw = int(self.cfg("preview_max_width", 640)) if kind == "preview" else 0
            q = int(self.cfg("jpeg_quality", 90))

            def encode(img: np.ndarray = img, maxw: int = maxw, q: int = q) -> bytes:
                if maxw and img.shape[1] > maxw:
                    s = maxw / img.shape[1]
                    img = cv2.resize(img, (maxw, max(1, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, max(10, min(100, q))])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                return buf.tobytes()

            self._upload_busy = True
            try:
                jpeg = await loop.run_in_executor(None, encode)
                await self.upload_jpeg(jpeg, kind, ts, 0, 0, seq, slot=slot)
            except Exception as e:
                log.debug("virtual phone upload failed: %s", e)
            finally:
                self._upload_busy = False

    # ------------------------------------------------------------------ PhoneClient hooks
    def camera_info(self) -> dict:
        hint = None
        if self.width and self.vcfg.fov_deg > 0:
            import math

            f = self.width / (2.0 * math.tan(math.radians(self.vcfg.fov_deg) / 2.0))
            hint = [f, f, (self.width - 1) / 2.0, (self.height - 1) / 2.0, 0.0]
        return {"camera_id": self.vcfg.source, "physical_id": None, "width": self.width, "height": self.height,
                "fps": round(self.cap_fps, 2), "timestamp_source": "REALTIME", "sensor_orientation": 0,
                "upright_rotation_deg": float(self.vcfg.upright_deg), "focus_locked": False,
                "focus_distance_diopters": None, "exposure_locked": False, "exposure_ns": None, "iso": None,
                "intrinsics_hint": hint, "distortion_hint": None}

    def model_info(self) -> dict:
        pose = self._pose
        return {"id": self._pose_model_id, "layout_id": None if pose is None else int(pose.meta.get("layout_id", 1)),
                "backend": "cpu", "loaded": pose is not None}

    def stats_info(self) -> dict:
        now = now_ns()
        self._sent_times = [t for t in self._sent_times if now - t < 2e9]
        st = self._sent_times
        fps = (len(st) - 1) / ((st[-1] - st[0]) / 1e9) if len(st) > 2 and st[-1] > st[0] else 0.0
        return {"fps": round(fps, 1), "infer_ms": round(self.infer_ms, 1), "det_ms": round(self.det_ms, 1),
                "dropped": self.dropped, "battery_pct": None, "battery_temp_c": None, "thermal_status": None,
                "charging": None}

    def on_config(self, body: dict, changed: set[str]) -> None:
        mid = body.get("model_id")
        if isinstance(mid, str) and mid and mid != self._pose_model_id:
            self.spawn(self._ensure_model(mid), name="vphone-model")

    def on_command(self, cmd: dict) -> None:
        c = cmd.get("cmd")
        if c == "snapshot":
            self._snapshot = True
        elif c == "identify":
            log.warning("virtual phone %s: IDENTIFY requested by the hub", self.name)
        elif c == "reload_model":
            mid = self._pose_model_id or self.vcfg.model_id
            self._pose_model_id = None
            self.spawn(self._ensure_model(mid), name="vphone-model")
        elif c in ("lock_focus", "unlock_focus") and self._cap is not None:
            self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0 if c == "lock_focus" else 1)
        elif c in ("lock_exposure", "unlock_exposure") and self._cap is not None:
            # V4L2: 1 = manual, 3 = aperture priority (auto); other backends ignore it
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1 if c == "lock_exposure" else 3)
        self.send_status()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._cap = await self._loop.run_in_executor(None, self._open)
        await self._loop.run_in_executor(None, self._load_model, self.vcfg.model_id)
        if self._pose is None:
            log.warning("virtual phone: model %s is not in %s (run `kifive-hub models fetch %s`); waiting for the "
                        "hub to provide one", self.vcfg.model_id, M.models_root(self.data_dir), self.vcfg.model_id)
        await super().start()
        for target, name in ((self._capture_thread, "vphone-capture"), (self._infer_thread, "vphone-infer")):
            th = threading.Thread(target=target, name=name, daemon=True)
            th.start()
            self._threads.append(th)
        self.spawn(self._upload_loop(), name="vphone-uploads")
        log.info("virtual phone %s (%s): %dx%d @ %.1f fps -> hub %s:%d", self.name, self.device_id, self.width,
                 self.height, self.cap_fps, *self.hub)

    async def stop(self) -> None:
        self._stop.set()
        with self._frame_cv:
            self._frame_cv.notify_all()
        await super().stop()
        for th in self._threads:
            th.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def finished(self) -> bool:
        """``True`` once a (non-looping) video file has ended."""
        return self._stop.is_set()
