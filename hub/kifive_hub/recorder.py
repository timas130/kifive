"""Record the hub's raw input to ``.kfrec`` files and replay them into a fusion engine.

A recording keeps everything needed to reproduce the fusion offline: every incoming KFV1 UDP
datagram (FRAME, SYNC_PONG, HELLO, STATUS) with its hub receive time, the calibration in use (at
the start and whenever it changes) and the dashboard actions that change engine state (capture
proportions, neutral face, reset). Replaying feeds the datagrams in order through fresh per-phone
clock models (SYNC_PONG echoes the ping send time, so the clock fit is reproduced exactly) into a
:class:`~kifive_hub.engine.FusionEngine` stepped on a regular grid of the recorded timeline, at
real speed (``speed=1``), faster/slower, or as fast as possible (``speed=0``).

File format (all little-endian)::

    magic        8 bytes  b"KFREC1\\r\\n"
    header_len   u32
    header       header_len bytes of UTF-8 JSON (see RecordingWriter)
    records      repeated until EOF:
        kind     u8       1 = UDP datagram, 2 = calibration JSON, 3 = event JSON
        flags    u8       0
        reserved u16      0
        t_ns     i64      hub time (time.monotonic_ns) of the record
        length   u32
        payload  length bytes

A truncated last record (hub killed while writing) is ignored by the reader.
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import logging
import os
import struct
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from . import __version__
from . import protocol as P
from .calibration.store import Calibration
from .clocksync import ClockModel

__all__ = [
    "KIND_CALIBRATION",
    "KIND_EVENT",
    "KIND_UDP",
    "MAGIC",
    "Record",
    "RecordingReader",
    "RecordingWriter",
    "ReplayStats",
    "default_recording_name",
    "list_recordings",
    "replay",
]

log = logging.getLogger(__name__)

MAGIC = b"KFREC1\r\n"
_U32 = struct.Struct("<I")
_REC = struct.Struct("<BBHqI")

KIND_UDP = 1
KIND_CALIBRATION = 2
KIND_EVENT = 3
_KIND_NAMES = {KIND_UDP: "udp", KIND_CALIBRATION: "calibration", KIND_EVENT: "event"}

#: Engine actions that are recorded as events and re-applied on replay.
ENGINE_EVENTS = ("capture_proportions", "neutral_face", "reset_engine")


@dataclass(frozen=True)
class Record:
    kind: int
    t_ns: int
    payload: bytes

    @property
    def kind_name(self) -> str:
        return _KIND_NAMES.get(self.kind, str(self.kind))

    def json(self) -> Any:
        return json.loads(self.payload.decode("utf-8"))


def default_recording_name(prefix: str = "take") -> str:
    """``take-20261211-101500.kfrec`` (local time)."""
    return f"{prefix}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.kfrec"


class RecordingWriter:
    """Append-only ``.kfrec`` writer (call from one thread; the hub uses its event loop thread).

    ``header`` is merged into the JSON header, which always contains ``format``, ``version``,
    ``created`` (UTC ISO time), ``kifive_hub``, ``t_start_ns`` and ``calibration`` (the document in
    use, or ``null``).
    """

    def __init__(self, path: str | Path, header: dict | None = None, calibration: Calibration | None = None,
                 t_start_ns: int | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(f"{self.path} already exists")
        self.t_start_ns = int(time.monotonic_ns() if t_start_ns is None else t_start_ns)
        hdr = {"format": "kfrec", "version": 1,
               "created": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "kifive_hub": __version__, "t_start_ns": self.t_start_ns,
               "calibration": None if calibration is None else calibration.to_json()}
        hdr.update(header or {})
        raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        self._f: BinaryIO | None = open(self.path, "xb", buffering=1 << 16)
        self._f.write(MAGIC + _U32.pack(len(raw)) + raw)
        self.records = 0
        self.datagrams = 0
        self.bytes = len(MAGIC) + 4 + len(raw)
        self.t_last_ns = self.t_start_ns
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._f is None

    def _write(self, kind: int, t_ns: int, payload: bytes) -> None:
        with self._lock:
            if self._f is None:
                return
            self._f.write(_REC.pack(kind, 0, 0, int(t_ns), len(payload)))
            self._f.write(payload)
            self.records += 1
            self.bytes += _REC.size + len(payload)
            self.t_last_ns = max(self.t_last_ns, int(t_ns))

    def udp(self, data: bytes, t_ns: int) -> None:
        """An incoming datagram received at hub time ``t_ns``."""
        self._write(KIND_UDP, t_ns, bytes(data))
        self.datagrams += 1

    def calibration(self, calib: Calibration | None, t_ns: int) -> None:
        """The calibration the engine uses from ``t_ns`` on (``None`` = uncalibrated)."""
        doc = None if calib is None else calib.to_json()
        self._write(KIND_CALIBRATION, t_ns, json.dumps(doc, separators=(",", ":")).encode("utf-8"))

    def event(self, name: str, t_ns: int, **data: Any) -> None:
        """A JSON event (engine actions, notes)."""
        self._write(KIND_EVENT, t_ns, json.dumps({"event": name, **data}, separators=(",", ":")).encode("utf-8"))

    def flush(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.flush()

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                try:
                    self._f.flush()
                    os.fsync(self._f.fileno())
                except OSError:
                    pass
                self._f.close()
                self._f = None

    def stats(self) -> dict:
        return {"path": str(self.path), "name": self.path.name, "records": self.records, "datagrams": self.datagrams,
                "bytes": self.bytes, "duration_s": (self.t_last_ns - self.t_start_ns) / 1e9, "open": not self.closed}

    def __enter__(self) -> RecordingWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RecordingReader:
    """Reads a ``.kfrec`` file: :attr:`header` and iteration over :class:`Record` objects."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as f:
            magic = f.read(len(MAGIC))
            if magic != MAGIC:
                raise ValueError(f"{self.path}: not a .kfrec file")
            raw = f.read(4)
            if len(raw) != 4:
                raise ValueError(f"{self.path}: truncated header")
            (n,) = _U32.unpack(raw)
            body = f.read(n)
            if len(body) != n:
                raise ValueError(f"{self.path}: truncated header")
            self._data_offset = f.tell()
        try:
            self.header: dict = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise ValueError(f"{self.path}: bad header: {e}") from e
        self.truncated = False

    @property
    def calibration(self) -> Calibration | None:
        doc = self.header.get("calibration")
        return None if doc is None else Calibration.from_json(doc)

    def __iter__(self) -> Iterator[Record]:
        with open(self.path, "rb") as f:
            f.seek(self._data_offset)
            buf = io.BufferedReader(f, 1 << 16) if not isinstance(f, io.BufferedReader) else f
            while True:
                head = buf.read(_REC.size)
                if not head:
                    return
                if len(head) < _REC.size:
                    self.truncated = True
                    return
                kind, _flags, _res, t_ns, n = _REC.unpack(head)
                payload = buf.read(n)
                if len(payload) < n:
                    self.truncated = True
                    return
                yield Record(kind, t_ns, payload)

    def summary(self) -> dict:
        """Counts per record / message type, phones and time span (reads the whole file)."""
        kinds: dict[str, int] = {}
        msgs: dict[str, int] = {}
        phones: dict[str, str] = {}
        t0 = t1 = None
        for r in self:
            kinds[r.kind_name] = kinds.get(r.kind_name, 0) + 1
            t0 = r.t_ns if t0 is None else t0
            t1 = r.t_ns
            if r.kind == KIND_UDP:
                hdr = P.decode_header(r.payload)
                name = P.MESSAGE_NAMES.get(hdr[0], "?") if hdr else "bad"
                msgs[name] = msgs.get(name, 0) + 1
                if name in ("HELLO", "STATUS"):
                    m = P.decode(r.payload)
                    if isinstance(m, P.JsonMessage) and isinstance(m.body.get("device_id"), str):
                        phones[m.body["device_id"].lower()] = str(m.body.get("name", ""))
                elif name == "FRAME":
                    m = P.decode(r.payload)
                    if isinstance(m, P.FramePacket):
                        phones.setdefault(m.device_id, "")
        return {"path": str(self.path), "header": {k: v for k, v in self.header.items() if k != "calibration"},
                "calibrated": self.header.get("calibration") is not None, "records": kinds, "messages": msgs,
                "phones": phones, "duration_s": 0.0 if t0 is None else (t1 - t0) / 1e9, "truncated": self.truncated}


def list_recordings(directory: str | Path) -> list[dict]:
    """``.kfrec`` files in a directory, newest first (name, size, modification time)."""
    d = Path(directory)
    if not d.is_dir():
        return []
    out = []
    for p in d.glob("*.kfrec"):
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"name": p.name, "path": str(p), "bytes": st.st_size,
                    "modified": _dt.datetime.fromtimestamp(st.st_mtime, _dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")})
    out.sort(key=lambda r: r["modified"], reverse=True)
    return out


# ============================================================================================
# replay
# ============================================================================================


@dataclass
class ReplayStats:
    records: int = 0
    datagrams: int = 0
    frames: int = 0
    frames_no_clock: int = 0
    pongs: int = 0
    poses: int = 0
    ticks: int = 0
    events: int = 0
    calibrations: int = 0
    duration_s: float = 0.0          # recorded time span replayed
    wall_s: float = 0.0
    step_ms: list[float] = field(default_factory=list, repr=False)
    phones: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict:
        s = np.asarray(self.step_ms) if self.step_ms else np.zeros(1)
        return {"records": self.records, "datagrams": self.datagrams, "frames": self.frames,
                "frames_no_clock": self.frames_no_clock, "pongs": self.pongs, "poses": self.poses,
                "ticks": self.ticks, "events": self.events, "calibrations": self.calibrations,
                "duration_s": round(self.duration_s, 3), "wall_s": round(self.wall_s, 3),
                "speedup": round(self.duration_s / self.wall_s, 2) if self.wall_s > 0 else None,
                "step_ms_median": round(float(np.median(s)), 3), "step_ms_p95": round(float(np.percentile(s, 95)), 3),
                "phones": self.phones}


def replay(source: str | Path | RecordingReader, engine: Any = None, *, speed: float = 1.0,
           output_fps: float | None = None, calibration: Calibration | None = None, use_recorded_calibration: bool = True,
           on_pose: Callable[[Any], None] | None = None, stop: threading.Event | None = None,
           engine_config: Any = None, layout_id: int | None = None) -> tuple[Any, ReplayStats]:
    """Replay a recording into a fusion engine.

    ``engine``: a :class:`~kifive_hub.engine.FusionEngine` (default: a new one built from
    ``engine_config`` or the recorded engine settings, and ``layout_id`` or the recorded layout).
    ``calibration``: overrides the recorded calibration (then calibration records are ignored);
    with ``use_recorded_calibration=False`` and no override, the engine keeps its own.
    ``speed``: 1 = real time, 2 = twice as fast, 0 = as fast as possible. ``on_pose`` gets every
    non-``None`` :class:`~kifive_hub.engine.PoseResult`. ``stop`` aborts early.
    Returns ``(engine, stats)``.
    """
    from .engine import (  # local: keep recorder importable cheaply
        EngineConfig,
        FusionEngine,
    )

    reader = source if isinstance(source, RecordingReader) else RecordingReader(source)
    hdr = reader.header
    if engine is None:
        if engine_config is None:
            engine_config = EngineConfig.from_dict(hdr.get("engine") or {})
        engine = FusionEngine(engine_config, None, layout_id=int(layout_id or hdr.get("layout_id") or 1))
    if calibration is not None:
        engine.set_calibration(calibration)
    elif use_recorded_calibration:
        engine.set_calibration(reader.calibration)
    fps = float(output_fps or getattr(engine.cfg, "output_fps", 60.0) or 60.0)
    period = int(round(1e9 / fps))
    clocks: dict[str, ClockModel] = {}
    stats = ReplayStats()
    wall0 = time.perf_counter()
    t_first: int | None = None
    next_tick: int | None = None
    t_ns = 0

    def pace(t: int) -> None:
        if speed and speed > 0 and t_first is not None:
            target = wall0 + (t - t_first) / 1e9 / speed
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)

    def run_ticks(until: int) -> None:
        nonlocal next_tick
        while next_tick is not None and next_tick <= until:
            pace(next_tick)
            w = time.perf_counter()
            res = engine.step(next_tick)
            stats.step_ms.append((time.perf_counter() - w) * 1e3)
            stats.ticks += 1
            if res is not None:
                stats.poses += 1
                if on_pose is not None:
                    on_pose(res)
            next_tick += period

    for rec in reader:
        if stop is not None and stop.is_set():
            break
        stats.records += 1
        t_ns = rec.t_ns
        if t_first is None:
            t_first = t_ns
            next_tick = t_ns + period
        run_ticks(t_ns)
        if rec.kind == KIND_UDP:
            stats.datagrams += 1
            msg = P.decode(rec.payload)
            if isinstance(msg, P.SyncPong):
                clk = clocks.setdefault(msg.device_id, ClockModel())
                if clk.add_pong(msg.t_hub_send_ns, msg.t_phone_recv_ns, msg.t_phone_send_ns, t_ns):
                    stats.pongs += 1
            elif isinstance(msg, P.FramePacket):
                stats.frames += 1
                stats.phones.setdefault(msg.device_id, "")
                clk = clocks.get(msg.device_id)
                if clk is None or not clk.ready:
                    stats.frames_no_clock += 1
                    continue
                engine.on_frame(msg, clk.phone_to_hub(msg.effective_ts_ns), t_ns)
            elif isinstance(msg, P.JsonMessage) and msg.type in (P.MSG_HELLO, P.MSG_STATUS):
                did = msg.body.get("device_id")
                if isinstance(did, str):
                    stats.phones[did.lower()] = str(msg.body.get("name", ""))
        elif rec.kind == KIND_CALIBRATION:
            stats.calibrations += 1
            if calibration is None and use_recorded_calibration:
                try:
                    doc = rec.json()
                    engine.set_calibration(None if doc is None else Calibration.from_json(doc))
                except ValueError as e:
                    log.warning("bad calibration record at %d: %s", t_ns, e)
        elif rec.kind == KIND_EVENT:
            stats.events += 1
            try:
                ev = rec.json().get("event")
            except (ValueError, AttributeError):
                continue
            if ev == "capture_proportions":
                engine.capture_proportions()
            elif ev == "neutral_face":
                engine.reset_face_neutral()
            elif ev == "reset_engine":
                engine.reset()
    if t_first is not None and (stop is None or not stop.is_set()):
        run_ticks(t_ns)
    stats.duration_s = 0.0 if t_first is None else (t_ns - t_first) / 1e9
    stats.wall_s = time.perf_counter() - wall0
    return engine, stats
