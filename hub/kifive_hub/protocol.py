"""KFV1 phone <-> hub UDP protocol (SPEC section 4): constants, message types, encode / decode.

All integers and floats are little-endian. Every datagram starts with the 8-byte header
``magic 'KFV1' | type u8 | version u8 (=1) | flags u16``. :func:`decode` returns ``None`` for
datagrams a receiver must ignore (wrong magic, unknown type, higher version, malformed body).

Quantisation (SPEC 4.2) rounds half up with ``floor(v + 0.5)``, never banker's rounding:
``x_q = clamp(floor(x * 8 + 0.5), -32768, 32767)`` (1/8 px), ``conf_q = clamp(floor(conf * 255 +
0.5), 0, 255)`` with ``conf`` clamped to [0, 1] first.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .layouts import LAYOUTS

__all__ = [
    "MAGIC",
    "VERSION",
    "HEADER",
    "MSG_HELLO",
    "MSG_STATUS",
    "MSG_CONFIG",
    "MSG_COMMAND",
    "MSG_FRAME",
    "MSG_SYNC_PING",
    "MSG_SYNC_PONG",
    "MSG_BEACON",
    "JSON_TYPES",
    "MESSAGE_NAMES",
    "FLAG_PERSON",
    "FLAG_TS_REALTIME",
    "FLAG_ROTATED_CROP",
    "FLAG_TS_CONVERTED",
    "PORT_UDP",
    "PORT_BEACON",
    "PORT_HTTP",
    "PORT_LIVELINK",
    "PORT_VMC",
    "MAX_JSON_BYTES",
    "FRAME_HEADER",
    "FRAME_KPT",
    "SYNC_PING",
    "SYNC_PONG",
    "FramePacket",
    "SyncPing",
    "SyncPong",
    "JsonMessage",
    "round_half_up",
    "quantize_xy",
    "quantize_conf",
    "device_id_to_int",
    "device_id_from_int",
    "decode",
    "decode_header",
    "encode_frame",
    "encode_ping",
    "encode_pong",
    "encode_json",
]

MAGIC = b"KFV1"
VERSION = 1
HEADER = struct.Struct("<4sBBH")

MSG_HELLO = 0x01
MSG_STATUS = 0x02
MSG_CONFIG = 0x03
MSG_COMMAND = 0x04
MSG_FRAME = 0x10
MSG_SYNC_PING = 0x20
MSG_SYNC_PONG = 0x21
MSG_BEACON = 0x30

JSON_TYPES = frozenset({MSG_HELLO, MSG_STATUS, MSG_CONFIG, MSG_COMMAND, MSG_BEACON})
MESSAGE_NAMES: dict[int, str] = {
    MSG_HELLO: "HELLO", MSG_STATUS: "STATUS", MSG_CONFIG: "CONFIG", MSG_COMMAND: "COMMAND",
    MSG_FRAME: "FRAME", MSG_SYNC_PING: "SYNC_PING", MSG_SYNC_PONG: "SYNC_PONG", MSG_BEACON: "BEACON",
}

# FRAME flags
FLAG_PERSON = 1 << 0        # a person was found (if 0, all confidences are 0)
FLAG_TS_REALTIME = 1 << 1   # SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME
FLAG_ROTATED_CROP = 1 << 2  # model ran on a rotated crop (informational)
FLAG_TS_CONVERTED = 1 << 3  # source UNKNOWN (uptime base): the phone converted it to elapsedRealtime

# Ports (SPEC section 3)
PORT_UDP = 39500
PORT_BEACON = 39501
PORT_HTTP = 39580
PORT_LIVELINK = 39600
PORT_VMC = 39539

#: JSON bodies are at most 8 KiB.
MAX_JSON_BYTES = 8192

FRAME_HEADER = struct.Struct("<4sBBHQIqIIHHBBHHH4h")  # 56 bytes
FRAME_KPT = struct.Struct("<hhB")                     # 5 bytes per keypoint
SYNC_PING = struct.Struct("<4sBBHIq")                 # 20 bytes
SYNC_PONG = struct.Struct("<4sBBHQIqqq")              # 44 bytes

_KPT_DTYPE = np.dtype([("x", "<i2"), ("y", "<i2"), ("c", "u1")])
assert FRAME_HEADER.size == 56 and FRAME_KPT.size == 5 and _KPT_DTYPE.itemsize == 5
assert SYNC_PING.size == 20 and SYNC_PONG.size == 44

_U64 = (1 << 64) - 1


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def round_half_up(v: Any) -> Any:
    """``floor(v + 0.5)`` for scalars (int result) or numpy arrays (float result)."""
    if isinstance(v, np.ndarray):
        return np.floor(v + 0.5)
    return math.floor(float(v) + 0.5)


def quantize_xy(v: np.ndarray) -> np.ndarray:
    """Pixel coordinates -> i16 in 1/8 px units (``clamp(floor(v*8+0.5), -32768, 32767)``)."""
    v = np.asarray(v, dtype=np.float64)
    v = np.where(np.isfinite(v), v, 0.0)
    return np.clip(np.floor(v * 8.0 + 0.5), -32768, 32767).astype(np.int16)


def quantize_conf(c: np.ndarray) -> np.ndarray:
    """Confidences -> u8 (``clamp(floor(clamp(c,0,1)*255+0.5), 0, 255)``)."""
    c = np.asarray(c, dtype=np.float64)
    c = np.where(np.isfinite(c), c, 0.0)
    return np.clip(np.floor(np.clip(c, 0.0, 1.0) * 255.0 + 0.5), 0, 255).astype(np.uint8)


def _clamp_int(v: float, lo: int, hi: int) -> int:
    if not math.isfinite(v):
        return 0
    return max(lo, min(hi, math.floor(v + 0.5)))


def device_id_to_int(device_id: str | int) -> int:
    """16 lowercase hex chars (or an int) -> u64."""
    if isinstance(device_id, int):
        v = device_id
    else:
        v = int(device_id, 16)
    if not 0 <= v <= _U64:
        raise ValueError(f"device_id out of u64 range: {device_id!r}")
    return v


def device_id_from_int(v: int) -> str:
    """u64 -> 16 lowercase hex chars (the form used in JSON and as registry key)."""
    return f"{v & _U64:016x}"


# --------------------------------------------------------------------------------------------
# message types
# --------------------------------------------------------------------------------------------


@dataclass
class FramePacket:
    """Decoded FRAME (0x10). ``kpts`` is ``(K, 3)`` float32: x, y (image px), conf (0..1)."""

    device_id: str
    frame_seq: int
    capture_ts_ns: int
    exposure_ns: int
    rolling_skew_ns: int
    image_w: int
    image_h: int
    layout_id: int
    infer_time_ms: float
    person_score: float
    bbox: tuple[int, int, int, int]
    flags: int
    kpts: np.ndarray = field(repr=False)

    @property
    def effective_ts_ns(self) -> int:
        """Middle of exposure and of rolling-shutter readout, phone clock (SPEC 2.2)."""
        return int(self.capture_ts_ns) + int(self.exposure_ns) // 2 + int(self.rolling_skew_ns) // 2

    @property
    def has_person(self) -> bool:
        return bool(self.flags & FLAG_PERSON)

    @property
    def ts_realtime(self) -> bool:
        return bool(self.flags & FLAG_TS_REALTIME)

    @property
    def ts_converted(self) -> bool:
        return bool(self.flags & FLAG_TS_CONVERTED)

    @property
    def num_kpts(self) -> int:
        return int(self.kpts.shape[0])


@dataclass
class SyncPing:
    """SYNC_PING (0x20), hub -> phone."""

    seq: int
    t_hub_send_ns: int


@dataclass
class SyncPong:
    """SYNC_PONG (0x21), phone -> hub."""

    device_id: str
    seq: int
    t_hub_send_ns: int
    t_phone_recv_ns: int
    t_phone_send_ns: int


@dataclass
class JsonMessage:
    """HELLO / STATUS / CONFIG / COMMAND / BEACON: a JSON object body."""

    type: int
    body: dict
    flags: int = 0

    @property
    def name(self) -> str:
        return MESSAGE_NAMES.get(self.type, f"0x{self.type:02x}")


# --------------------------------------------------------------------------------------------
# decode
# --------------------------------------------------------------------------------------------


def decode_header(data: bytes) -> tuple[int, int, int] | None:
    """``(type, version, flags)`` of a KFV1 datagram, or ``None`` if it is not one."""
    if len(data) < HEADER.size:
        return None
    magic, mtype, version, flags = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        return None
    return mtype, version, flags


def _decode_frame(data: bytes, flags: int, strict_layout: bool) -> FramePacket | None:
    if len(data) < FRAME_HEADER.size:
        return None
    (_, _, _, _, dev, seq, ts, exp_ns, skew_ns, w, h, layout_id, _reserved, nk, infer_100us,
     score_q, x1, y1, x2, y2) = FRAME_HEADER.unpack_from(data, 0)
    if len(data) != FRAME_HEADER.size + nk * FRAME_KPT.size:
        return None
    if strict_layout:
        layout = LAYOUTS.get(layout_id)
        if layout is None or nk != layout.num_kpts:
            return None
    rec = np.frombuffer(data, dtype=_KPT_DTYPE, count=nk, offset=FRAME_HEADER.size)
    kpts = np.empty((nk, 3), dtype=np.float32)
    kpts[:, 0] = rec["x"].astype(np.float32) / np.float32(8.0)
    kpts[:, 1] = rec["y"].astype(np.float32) / np.float32(8.0)
    kpts[:, 2] = rec["c"].astype(np.float32) / np.float32(255.0)
    return FramePacket(
        device_id=device_id_from_int(dev),
        frame_seq=seq,
        capture_ts_ns=ts,
        exposure_ns=exp_ns,
        rolling_skew_ns=skew_ns,
        image_w=w,
        image_h=h,
        layout_id=layout_id,
        infer_time_ms=infer_100us / 10.0,
        person_score=score_q / 1000.0,
        bbox=(x1, y1, x2, y2),
        flags=flags,
        kpts=kpts,
    )


def decode(data: bytes, strict_layout: bool = False) -> FramePacket | SyncPing | SyncPong | JsonMessage | None:
    """Decode one KFV1 datagram; ``None`` for anything a receiver must ignore.

    FRAME packets are checked structurally (datagram length = 56 + 5 * num_kpts). With
    ``strict_layout`` a FRAME must also carry a known ``layout_id`` with exactly that layout's
    keypoint count (SPEC 4.2); by default this check is left to the consumer (the fusion engine
    drops mismatching frames) so that short test packets such as the golden vector decode.
    """
    data = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
    hdr = decode_header(data)
    if hdr is None:
        return None
    mtype, version, flags = hdr
    if version > VERSION or version < 1:
        return None
    if mtype == MSG_FRAME:
        return _decode_frame(bytes(data), flags, strict_layout)
    if mtype == MSG_SYNC_PING:
        if len(data) != SYNC_PING.size:
            return None
        _, _, _, _, seq, t_send = SYNC_PING.unpack_from(data, 0)
        return SyncPing(seq=seq, t_hub_send_ns=t_send)
    if mtype == MSG_SYNC_PONG:
        if len(data) != SYNC_PONG.size:
            return None
        _, _, _, _, dev, seq, t_send, t_recv, t_psend = SYNC_PONG.unpack_from(data, 0)
        return SyncPong(device_id=device_id_from_int(dev), seq=seq, t_hub_send_ns=t_send,
                        t_phone_recv_ns=t_recv, t_phone_send_ns=t_psend)
    if mtype in JSON_TYPES:
        body = bytes(data[HEADER.size:])
        if len(body) > MAX_JSON_BYTES:
            return None
        try:
            obj = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(obj, dict):
            return None
        return JsonMessage(type=mtype, body=obj, flags=flags)
    return None


# --------------------------------------------------------------------------------------------
# encode
# --------------------------------------------------------------------------------------------


def encode_frame(p: FramePacket) -> bytes:
    """Encode a FRAME. Floats are quantised half-up; out-of-range values are clamped."""
    kpts = np.asarray(p.kpts, dtype=np.float64).reshape(-1, 3)
    nk = kpts.shape[0]
    if nk > 0xFFFF:
        raise ValueError("too many keypoints")
    infer_q = _clamp_int(float(p.infer_time_ms) * 10.0, 0, 0xFFFF)
    score_q = _clamp_int(float(p.person_score) * 1000.0, 0, 1000)
    bbox = tuple(_clamp_int(float(v), -32768, 32767) for v in p.bbox)
    head = FRAME_HEADER.pack(
        MAGIC, MSG_FRAME, VERSION, int(p.flags) & 0xFFFF,
        device_id_to_int(p.device_id), int(p.frame_seq) & 0xFFFFFFFF, int(p.capture_ts_ns),
        int(p.exposure_ns) & 0xFFFFFFFF, int(p.rolling_skew_ns) & 0xFFFFFFFF,
        int(p.image_w), int(p.image_h), int(p.layout_id), 0, nk, infer_q, score_q, *bbox)
    rec = np.empty(nk, dtype=_KPT_DTYPE)
    rec["x"] = quantize_xy(kpts[:, 0])
    rec["y"] = quantize_xy(kpts[:, 1])
    rec["c"] = quantize_conf(kpts[:, 2])
    return head + rec.tobytes()


def encode_ping(p: SyncPing) -> bytes:
    return SYNC_PING.pack(MAGIC, MSG_SYNC_PING, VERSION, 0, int(p.seq) & 0xFFFFFFFF, int(p.t_hub_send_ns))


def encode_pong(p: SyncPong) -> bytes:
    return SYNC_PONG.pack(MAGIC, MSG_SYNC_PONG, VERSION, 0, device_id_to_int(p.device_id),
                          int(p.seq) & 0xFFFFFFFF, int(p.t_hub_send_ns), int(p.t_phone_recv_ns),
                          int(p.t_phone_send_ns))


def encode_json(msg_type: int, body: dict, flags: int = 0) -> bytes:
    """Header + compact UTF-8 JSON (sorted keys, no whitespace). Raises if over 8 KiB."""
    if msg_type not in JSON_TYPES:
        raise ValueError(f"message type 0x{msg_type:02x} does not carry JSON")
    payload = json.dumps(body, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    if len(payload) > MAX_JSON_BYTES:
        raise ValueError(f"JSON body of {len(payload)} bytes exceeds {MAX_JSON_BYTES}")
    return HEADER.pack(MAGIC, msg_type, VERSION, int(flags) & 0xFFFF) + payload
