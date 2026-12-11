"""KFLL: hub -> Unreal Live Link stream (SPEC section 10), UDP 39600.

Little-endian. Header ``'KFLL' | type u8 | version u8 = 1 | flags u16 = 0``. Strings carry a length
prefix (u16 for the subject name, u8 for bone / curve names) and no terminator.

* STATIC (type 1): subject, ``static_id`` (CRC-32 of everything after it), role (0 Animation,
  1 Basic), bones (name + parent i16), curves. Sent when it changes and every second.
* FRAME (type 2): subject, static_id, frame_seq, timestamp_s (f64, hub monotonic seconds of the
  pose), per bone ``tx ty tz qx qy qz qw`` (f32, parent-relative, **Unreal frame, cm**), curves.

Coordinate conversion (SPEC 2.1) ``W -> U``: ``p_U = 100 (x, -y, z)``; quaternion
``(w, x, y, z)_W -> (w, -x, y, -z)_U``, sent as ``x, y, z, w``.

The target host may be a name: it is resolved off the sending thread (:class:`~.target.UdpTarget`),
never per packet.
"""

from __future__ import annotations

import socket
import struct
import zlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..clock import now_s as hub_now_s
from ..skeleton import BONES, CURVE_NAMES, FACE_CURVE_NAMES, PARENTS
from .target import UdpTarget

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import PoseResult

__all__ = [
    "MAGIC",
    "VERSION",
    "TYPE_STATIC",
    "TYPE_FRAME",
    "ROLE_ANIMATION",
    "ROLE_BASIC",
    "encode_static",
    "encode_frame",
    "decode",
    "w_to_u_positions",
    "w_to_u_quats",
    "pose_to_ue_transforms",
    "LiveLinkOutput",
]

MAGIC = b"KFLL"
VERSION = 1
TYPE_STATIC = 1
TYPE_FRAME = 2
ROLE_ANIMATION = 0
ROLE_BASIC = 1
_HEADER = struct.Struct("<4sBBH")


def _str16(s: str) -> bytes:
    b = s.encode("utf-8")
    if len(b) > 0xFFFF:
        raise ValueError("string too long")
    return struct.pack("<H", len(b)) + b


def _str8(s: str) -> bytes:
    b = s.encode("utf-8")
    if len(b) > 0xFF:
        raise ValueError(f"name longer than 255 bytes: {s!r}")
    return struct.pack("<B", len(b)) + b


def encode_static(subject: str, role: int, bones: Sequence[str], parents: Sequence[int],
                  curves: Sequence[str]) -> tuple[bytes, int]:
    """STATIC packet and its ``static_id`` (CRC-32/ISO-HDLC of everything after the id)."""
    if len(bones) != len(parents):
        raise ValueError("bones and parents differ in length")
    if role == ROLE_BASIC and len(bones):
        raise ValueError("Basic role subjects carry no bones")
    parts = [struct.pack("<BH", int(role), len(bones))]
    for name, p in zip(bones, parents):
        parts.append(_str8(name))
        parts.append(struct.pack("<h", int(p)))
    parts.append(struct.pack("<H", len(curves)))
    for c in curves:
        parts.append(_str8(c))
    rest = b"".join(parts)
    static_id = zlib.crc32(rest) & 0xFFFFFFFF
    pkt = _HEADER.pack(MAGIC, TYPE_STATIC, VERSION, 0) + _str16(subject) + struct.pack("<I", static_id) + rest
    return pkt, static_id


def encode_frame(subject: str, static_id: int, frame_seq: int, timestamp_s: float,
                 transforms_ue: np.ndarray, curves: Sequence[float]) -> bytes:
    """FRAME packet. ``transforms_ue`` ``(B, 7)`` = tx ty tz (cm) qx qy qz qw (Unreal frame)."""
    tr = np.asarray(transforms_ue, dtype="<f4").reshape(-1, 7)
    cv = np.asarray(curves, dtype="<f4").reshape(-1)
    head = (_HEADER.pack(MAGIC, TYPE_FRAME, VERSION, 0) + _str16(subject)
            + struct.pack("<IId", int(static_id) & 0xFFFFFFFF, int(frame_seq) & 0xFFFFFFFF, float(timestamp_s))
            + struct.pack("<H", tr.shape[0]))
    return head + tr.tobytes() + struct.pack("<H", cv.shape[0]) + cv.tobytes()


def decode(data: bytes) -> dict | None:
    """Decode a KFLL packet (tests / tools). Returns a dict or ``None`` if malformed."""
    try:
        magic, ptype, version, _ = _HEADER.unpack_from(data, 0)
        if magic != MAGIC or version != VERSION:
            return None
        off = 8
        (n,) = struct.unpack_from("<H", data, off)
        off += 2
        subject = data[off:off + n].decode("utf-8")
        off += n
        (static_id,) = struct.unpack_from("<I", data, off)
        off += 4
        if ptype == TYPE_STATIC:
            if zlib.crc32(data[off:]) & 0xFFFFFFFF != static_id:
                return None
            role, nb = struct.unpack_from("<BH", data, off)
            off += 3
            bones = []
            for _ in range(nb):
                ln = data[off]
                name = data[off + 1: off + 1 + ln].decode("utf-8")
                off += 1 + ln
                (p,) = struct.unpack_from("<h", data, off)
                off += 2
                bones.append((name, p))
            (nc,) = struct.unpack_from("<H", data, off)
            off += 2
            curves = []
            for _ in range(nc):
                ln = data[off]
                curves.append(data[off + 1: off + 1 + ln].decode("utf-8"))
                off += 1 + ln
            if off != len(data):
                return None
            return {"type": TYPE_STATIC, "subject": subject, "static_id": static_id, "role": role,
                    "bones": bones, "curves": curves}
        if ptype == TYPE_FRAME:
            seq, ts = struct.unpack_from("<Id", data, off)
            off += 12
            (nb,) = struct.unpack_from("<H", data, off)
            off += 2
            tr = np.frombuffer(data, dtype="<f4", count=nb * 7, offset=off).reshape(nb, 7)
            off += nb * 28
            (nc,) = struct.unpack_from("<H", data, off)
            off += 2
            cv = np.frombuffer(data, dtype="<f4", count=nc, offset=off)
            off += nc * 4
            if off != len(data):
                return None
            return {"type": TYPE_FRAME, "subject": subject, "static_id": static_id, "frame_seq": seq,
                    "timestamp_s": ts, "transforms": tr.astype(np.float64), "curves": cv.astype(np.float64)}
    except (struct.error, UnicodeDecodeError, ValueError, IndexError):
        return None
    return None


def w_to_u_positions(p_w: np.ndarray) -> np.ndarray:
    """Hub world metres -> Unreal centimetres: ``100 (x, -y, z)``."""
    p = np.asarray(p_w, dtype=np.float64)
    return 100.0 * p * np.array([1.0, -1.0, 1.0])


def w_to_u_quats(q_wxyz: np.ndarray) -> np.ndarray:
    """Hub quaternions ``(w, x, y, z)`` -> Unreal quaternions in wire order ``(x, y, z, w)``:
    ``(w, x, y, z)_W -> (w, -x, y, -z)_U``."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.stack((-q[..., 1], q[..., 2], -q[..., 3], q[..., 0]), axis=-1)


def pose_to_ue_transforms(pose: "PoseResult") -> np.ndarray:
    """``(64, 7)`` parent-relative transforms in the Unreal frame (cm, xyzw)."""
    t = w_to_u_positions(pose.bone_local_pos)
    q = w_to_u_quats(pose.bone_local_rot)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return np.concatenate((t, q), axis=-1)


class LiveLinkOutput:
    """Sends the ``KiFive`` (Animation) and ``KiFive_Face`` (Basic) subjects over UDP.

    ``sockaddr``: the already resolved ``(ip, port)`` of a host name (else it is resolved in the
    background; packets are dropped until it is); ``resolver``: see :class:`~.target.UdpTarget`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 39600, subject: str = "KiFive",
                 face_subject: str | None = "KiFive_Face", static_interval_s: float = 1.0,
                 sock: socket.socket | None = None, sockaddr: tuple[str, int] | None = None,
                 resolver: Callable[[str, int], str] | None = None) -> None:
        self.target = UdpTarget(host, port, sockaddr=sockaddr, resolver=resolver)
        self.subject = subject
        self.face_subject = face_subject
        self.static_interval_s = float(static_interval_s)
        self._own_sock = sock is None
        self.sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self._static_body, self._static_id = encode_static(subject, ROLE_ANIMATION, BONES, PARENTS, CURVE_NAMES)
        if face_subject:
            self._face_static, self._face_id = encode_static(face_subject, ROLE_BASIC, (), (), FACE_CURVE_NAMES)
        else:
            self._face_static, self._face_id = b"", 0
        self._last_static = -1e18
        self._seq = 0
        self._face_seq = 0
        self.packets_sent = 0
        self.errors = 0
        self.last_error: str | None = None

    @property
    def addr(self) -> tuple[str, int]:
        """The configured ``(host, port)``."""
        return self.target.addr

    def _send(self, data: bytes, sa: tuple[str, int]) -> None:
        try:
            self.sock.sendto(data, sa)
            self.packets_sent += 1
        except (BlockingIOError, InterruptedError):
            self.errors += 1
        except OSError as e:          # network unreachable etc.: keep running
            self.errors += 1
            self.last_error = str(e)

    def packets(self, pose: "PoseResult", now_s: float | None = None) -> list[bytes]:
        """The datagrams :meth:`send` would send for ``pose`` (STATIC first when due)."""
        now = hub_now_s() if now_s is None else float(now_s)
        out: list[bytes] = []
        if now - self._last_static >= self.static_interval_s:
            out.append(self._static_body)
            if self._face_static:
                out.append(self._face_static)
            self._last_static = now
        ts = pose.timestamp_ns / 1e9
        values = pose.curve_values
        out.append(encode_frame(self.subject, self._static_id, self._seq, ts, pose_to_ue_transforms(pose), values))
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        if self._face_static:
            face_vals = [float(pose.curves.get(n, 0.0)) for n in FACE_CURVE_NAMES]
            out.append(encode_frame(self.face_subject, self._face_id, self._face_seq, ts,
                                    np.zeros((0, 7)), face_vals))
            self._face_seq = (self._face_seq + 1) & 0xFFFFFFFF
        return out

    def send(self, pose: "PoseResult") -> None:
        """Send one pose (and the STATIC packets every ``static_interval_s``)."""
        sa = self.target.sockaddr
        if sa is None:                # host name not resolved (yet): never resolve per packet
            self.errors += 1
            self.last_error = self.target.error or f"resolving {self.target.host!r}"
            return
        for pkt in self.packets(pose):
            self._send(pkt, sa)

    def force_static(self) -> None:
        """Re-send STATIC with the next frame (e.g. after Unreal restarted)."""
        self._last_static = -1e18

    def set_target(self, host: str, port: int, sockaddr: tuple[str, int] | None = None) -> None:
        """Change the destination (``sockaddr``: the resolved address of a host name, if known)."""
        self.target.set(host, port, sockaddr)
        self.force_static()

    def close(self) -> None:
        if self._own_sock:
            try:
                self.sock.close()
            except OSError:
                pass

    def stats(self) -> dict:
        return {**self.target.stats(), "subject": self.subject,
                "face_subject": self.face_subject, "packets": self.packets_sent, "errors": self.errors,
                "last_error": self.last_error, "static_id": self._static_id}
