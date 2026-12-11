"""Phone <-> hub UDP endpoint (SPEC 3, 4): phone registry, CONFIG / COMMAND, clock-sync pings,
FRAME intake, liveness and per-phone statistics; plus the discovery BEACON broadcaster.

One asyncio datagram endpoint on port 39500 serves all phones. Phones are keyed by ``device_id``
(16 lowercase hex chars); a phone's address is the source address of its latest packet (each
phone uses a single socket, SPEC 3), and every reply goes there.

* **HELLO** registers / updates the phone and is always answered with CONFIG (the phone repeats
  HELLO every second until a CONFIG arrives). **STATUS** updates the phone's state; while the
  reported state differs from the desired mode the CONFIG is re-sent every ``config_resend_s``
  (UDP may lose it). A phone first seen through FRAME / STATUS / PONG (e.g. after a hub restart,
  when the phones keep streaming without a new HELLO) also gets a CONFIG.
* **SYNC**: every online phone is pinged at ``sync_fast_hz`` for ``sync_fast_s`` after it comes
  online (first contact, return after a timeout, or a new source port = app restart), then at
  ``sync_slow_hz``. PONGs are matched against the outstanding pings (sequence number and echoed
  send time) and fed into the phone's :class:`~kifive_hub.clocksync.ClockModel`.
* **FRAME**: decoded, its effective capture time (SPEC 2.2) mapped to hub time with the clock
  model and handed to ``on_frame(phone, pkt, t_capture_hub_ns, t_recv_hub_ns)``. Frames that arrive
  before the clock model is ready are counted and dropped.
* **Clock jumps**: when a phone's clock model restarts (3 consecutive pongs far off the model:
  phone reboot, hub suspend), the phone is re-synced at the fast rate and ``on_event("clock_reset")``
  lets the app forget the frames mapped with the old model.
* **Liveness**: a phone with no packet for ``phone_timeout_s`` (3 s) is offline (kept in the
  registry, not pinged).
* **Stats** per phone: frame rate, loss from ``frame_seq`` gaps (u32 wrap, reordering and phone
  restarts handled), latency percentiles (arrival - capture, plausible values only, SPEC 2.2),
  inference time, clock statistics.

Every hub timestamp comes from :func:`kifive_hub.clock.now_ns` (SPEC 2.2). The socket is made by
:func:`make_udp_socket`: on Windows it disables the reporting of ICMP port-unreachable as
``WSAECONNRESET`` on later receives (``SIO_UDP_CONNRESET``), which otherwise stops the
ProactorEventLoop's datagram read loop for good on Python < 3.13.16 / 3.14.8 (one phone app
closing would cut off every phone). As a safety net the endpoint is re-created when nothing has
been received for ``rx_watchdog_s`` while phones are online.

The beacon (SPEC 4.6) goes to ``255.255.255.255`` and to the directed broadcast address of every
IPv4 interface, enumerated with ``SIOCGIFADDR`` / ``SIOCGIFNETMASK`` ioctls (Linux, macOS, BSD)
and, where those are unavailable (Windows), the host's addresses with a /24 assumption.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import struct
import sys
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import protocol as P
from ..clock import now_ns, now_s
from ..clocksync import ClockModel
from ..config import NetworkConfig

__all__ = [
    "BeaconSender",
    "Phone",
    "SeqTracker",
    "UdpHub",
    "beacon_payload",
    "broadcast_targets",
    "disable_udp_connreset",
    "ipv4_interfaces",
    "local_ip_toward",
    "make_udp_socket",
    "normalize_device_id",
    "parse_beacon",
]

log = logging.getLogger(__name__)

_U32 = 1 << 32

#: A FRAME's latency (arrival - mapped capture time) outside this range is physically impossible
#: (SPEC 2.2: the engine drops such frames as ``bad_time``); it is not added to the statistics.
LATENCY_PLAUSIBLE_NS = (-100_000_000, 1_000_000_000)


def normalize_device_id(v: Any) -> str | None:
    """A device id from JSON (hex string or int) -> 16 lowercase hex chars, or ``None`` if invalid."""
    try:
        if isinstance(v, int) and not isinstance(v, bool):
            n = v
        elif isinstance(v, str) and 0 < len(v.strip()) <= 16:
            n = int(v.strip(), 16)
        else:
            return None
    except ValueError:
        return None
    if not 0 <= n < (1 << 64):
        return None
    return P.device_id_from_int(n)


# ============================================================================================
# per-phone statistics
# ============================================================================================


class SeqTracker:
    """Loss accounting from ``frame_seq`` (u32, wraps).

    Sequence numbers are unwrapped to a monotonic integer line. A jump of more than
    ``restart_gap`` in either direction is a phone restart (counters continue, the window is
    reset). ``loss_ratio`` is computed over the last ``window`` received frames:
    ``1 - received / (max - min + 1)``; ``lost`` accumulates gaps (a late, reordered frame gives
    its count back).
    """

    def __init__(self, window: int = 300, restart_gap: int = 10_000) -> None:
        self.restart_gap = int(restart_gap)
        self._win: deque[int] = deque(maxlen=int(window))
        self._last_raw: int | None = None
        self._last = 0
        self._max = 0
        self.received = 0
        self.lost = 0
        self.duplicates = 0
        self.reordered = 0
        self.restarts = 0

    def add(self, seq: int) -> None:
        seq = int(seq) & 0xFFFFFFFF
        self.received += 1
        if self._last_raw is None:
            self._last_raw, self._last, self._max = seq, seq, seq
            self._win.append(seq)
            return
        diff = (seq - self._last_raw) % _U32
        if diff == 0:
            self.duplicates += 1
            self.received -= 1
            return
        u = self._last + diff if diff < _U32 // 2 else self._last - (_U32 - diff)
        if abs(u - self._max) > self.restart_gap:
            self.restarts += 1
            self._win.clear()
            self._last_raw, self._last, self._max = seq, u, u
            self._win.append(u)
            return
        if u > self._max:
            self.lost += u - self._max - 1
            self._max = u
        else:
            self.reordered += 1
            if self.lost > 0:
                self.lost -= 1
        self._last_raw, self._last = seq, u
        self._win.append(u)

    def loss_ratio(self) -> float:
        n = len(self._win)
        if n < 2:
            return 0.0
        span = max(self._win) - min(self._win) + 1
        return float(min(1.0, max(0.0, 1.0 - n / span)))


def _pct(values: Iterable[float], qs: tuple[float, ...]) -> list[float | None]:
    a = np.fromiter(values, dtype=np.float64)
    if a.size == 0:
        return [None] * len(qs)
    return [float(v) for v in np.percentile(a, qs)]


# HELLO / STATUS bodies come from any host on the LAN: the dashboard only gets values of the
# documented types (SPEC 4.3), anything else becomes None.
def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def _int(v: Any) -> int | None:
    f = _num(v)
    return None if f is None or not f.is_integer() else int(f)


def _str(v: Any, max_len: int = 200) -> str | None:
    return v[:max_len] if isinstance(v, str) else None


def _bool(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


_CAMERA_FIELDS: dict[str, Callable[[Any], Any]] = {
    "camera_id": _str, "width": _int, "height": _int, "fps": _num, "timestamp_source": _str,
    "sensor_orientation": _int, "upright_rotation_deg": _num, "focus_locked": _bool, "exposure_locked": _bool,
    "exposure_ns": _int, "iso": _int}
#: STATUS ``stats`` per-stage times of the phone's pipeline (ms, medians over its recent frames;
#: SPEC 4.3). ``det_ms`` is a spec key (0 = unknown), the others are optional keys of newer apps.
_TIMING_KEYS = ("frame_ms", "copy_ms", "sample_ms", "pose_ms", "decode_ms", "det_ms", "det_input_ms", "det_run_ms")
_MODEL_FIELDS: dict[str, Callable[[Any], Any]] = {"id": _str, "layout_id": _int, "backend": _str, "loaded": _bool,
                                                  "precision": _str, "error": _str, "detail": _str}


@dataclass
class Phone:
    """Registry entry of one phone."""

    device_id: str
    addr: tuple[str, int] | None = None
    info: dict = field(default_factory=dict)          # latest HELLO / STATUS body (SPEC 4.3)
    hello: dict = field(default_factory=dict)         # latest HELLO body
    first_seen_ns: int = 0
    last_seen_ns: int = 0
    last_hello_ns: int = 0
    last_status_ns: int = 0
    online: bool = False
    clock: ClockModel = field(default_factory=ClockModel)
    # CONFIG / sync
    configured: bool = False
    config_sent_ns: int = 0
    configs_sent: int = 0
    last_config: dict = field(default_factory=dict)
    sync_fast_until_ns: int = 0
    next_ping_ns: int = 0
    ping_seq: int = 0
    pending_pings: OrderedDict[int, int] = field(default_factory=OrderedDict)
    pings_sent: int = 0
    pongs: int = 0
    pongs_rejected: int = 0
    # the accepted pongs behind the current clock model, (t_hub_send, t_phone_recv, t_phone_send,
    # t_hub_recv): a recording starts with them so that replay maps frames like the live hub
    pong_log: deque = field(default_factory=deque)
    # frames
    seq: SeqTracker = field(default_factory=SeqTracker)
    frames: int = 0
    frames_no_clock: int = 0
    last_frame: P.FramePacket | None = None
    last_frame_recv_ns: int = 0
    last_capture_hub_ns: int = 0
    arrivals: deque = field(default_factory=lambda: deque(maxlen=240))
    latency_ns: deque = field(default_factory=lambda: deque(maxlen=300))
    infer_ms: deque = field(default_factory=lambda: deque(maxlen=120))
    recent: deque = field(default_factory=lambda: deque(maxlen=120))   # (effective phone ts, FramePacket)
    packets: int = 0
    name_override: str | None = None

    # ------------------------------------------------------------------ views
    @property
    def name(self) -> str:
        if self.name_override:
            return self.name_override
        n = self.info.get("name")
        return str(n) if n else self.device_id[-6:]

    @property
    def state(self) -> str | None:
        s = self.info.get("state")
        return str(s) if s else None

    @property
    def camera(self) -> dict:
        c = self.info.get("camera")
        return c if isinstance(c, dict) else {}

    @property
    def model(self) -> dict:
        m = self.info.get("model")
        return m if isinstance(m, dict) else {}

    @property
    def phone_stats(self) -> dict:
        s = self.info.get("stats")
        return s if isinstance(s, dict) else {}

    def camera_size(self) -> tuple[int, int] | None:
        """``(w, h)`` of the keypoint pixel frame: the latest FRAME, else the camera in STATUS."""
        if self.last_frame is not None and self.last_frame.image_w > 0:
            return int(self.last_frame.image_w), int(self.last_frame.image_h)
        try:
            w, h = int(self.camera.get("width") or 0), int(self.camera.get("height") or 0)
        except (TypeError, ValueError):
            return None
        return (w, h) if w > 0 and h > 0 else None

    def intrinsics_hint(self) -> list[float] | None:
        h = self.camera.get("intrinsics_hint")
        if isinstance(h, list) and len(h) >= 4 and all(isinstance(v, (int, float)) for v in h[:5]):
            return [float(v) for v in h[:5]]
        return None

    def distortion_hint(self) -> list[float] | None:
        h = self.camera.get("distortion_hint")
        if isinstance(h, list) and len(h) >= 5 and all(isinstance(v, (int, float)) for v in h[:5]):
            return [float(v) for v in h[:5]]
        return None

    def upright_deg(self) -> float | None:
        """``camera.upright_rotation_deg`` from HELLO / STATUS (SPEC 4.7), if the phone sent a number."""
        return _num(self.camera.get("upright_rotation_deg"))

    def model_status(self) -> dict:
        """``model`` from STATUS with the documented keys and types (SPEC 4.3; others are None)."""
        m = self.model
        return {k: f(m.get(k)) for k, f in _MODEL_FIELDS.items()}

    def model_layout_id(self) -> int | None:
        """``model.layout_id`` from STATUS: the keypoint layout of the model the phone runs."""
        return _int(self.model.get("layout_id"))

    def fps(self, now_ns: int, window_s: float = 2.0) -> float:
        a = [t for t in self.arrivals if now_ns - t <= window_s * 1e9]
        if len(a) < 2:
            return 0.0
        span = (a[-1] - a[0]) / 1e9
        return (len(a) - 1) / span if span > 0 else 0.0

    def frame_near(self, effective_phone_ts_ns: int, tol_ns: int = 25_000_000) -> P.FramePacket | None:
        """The buffered FRAME whose effective capture time is closest to the given phone time."""
        best, best_dt = None, tol_ns + 1
        for ts, pkt in self.recent:
            dt = abs(ts - effective_phone_ts_ns)
            if dt < best_dt:
                best, best_dt = pkt, dt
        return best if best_dt <= tol_ns else None

    def to_json(self, now_ns: int) -> dict:
        """Dashboard row (SPEC 5 /api/state)."""
        lat = _pct(self.latency_ns, (50.0, 90.0, 99.0))
        cs = self.clock.stats()
        cs["offset_now_ms"] = self.clock.offset_at(now_ns) / 1e6 if self.clock.ready else None
        st = self.phone_stats
        infer = float(np.median(self.infer_ms)) if self.infer_ms else _num(st.get("infer_ms"))
        cam = self.camera
        return {
            "device_id": self.device_id,
            "name": self.name,
            "online": self.online,
            "addr": None if self.addr is None else f"{self.addr[0]}:{self.addr[1]}",
            "state": _str(self.state),
            "desired_mode": self.last_config.get("mode"),
            "configured": self.configured,
            "device_model": _str(self.info.get("device_model")),
            "soc": _str(self.info.get("soc")),
            "android_sdk": _int(self.info.get("android_sdk")),
            "app_version": _str(self.info.get("app_version")),
            "camera": {k: f(cam.get(k)) for k, f in _CAMERA_FIELDS.items()},
            "model": self.model_status(),
            "fps": round(self.fps(now_ns), 2),
            "phone_fps": _num(st.get("fps")),
            "infer_ms": None if infer is None else round(float(infer), 2),
            "dropped": _int(st.get("dropped")),
            "battery_pct": _num(st.get("battery_pct")),
            "battery_temp_c": _num(st.get("battery_temp_c")),
            "thermal_status": _int(st.get("thermal_status")),
            "charging": _bool(st.get("charging")),
            # optional STATUS keys of newer apps (None = not reported): power and build state, the
            # camera's delivered rate, per-stage timings, the phone's own capture intervals
            "power_save": _bool(st.get("power_save")),
            "sustained_perf": _bool(st.get("sustained_perf")),
            "debuggable": _bool(st.get("debuggable")),
            "thermal_headroom": _num(st.get("thermal_headroom")),
            "camera_fps": _num(st.get("camera_fps")),
            "timings_ms": {k: _num(st.get(k)) for k in _TIMING_KEYS},
            "det_per_s": _num(st.get("det_per_s")),
            "phone_interval_ms": {q: _num(st.get(f"interval_{q}_ms")) for q in ("p50", "p90", "max")},
            "ts_converted": None if self.last_frame is None else self.last_frame.ts_converted,
            "frames": self.frames,
            "frames_no_clock": self.frames_no_clock,
            "loss_pct": round(100.0 * self.seq.loss_ratio(), 2),
            "lost_total": self.seq.lost,
            "latency_ms": {"p50": None if lat[0] is None else lat[0] / 1e6,
                           "p90": None if lat[1] is None else lat[1] / 1e6,
                           "p99": None if lat[2] is None else lat[2] / 1e6},
            "last_frame_age_ms": None if not self.last_frame_recv_ns else (now_ns - self.last_frame_recv_ns) / 1e6,
            "last_seen_age_ms": None if not self.last_seen_ns else (now_ns - self.last_seen_ns) / 1e6,
            "image_size": None if self.camera_size() is None else list(self.camera_size()),
            "person": None if self.last_frame is None else self.last_frame.has_person,
            "clock": cs,
            "pings_sent": self.pings_sent,
            "pongs": self.pongs,
            "pongs_rejected": self.pongs_rejected,
        }


# ============================================================================================
# addresses and interfaces
# ============================================================================================

_LOCAL_IP_CACHE: dict[str, tuple[float, str]] = {}


#: ``WSAIoctl`` control codes (mstcpip.h): report ICMP port / network unreachable on later receives.
SIO_UDP_CONNRESET = 0x9800000C
SIO_UDP_NETRESET = 0x9800000F


def disable_udp_connreset(sock: socket.socket) -> bool:
    """Windows: stop reporting ICMP "port unreachable" (and "network unreachable") of an earlier
    ``sendto`` as a ``WSAECONNRESET`` on the next receive of this UDP socket. Python's
    ``socket.ioctl`` does not accept these codes, so ``WSAIoctl`` is called through ctypes.
    Returns ``True`` when both were disabled (always ``False`` on other platforms, which do not
    report ICMP errors on unconnected UDP sockets)."""
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        ws2 = ctypes.WinDLL("ws2_32")
        fn = ws2.WSAIoctl
        fn.argtypes = [ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    except (OSError, AttributeError) as e:
        log.warning("cannot disable UDP connection-reset reports: %s", e)
        return False
    ok = True
    for code in (SIO_UDP_CONNRESET, SIO_UDP_NETRESET):
        off = ctypes.c_uint32(0)                         # FALSE
        returned = ctypes.c_uint32(0)
        if fn(sock.fileno(), code, ctypes.byref(off), ctypes.sizeof(off), None, 0, ctypes.byref(returned),
              None, None) != 0:
            log.warning("WSAIoctl(0x%08X) failed: error %d", code, ws2.WSAGetLastError())
            ok = False
    return ok


def make_udp_socket(host: str, port: int, rcvbuf: int = 4 << 20) -> socket.socket:
    """A non-blocking IPv4 UDP socket bound to ``(host, port)`` for an asyncio datagram endpoint:
    ``SO_RCVBUF`` raised to ``rcvbuf`` or as far as the OS allows (bursts of FRAMEs from many
    phones; ``0`` keeps the default) and, on Windows, connection-reset reports disabled
    (:func:`disable_udp_connreset`)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        size = int(rcvbuf)
        while size > 0:
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, size)
                break
            except OSError:          # macOS / BSD refuse a size above kern.ipc.maxsockbuf (Linux caps it)
                size = size // 2 if size > 1 << 16 else 0
        disable_udp_connreset(sock)
        sock.bind((host, int(port)))
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


def local_ip_toward(remote_ip: str) -> str:
    """The local IPv4 address the OS would use to reach ``remote_ip`` (no packet is sent)."""
    hit = _LOCAL_IP_CACHE.get(remote_ip)
    now = now_s()
    if hit is not None and now - hit[0] < 30.0:
        return hit[1]
    ip = "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((remote_ip, 9))
            ip = s.getsockname()[0]
    except OSError:
        pass
    _LOCAL_IP_CACHE[remote_ip] = (now, ip)
    return ip


def _ioctl_ipv4(name: str) -> tuple[str, str] | None:
    """``(address, netmask)`` of an interface via ioctl (Linux / macOS / BSD), or ``None``."""
    try:
        import fcntl
    except ImportError:                                   # Windows
        return None
    if sys.platform.startswith("linux"):
        siocgifaddr, siocgifnetmask = 0x8915, 0x891B
    elif sys.platform == "darwin" or "bsd" in sys.platform:
        siocgifaddr, siocgifnetmask = 0xC0206921, 0xC0206925
    else:
        return None
    req = struct.pack("256s", name.encode("utf-8")[:15])
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            # struct ifreq: 16-byte name, then a sockaddr_in whose sin_addr sits at offset 20 on
            # both Linux (family u16, port u16) and BSD (len u8, family u8, port u16).
            addr = socket.inet_ntoa(fcntl.ioctl(s.fileno(), siocgifaddr, req)[20:24])
            mask = socket.inet_ntoa(fcntl.ioctl(s.fileno(), siocgifnetmask, req)[20:24])
    except OSError:
        return None
    return addr, mask


def ipv4_interfaces() -> list[dict]:
    """IPv4 interfaces as ``{"name", "address", "netmask", "broadcast"}`` (loopback excluded).

    Uses ioctls per interface name where available; otherwise (Windows, restricted sandboxes)
    the host name's addresses and the primary outbound address with an assumed /24 netmask.
    """
    out: list[dict] = []
    seen: set[str] = set()
    try:
        names = [n for _, n in socket.if_nameindex()]
    except (OSError, AttributeError):
        names = []
    for name in names:
        r = _ioctl_ipv4(name)
        if r is None:
            continue
        addr, mask = r
        if addr.startswith("127.") or addr in seen:
            continue
        try:
            net = ipaddress.IPv4Network(f"{addr}/{mask}", strict=False)
        except ValueError:
            continue
        bcast = str(net.broadcast_address) if net.prefixlen < 31 else None
        out.append({"name": name, "address": addr, "netmask": mask, "broadcast": bcast})
        seen.add(addr)
    if not out:
        cands: list[str] = []
        try:
            cands += [ai[4][0] for ai in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
        except OSError:
            pass
        primary = local_ip_toward("192.0.2.1")         # TEST-NET-1: never contacted
        cands.append(primary)
        for addr in cands:
            if addr.startswith("127.") or addr in seen:
                continue
            net = ipaddress.IPv4Network(f"{addr}/24", strict=False)
            out.append({"name": "?", "address": addr, "netmask": "255.255.255.0",
                        "broadcast": str(net.broadcast_address)})
            seen.add(addr)
    return out


def broadcast_targets(extra: Iterable[str] = (), include_limited: bool = True) -> list[str]:
    """Beacon destinations: ``255.255.255.255``, each interface's directed broadcast, ``extra``."""
    targets: list[str] = ["255.255.255.255"] if include_limited else []
    for itf in ipv4_interfaces():
        b = itf.get("broadcast")
        if b and b not in targets:
            targets.append(b)
    for e in extra:
        if e and e not in targets:
            targets.append(e)
    return targets


# ============================================================================================
# the endpoint
# ============================================================================================

ConfigFn = Callable[[Phone], dict]
FrameFn = Callable[[Phone, P.FramePacket, int, int], None]
DatagramFn = Callable[[bytes, int], None]
EventFn = Callable[[str, Phone], None]


class UdpHub(asyncio.DatagramProtocol):
    """The hub side of the KFV1 protocol (see module docstring)."""

    def __init__(self, cfg: NetworkConfig, *, config_for: ConfigFn, on_frame: FrameFn | None = None,
                 on_datagram: DatagramFn | None = None, on_event: EventFn | None = None,
                 clock: Callable[[], int] = now_ns, validate_pongs: bool = True,
                 max_pending_pings: int = 32, rx_watchdog_s: float = 2.0) -> None:
        self.cfg = cfg
        self.config_for = config_for
        self.on_frame = on_frame
        self.on_datagram = on_datagram
        self.on_event = on_event
        self._clock = clock
        self.validate_pongs = bool(validate_pongs)
        self.max_pending_pings = int(max_pending_pings)
        # below the liveness timeout, so that the phones are still "online" when it fires
        self.rx_watchdog_ns = int(min(float(rx_watchdog_s), 0.67 * float(cfg.phone_timeout_s)) * 1e9)
        self.phones: dict[str, Phone] = {}
        self.transport: asyncio.DatagramTransport | None = None
        self.port: int | None = None
        self._tasks: list[asyncio.Task] = []
        self.packets_in = 0
        self.bytes_in = 0
        self.packets_bad = 0
        self.packets_out = 0
        self.send_errors = 0
        self.handler_errors = 0
        self.tap_errors = 0
        self.socket_errors = 0
        self.reopens = 0
        self.last_rx_ns = 0
        self._reopened_ns = 0
        self._error_logged_ns: int | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Bind the socket and start the ping and liveness tasks."""
        loop = asyncio.get_running_loop()
        sock = make_udp_socket(self.cfg.bind, int(self.cfg.udp_port))
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, sock=sock)
        self.port = int(sock.getsockname()[1])
        self._reopened_ns = self._clock()
        self._tasks = [asyncio.create_task(self._ping_loop(), name="kf-ping"),
                       asyncio.create_task(self._liveness_loop(), name="kf-liveness")]
        log.info("UDP listening on %s:%d", self.cfg.bind, self.port)

    async def reopen(self) -> bool:
        """Replace the socket and transport, on the same port (the receive watchdog's remedy for a
        transport whose read loop has stopped). Returns ``True`` when the new endpoint is up."""
        self.reopens += 1
        self._reopened_ns = self._clock()
        old, self.transport = self.transport, None
        if old is not None:
            old.close()                                  # the socket is closed by a later loop callback
        loop = asyncio.get_running_loop()
        for attempt in range(40):
            try:
                sock = make_udp_socket(self.cfg.bind, int(self.port or self.cfg.udp_port))
                break
            except OSError as e:
                if attempt == 39:
                    log.error("cannot re-create the UDP endpoint on port %s: %s", self.port, e)
                    return False
                await asyncio.sleep(0.05)
        try:
            self.transport, _ = await loop.create_datagram_endpoint(lambda: self, sock=sock)
        except BaseException:
            sock.close()
            raise
        return True

    def attach_transport(self, transport: asyncio.DatagramTransport | None) -> None:
        """Use an existing transport (tests / replay); no background tasks are started."""
        self.transport = transport

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    # ------------------------------------------------------------------ DatagramProtocol
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        t = self._clock()
        self.last_rx_ns = t
        try:
            self.handle(data, addr, t)
        except Exception:                                   # never let one packet kill the endpoint
            self.handler_errors += 1
            log.exception("error handling a datagram from %s", addr)

    def error_received(self, exc: Exception) -> None:
        # ICMP port unreachable (a phone app closed) where the platform reports it; on a Windows
        # ProactorEventLoop of an affected Python this used to stop the read loop (see the
        # module docstring), so it is not hidden at debug level
        self.socket_errors += 1
        now = self._clock()
        if self._error_logged_ns is None or now - self._error_logged_ns > 10_000_000_000:
            self._error_logged_ns = now
            log.warning("UDP socket error (%d so far): %s", self.socket_errors, exc)

    # ------------------------------------------------------------------ dispatch
    def handle(self, data: bytes, addr: tuple[str, int] | None, t_recv_ns: int) -> None:
        """Process one incoming datagram received at hub time ``t_recv_ns``."""
        self.packets_in += 1
        self.bytes_in += len(data)
        if self.on_datagram is not None:
            try:                                         # the recorder tap must never stop the intake
                self.on_datagram(data, t_recv_ns)
            except Exception:
                self.tap_errors += 1
                if self.tap_errors == 1:
                    log.exception("datagram tap failed (logged once)")
        msg = P.decode(data)
        if msg is None:
            self.packets_bad += 1
            return
        if isinstance(msg, P.FramePacket):
            self._on_frame(msg, addr, t_recv_ns)
        elif isinstance(msg, P.SyncPong):
            self._on_pong(msg, addr, t_recv_ns)
        elif isinstance(msg, P.JsonMessage):
            if msg.type in (P.MSG_HELLO, P.MSG_STATUS):
                self._on_json(msg, addr, t_recv_ns)
            # CONFIG / COMMAND / BEACON are hub -> phone messages: another hub on the LAN; ignore.
        # SYNC_PING is hub -> phone as well: ignore.

    def _phone(self, device_id: str, addr: tuple[str, int] | None, t_ns: int,
               info: dict | None = None) -> tuple[Phone, bool]:
        """Registry entry for ``device_id`` (created if new), touched by a packet from ``addr``
        (``info``: a HELLO / STATUS body). Returns ``(phone, came_online)``."""
        ph = self.phones.get(device_id)
        new = ph is None
        if ph is None:
            ph = Phone(device_id=device_id, first_seen_ns=t_ns)
            self.phones[device_id] = ph
        if info is not None:
            ph.info = info
        ph.packets += 1
        came_online = not ph.online or (addr is not None and ph.addr is not None and addr != ph.addr)
        if addr is not None:
            ph.addr = addr
        ph.last_seen_ns = t_ns
        if came_online:
            ph.online = True
            ph.sync_fast_until_ns = t_ns + int(self.cfg.sync_fast_s * 1e9)
            ph.next_ping_ns = t_ns                       # ping right away
            ph.pending_pings.clear()
            self._event("new" if new else "online", ph)
        return ph, came_online

    def _event(self, kind: str, ph: Phone) -> None:
        if kind in ("new", "online", "offline"):
            log.info("phone %s (%s) %s%s", ph.device_id, ph.name, kind,
                     "" if ph.addr is None else f" at {ph.addr[0]}:{ph.addr[1]}")
        if self.on_event is not None:
            try:
                self.on_event(kind, ph)
            except Exception:
                log.exception("phone event handler failed")

    def _on_json(self, msg: P.JsonMessage, addr: tuple[str, int] | None, t: int) -> None:
        did = normalize_device_id(msg.body.get("device_id"))
        if did is None:
            self.packets_bad += 1
            return
        old_name = self.phones[did].name if did in self.phones else None
        ph, _ = self._phone(did, addr, t, msg.body)
        if msg.type == P.MSG_HELLO:
            ph.hello = msg.body
            ph.last_hello_ns = t
            self.send_config(ph)                     # always answer HELLO
        else:
            ph.last_status_ns = t
            desired = self.config_for(ph).get("mode")
            stale = t - ph.config_sent_ns > self.cfg.config_resend_s * 1e9
            if (not ph.configured or (desired is not None and ph.state != desired)) and stale:
                self.send_config(ph)
        if old_name is not None and ph.name != old_name:
            self._event("info", ph)

    def _on_frame(self, pkt: P.FramePacket, addr: tuple[str, int] | None, t: int) -> None:
        ph, _ = self._phone(pkt.device_id, addr, t)
        if not ph.configured and t - ph.config_sent_ns > self.cfg.config_resend_s * 1e9:
            self.send_config(ph)                     # streaming phone we have not configured (hub restart)
        ph.frames += 1
        ph.seq.add(pkt.frame_seq)
        ph.arrivals.append(t)
        ph.infer_ms.append(pkt.infer_time_ms)
        ph.last_frame = pkt
        ph.last_frame_recv_ns = t
        ph.recent.append((pkt.effective_ts_ns, pkt))
        if not ph.clock.ready:
            ph.frames_no_clock += 1
            return
        t_cap = ph.clock.phone_to_hub(pkt.effective_ts_ns)
        ph.last_capture_hub_ns = t_cap
        lo, hi = LATENCY_PLAUSIBLE_NS
        if lo <= t - t_cap <= hi:                    # else the engine drops it as bad_time
            ph.latency_ns.append(t - t_cap)
        if self.on_frame is not None:
            self.on_frame(ph, pkt, t_cap, t)

    def _on_pong(self, pong: P.SyncPong, addr: tuple[str, int] | None, t: int) -> None:
        ph, _ = self._phone(pong.device_id, addr, t)
        t_send = ph.pending_pings.pop(pong.seq, None)
        if self.validate_pongs and (t_send is None or t_send != pong.t_hub_send_ns):
            ph.pongs_rejected += 1
            return
        resets = ph.clock.resets
        if ph.clock.add_pong(pong.t_hub_send_ns, pong.t_phone_recv_ns, pong.t_phone_send_ns, t):
            ph.pongs += 1
            if ph.clock.resets != resets:
                # the clock model restarted (phone or hub clock jump): re-sync at the fast rate and
                # let the app forget the frames mapped with the old model
                ph.pong_log.clear()
                ph.latency_ns.clear()
                ph.sync_fast_until_ns = t + int(self.cfg.sync_fast_s * 1e9)
                ph.next_ping_ns = t
                log.warning("phone %s (%s): clock jump, clock model restarted", ph.device_id, ph.name)
                self._event("clock_reset", ph)
            ph.pong_log.append((pong.t_hub_send_ns, pong.t_phone_recv_ns, pong.t_phone_send_ns, t))
            while len(ph.pong_log) > ph.clock.num_samples:           # the model keeps its newest samples
                ph.pong_log.popleft()
        else:
            ph.pongs_rejected += 1
        if not ph.configured and t - ph.config_sent_ns > self.cfg.config_resend_s * 1e9:
            self.send_config(ph)

    # ------------------------------------------------------------------ sending
    def _send(self, data: bytes, addr: tuple[str, int] | None) -> bool:
        if self.transport is None or addr is None:
            return False
        try:
            self.transport.sendto(data, addr)
            self.packets_out += 1
            return True
        except OSError as e:
            self.send_errors += 1
            log.debug("send to %s failed: %s", addr, e)
            return False

    def send_config(self, ph: Phone) -> bool:
        """Send the phone its CONFIG (built by ``config_for``)."""
        body = self.config_for(ph)
        try:
            data = P.encode_json(P.MSG_CONFIG, body)
        except ValueError as e:
            log.error("CONFIG for %s not sent: %s", ph.device_id, e)
            return False
        ok = self._send(data, ph.addr)
        if ok:
            ph.configured = True
            ph.config_sent_ns = self._clock()
            ph.configs_sent += 1
            ph.last_config = body
        return ok

    def send_config_all(self) -> int:
        """Re-send CONFIG to every online phone (after a mode or settings change); one phone whose
        CONFIG cannot be built does not keep the others from getting theirs."""
        n = 0
        for ph in list(self.phones.values()):
            if not ph.online:
                continue
            try:
                n += bool(self.send_config(ph))
            except Exception:
                log.exception("CONFIG for %s not sent", ph.device_id)
        return n

    def send_command(self, device_id: str, cmd: dict) -> bool:
        """Send a COMMAND (SPEC 4.4) to one phone; ``False`` if it is unknown / has no address."""
        ph = self.phones.get(device_id)
        if ph is None or "cmd" not in cmd:
            return False
        return self._send(P.encode_json(P.MSG_COMMAND, cmd), ph.addr)

    def send_ping(self, ph: Phone) -> bool:
        seq = ph.ping_seq = (ph.ping_seq + 1) & 0xFFFFFFFF
        t = self._clock()
        ok = self._send(P.encode_ping(P.SyncPing(seq=seq, t_hub_send_ns=t)), ph.addr)
        if ok:
            ph.pending_pings[seq] = t
            while len(ph.pending_pings) > self.max_pending_pings:
                ph.pending_pings.popitem(last=False)
            ph.pings_sent += 1
        return ok

    def forget(self, device_id: str) -> bool:
        return self.phones.pop(device_id, None) is not None

    # ------------------------------------------------------------------ background tasks
    def _ping_interval_ns(self, ph: Phone, now: int) -> int:
        hz = self.cfg.sync_fast_hz if now < ph.sync_fast_until_ns else self.cfg.sync_slow_hz
        return int(1e9 / max(hz, 1e-3))

    def ping_due(self, now: int) -> None:
        """Send the pings that are due at hub time ``now`` (one scheduler step)."""
        for ph in list(self.phones.values()):
            if not ph.online or ph.addr is None or now < ph.next_ping_ns:
                continue
            self.send_ping(ph)
            ph.next_ping_ns = now + self._ping_interval_ns(ph, now)

    async def _ping_loop(self) -> None:
        while True:
            self.ping_due(self._clock())
            await asyncio.sleep(0.01)

    def check_liveness(self, now: int) -> None:
        timeout = int(self.cfg.phone_timeout_s * 1e9)
        for ph in list(self.phones.values()):
            if ph.online and now - ph.last_seen_ns > timeout:
                ph.online = False
                ph.pending_pings.clear()
                self._event("offline", ph)

    def receive_stalled(self, now: int) -> bool:
        """``True`` when phones are online but nothing has been received for the watchdog time
        (since the last datagram or the last (re)open): the transport no longer reads."""
        if self.transport is None or not any(p.online for p in self.phones.values()):
            return False
        return now - max(self.last_rx_ns, self._reopened_ns) > self.rx_watchdog_ns

    async def _liveness_loop(self) -> None:
        while True:
            now = self._clock()
            if self.receive_stalled(now):
                log.warning("nothing received for %.1f s while phones are online: re-creating the UDP endpoint",
                            (now - max(self.last_rx_ns, self._reopened_ns)) / 1e9)
                await self.reopen()
            self.check_liveness(now)
            await asyncio.sleep(0.25)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        return {"port": self.port, "packets_in": self.packets_in, "bytes_in": self.bytes_in,
                "packets_bad": self.packets_bad, "packets_out": self.packets_out, "send_errors": self.send_errors,
                "handler_errors": self.handler_errors, "tap_errors": self.tap_errors,
                "socket_errors": self.socket_errors, "reopens": self.reopens, "phones": len(self.phones),
                "online": sum(1 for p in self.phones.values() if p.online)}


# ============================================================================================
# beacon
# ============================================================================================


class BeaconSender:
    """Broadcasts the BEACON JSON (SPEC 4.6) every ``interval_s`` to every broadcast target."""

    def __init__(self, port: int, interval_s: float, payload: Callable[[], dict], extra_targets: Iterable[str] = (),
                 include_broadcast: bool = True, refresh_s: float = 30.0) -> None:
        self.port = int(port)
        self.interval_s = float(interval_s)
        self.payload = payload
        self.extra = list(extra_targets)
        self.include_broadcast = bool(include_broadcast)
        self.refresh_s = float(refresh_s)
        self._targets: list[str] = []
        self._targets_t = -1e9
        self._sock: socket.socket | None = None
        self._failed: set[str] = set()
        self.sent = 0
        self.errors = 0

    def targets(self) -> list[str]:
        now = now_s()
        if now - self._targets_t > self.refresh_s:
            try:
                self._targets = (broadcast_targets(self.extra) if self.include_broadcast
                                 else [t for t in self.extra if t])
            except Exception as e:                       # interface enumeration must never stop the hub
                log.debug("interface enumeration failed: %s", e)
                self._targets = (["255.255.255.255"] if self.include_broadcast else []) + list(self.extra)
            self._targets_t = now
        return list(self._targets)

    def _socket(self) -> socket.socket:
        if self._sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.setblocking(False)
            self._sock = s
        return self._sock

    def send_once(self) -> int:
        """Send one beacon to every target; returns the number of successful sends."""
        data = P.encode_json(P.MSG_BEACON, self.payload())
        n = 0
        sock = self._socket()
        for ip in self.targets():
            try:
                sock.sendto(data, (ip, self.port))
                n += 1
                self._failed.discard(ip)
            except OSError as e:
                self.errors += 1
                if ip not in self._failed:                 # log each failing target once
                    self._failed.add(ip)
                    log.debug("beacon to %s:%d failed: %s", ip, self.port, e)
        self.sent += n
        return n

    async def run(self) -> None:
        try:
            while True:
                self.send_once()
                await asyncio.sleep(self.interval_s)
        finally:
            self.close()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def beacon_payload(hub_id: str, hub_name: str, udp_port: int, http_port: int) -> dict:
    """The BEACON body (SPEC 4.6)."""
    return {"hub_id": hub_id, "hub_name": hub_name, "udp_port": int(udp_port), "http_port": int(http_port), "version": 1}


def parse_beacon(data: bytes) -> dict | None:
    """Decode a BEACON datagram (phone side / tools) -> its JSON body, or ``None``."""
    msg = P.decode(data)
    if isinstance(msg, P.JsonMessage) and msg.type == P.MSG_BEACON:
        return msg.body
    return None
