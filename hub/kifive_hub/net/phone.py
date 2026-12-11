"""Phone side of the KFV1 protocol (SPEC 4) and the JPEG upload API (SPEC 5), for software phones.

:class:`PhoneClient` implements what every phone does, so that the simulator (``sim.py``) and the
PC "virtual phone" (``virtual_phone.py``) only add their camera:

* one UDP socket (ephemeral port) for all traffic with the hub;
* HELLO every second until a CONFIG arrives (and again when the name changes), then STATUS
  every second (and right after a mode change);
* CONFIG: keeps the desired state (``mode``, camera size / fps, model, upload intervals, JPEG
  quality, ``http_base``); subclasses react in :meth:`on_config`;
* COMMAND: ``set_name`` is handled here, everything else goes to :meth:`on_command`;
* SYNC_PING -> SYNC_PONG with ``t_phone_recv`` taken on receipt and ``t_phone_send`` right before
  sending, both from the phone clock ``clock_ns`` (``elapsedRealtimeNanos`` on Android);
* the phone's estimate of hub time from the pings (:meth:`hub_estimate`) and the hub-time slot of
  calibrate-mode uploads (:meth:`calib_slot`, SPEC 9 step 2): every phone uploads the frame
  nearest to the same hub-time grid, so the hub can group the uploads of one board pose;
* :meth:`upload_jpeg` posts calibration / preview / snapshot JPEGs with the ``X-KF-*`` headers;
* :func:`discover_hub` listens for the hub BEACON on UDP 39501.

An optional :class:`NetSim` delays (and drops) datagrams in both directions to mimic Wi-Fi: the
delays are realised with ``call_later``, so the timestamps stay physically consistent (a ping is
"received" by the phone ``d_down`` after it arrived on the socket, a pong reaches the hub
``d_up`` after its send stamp).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import socket
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .. import protocol as P
from ..clock import now_ns
from .udp import make_udp_socket

__all__ = ["MODES", "NetSim", "PhoneClient", "discover_hub", "parse_hub_address"]

log = logging.getLogger(__name__)

MODES = ("idle", "preview", "track", "calibrate")

#: Pings over which the phone takes its hub-time estimate (SPEC 9 step 2).
SLOT_PINGS = 64

#: A calibration slot this far (ns) before the last one used means the hub clock went back (the
#: hub PC restarted): the slot sequence restarts instead of waiting for the old slot number.
CALIB_SLOT_RESTART_NS = 2_000_000_000


@dataclass
class NetSim:
    """One-way network delay model: ``base_ms`` + exponential jitter (mean ``jitter_ms``), with
    probability ``spike_prob`` an extra uniform 0..``spike_ms`` (Wi-Fi retries / power save);
    ``loss`` drops a datagram (both directions)."""

    base_ms: float = 2.0
    jitter_ms: float = 2.0
    spike_prob: float = 0.01
    spike_ms: float = 30.0
    loss: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def delay_s(self) -> float:
        d = self.base_ms + (self._rng.expovariate(1.0 / self.jitter_ms) if self.jitter_ms > 0 else 0.0)
        if self.spike_prob > 0 and self._rng.random() < self.spike_prob:
            d += self._rng.uniform(0.0, self.spike_ms)
        return max(0.0, d) / 1e3

    def dropped(self) -> bool:
        return self.loss > 0 and self._rng.random() < self.loss


def parse_hub_address(s: str, default_port: int = P.PORT_UDP) -> tuple[str, int]:
    """``host``, ``host:port`` or ``[v6]:port`` -> ``(host, port)``."""
    s = s.strip()
    if s.startswith("["):
        host, _, rest = s[1:].partition("]")
        return host, int(rest[1:]) if rest.startswith(":") else default_port
    if s.count(":") == 1:
        host, port = s.split(":")
        return host or "127.0.0.1", int(port)
    return s or "127.0.0.1", default_port


async def discover_hub(timeout_s: float = 5.0, port: int = P.PORT_BEACON) -> dict | None:
    """Wait for a hub BEACON; returns its body plus ``host`` (the sender address), or ``None``."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    class _Proto(asyncio.DatagramProtocol):
        def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
            msg = P.decode(data)
            if isinstance(msg, P.JsonMessage) and msg.type == P.MSG_BEACON and not fut.done():
                fut.set_result({**msg.body, "host": addr[0]})

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except OSError:
            pass
    sock.bind(("0.0.0.0", port))
    transport, _ = await loop.create_datagram_endpoint(_Proto, sock=sock)
    try:
        return await asyncio.wait_for(fut, timeout_s)
    except TimeoutError:
        return None
    finally:
        transport.close()


class PhoneClient(asyncio.DatagramProtocol):
    """Base class of software phones (see module docstring)."""

    def __init__(self, device_id: str, name: str, hub: tuple[str, int], *,
                 clock_ns: Callable[[], int] = now_ns, net: NetSim | None = None,
                 device_model: str = "kifive-sim", soc: str = "none", app_version: str = "0.1.0",
                 status_interval_s: float = 1.0) -> None:
        self.device_id = P.device_id_from_int(P.device_id_to_int(device_id))
        self.name = name
        self.hub = (hub[0], int(hub[1]))
        self.clock_ns = clock_ns
        self.net = net
        self.device_model = device_model
        self.soc = soc
        self.app_version = app_version
        self.status_interval_s = float(status_interval_s)
        self.state = "idle"
        self.config: dict = {}
        self.configured = False
        self.http_base: str | None = None
        self.transport: asyncio.DatagramTransport | None = None
        self.local_port: int | None = None
        self._session: Any = None
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self.sent = 0
        self.dropped_net = 0
        self.pings = 0
        self.configs = 0
        self.commands: list[dict] = []
        self.uploads_ok = 0
        self.uploads_failed = 0
        self._ping_offsets: deque[int] = deque(maxlen=SLOT_PINGS)   # t_phone_recv - t_hub_send per ping
        self.last_calib_slot: int | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        # on Windows an ICMP port unreachable (HELLO sent before the hub runs) must not stop the
        # read loop: make_udp_socket disables those reports
        sock = make_udp_socket("0.0.0.0", 0, rcvbuf=0)
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, sock=sock)
        self.local_port = int(sock.getsockname()[1])
        import aiohttp

        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))
        self._running = True
        self._tasks.append(asyncio.create_task(self._hello_status_loop(), name=f"phone-{self.device_id}-status"))

    def spawn(self, coro: Any, name: str | None = None) -> asyncio.Task:
        """Start a background task that is cancelled by :meth:`stop`."""
        t = asyncio.create_task(coro, name=name)
        self._tasks.append(t)
        return t

    async def stop(self) -> None:
        self._running = False
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        if self._session is not None:
            await self._session.close()
            self._session = None
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ hooks for subclasses
    def camera_info(self) -> dict:
        """The ``camera`` object of HELLO / STATUS."""
        return {}

    def model_info(self) -> dict:
        return {}

    def stats_info(self) -> dict:
        return {}

    def on_config(self, body: dict, changed: set[str]) -> None:
        """Called after a CONFIG was applied (``changed``: keys whose value changed)."""

    def on_command(self, cmd: dict) -> None:
        """Called for every COMMAND except ``set_name``."""

    # ------------------------------------------------------------------ messages
    def info(self) -> dict:
        """HELLO / STATUS body (SPEC 4.3)."""
        return {"device_id": self.device_id, "name": self.name, "device_model": self.device_model, "soc": self.soc,
                "android_sdk": 0, "app_version": self.app_version, "state": self.state,
                "camera": self.camera_info(), "model": self.model_info(), "stats": self.stats_info()}

    def send_hello(self) -> None:
        self.send(P.encode_json(P.MSG_HELLO, self.info()))

    def send_status(self) -> None:
        self.send(P.encode_json(P.MSG_STATUS, self.info()))

    def _raw_send(self, data: bytes) -> None:
        if self.transport is not None and self._running:
            try:
                self.transport.sendto(data, self.hub)
                self.sent += 1
            except OSError as e:
                log.debug("phone %s: send failed: %s", self.device_id, e)

    def send(self, data: bytes, delay_s: float | None = None) -> None:
        """Send a datagram to the hub through the network model (``delay_s`` overrides its delay)."""
        if self.net is not None and self.net.dropped():
            self.dropped_net += 1
            return
        d = (self.net.delay_s() if self.net is not None else 0.0) if delay_s is None else delay_s
        if d > 0:
            asyncio.get_running_loop().call_later(d, self._raw_send, data)
        else:
            self._raw_send(data)

    async def _hello_status_loop(self) -> None:
        while True:
            if self.configured:
                self.send_status()
            else:
                self.send_hello()
            await asyncio.sleep(self.status_interval_s)

    # ------------------------------------------------------------------ DatagramProtocol
    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if self.net is not None and self.net.dropped():
            self.dropped_net += 1
            return
        msg = P.decode(data)
        if msg is None:
            return
        if isinstance(msg, P.SyncPing):
            self.pings += 1
            if self.net is not None:
                # simulated downlink: the phone "receives" the ping d_down after it reached the
                # socket; the receive stamp is that instant, not when the delayed callback runs
                d_down = self.net.delay_s()
                t_recv = self.clock_ns() + int(d_down * 1e9)
                asyncio.get_running_loop().call_later(d_down, self._answer_ping, msg, t_recv)
            else:
                self._answer_ping(msg)
        elif isinstance(msg, P.JsonMessage):
            if msg.type == P.MSG_CONFIG:
                self._apply_config(msg.body)
            elif msg.type == P.MSG_COMMAND:
                self._command(msg.body)

    def error_received(self, exc: Exception) -> None:
        log.debug("phone %s: UDP error %s", self.device_id, exc)

    def _answer_ping(self, ping: P.SyncPing, t_recv: int | None = None) -> None:
        if not self._running:
            return
        if t_recv is None:
            t_recv = self.clock_ns()
        self.note_ping(ping.t_hub_send_ns, t_recv)
        if self.net is None:
            pong = P.SyncPong(self.device_id, ping.seq, ping.t_hub_send_ns, t_recv, self.clock_ns())
            self._raw_send(P.encode_pong(pong))
            return
        # simulated: a little processing time, then the uplink delay (pongs can be lost as well)
        if self.net.dropped():
            self.dropped_net += 1
            return
        proc_s = (60_000 + random.random() * 200_000) / 1e9
        up_s = self.net.delay_s()
        due = t_recv + int((proc_s + up_s) * 1e9)            # phone clock: the pong reaches the hub

        def fire() -> None:
            now = self.clock_ns()
            if now < due:
                # asyncio timers can run up to a clock tick early (the event loop's clock has
                # 15.6 ms steps on Windows with Python < 3.13): never deliver before the uplink delay
                asyncio.get_running_loop().call_later((due - now) / 1e9, fire)
                return
            # stamp the send when the callback really runs: event-loop lateness then counts as
            # phone-side processing (as on a real phone, which stamps right before send()) instead
            # of biasing the uplink delay
            t_send = max(t_recv, now - int(up_s * 1e9))
            self._raw_send(P.encode_pong(P.SyncPong(self.device_id, ping.seq, ping.t_hub_send_ns, t_recv, t_send)))

        asyncio.get_running_loop().call_later(proc_s + up_s, fire)

    def _apply_config(self, body: dict) -> None:
        self.configs += 1
        changed = {k for k, v in body.items() if v is not None and self.config.get(k) != v}
        for k, v in body.items():
            if v is None:
                continue
            if k == "camera" and isinstance(v, dict):
                cam = dict(self.config.get("camera") or {})
                cam.update({ck: cv for ck, cv in v.items() if cv is not None})
                self.config["camera"] = cam
            else:
                self.config[k] = v
        if isinstance(body.get("http_base"), str) and body["http_base"]:
            self.http_base = body["http_base"].rstrip("/")
        mode = body.get("mode")
        first = not self.configured
        self.configured = True
        if mode in MODES and mode != self.state:
            log.info("phone %s: mode %s -> %s", self.name, self.state, mode)
            self.state = mode
        self.on_config(body, changed)
        if first or "mode" in changed:
            self.send_status()

    def _command(self, cmd: dict) -> None:
        self.commands.append(cmd)
        name = cmd.get("cmd")
        if name == "set_name" and isinstance(cmd.get("name"), str) and cmd["name"].strip():
            self.name = cmd["name"].strip()
            self.send_hello()                            # HELLO "on change" (SPEC 4.1)
            return
        self.on_command(cmd)

    # ------------------------------------------------------------------ settings from CONFIG
    def cfg(self, key: str, default: Any) -> Any:
        v = self.config.get(key)
        return default if v is None else v

    def cam_cfg(self, key: str, default: Any) -> Any:
        cam = self.config.get("camera") or {}
        v = cam.get(key) if isinstance(cam, dict) else None
        return default if v is None else v

    # ------------------------------------------------------------------ hub time and upload slots
    def note_ping(self, t_hub_send_ns: int, t_phone_recv_ns: int) -> None:
        """One SYNC_PING for the hub-time estimate: its ``t_hub_send_ns`` and the phone's receive stamp."""
        self._ping_offsets.append(int(t_phone_recv_ns) - int(t_hub_send_ns))

    def hub_offset_ns(self) -> int | None:
        """Estimated phone - hub clock offset: the smallest ``t_phone_recv - t_hub_send`` of the
        last 64 pings (the ping with the least network delay); ``None`` before the first ping."""
        return min(self._ping_offsets) if self._ping_offsets else None

    def hub_estimate(self, t_phone_ns: int) -> int | None:
        """Phone time -> estimated hub time (a few ms early: the minimum one-way delay)."""
        off = self.hub_offset_ns()
        return None if off is None else int(t_phone_ns) - off

    def calib_interval_ns(self) -> int:
        return max(1, int(round(float(self.cfg("calib_interval_ms", 250)) * 1e6)))

    def calib_slot(self, t_eff_phone_ns: int, frame_period_ns: float) -> int | None:
        """The hub-time slot ``k = floor(hub_est(t_eff) / interval + 0.5)`` of a calibrate-mode
        upload of the frame whose effective capture time is ``t_eff_phone_ns``, when that frame is
        the one of slot ``k`` (within half a frame period of ``k * interval``) and slot ``k`` is
        newer than :attr:`last_calib_slot` (or more than :data:`CALIB_SLOT_RESTART_NS` older: the
        hub clock went back, the sequence restarts); else ``None`` (also before the first ping: then
        the phone uploads on a free-running timer without a slot). The caller sets
        :attr:`last_calib_slot` to the returned slot whether it uploads or, busy, skips it.

        This is the reference of the Android phone (``CalibSlotPicker``); both are pinned by
        ``protocol/testvectors/calib_slots.json`` (integer arithmetic only)."""
        est = self.hub_estimate(t_eff_phone_ns)
        if est is None:
            return None
        interval = self.calib_interval_ns()
        k = (2 * est + interval) // (2 * interval)          # floor(est / interval + 0.5), exact
        if 2 * abs(est - k * interval) > frame_period_ns:
            return None
        last = self.last_calib_slot
        if last is not None and k <= last and last - k <= CALIB_SLOT_RESTART_NS // interval:
            return None
        return int(k)

    # ------------------------------------------------------------------ HTTP
    async def upload_jpeg(self, jpeg: bytes, kind: str, capture_ts_ns: int, exposure_ns: int = 0,
                          skew_ns: int = 0, seq: int = 0, slot: int | None = None) -> bool:
        """POST ``/api/phones/{device_id}/frame`` (SPEC 5). ``True`` on HTTP 204. ``slot``: the
        hub-time slot of a calibrate-mode upload (``X-KF-Slot``)."""
        if not self.http_base or self._session is None:
            return False
        url = f"{self.http_base}/api/phones/{self.device_id}/frame"
        headers = {"Content-Type": "image/jpeg", "X-KF-Timestamp": str(int(capture_ts_ns)),
                   "X-KF-Exposure": str(int(exposure_ns)), "X-KF-Skew": str(int(skew_ns)),
                   "X-KF-Seq": str(int(seq)), "X-KF-Kind": kind}
        if slot is not None:
            headers["X-KF-Slot"] = str(int(slot))
        try:
            async with self._session.post(url, data=jpeg, headers=headers) as r:
                ok = r.status == 204
                if not ok:
                    log.debug("upload %s -> HTTP %d: %s", kind, r.status, (await r.text())[:200])
        except Exception as e:                           # aiohttp.ClientError, timeouts, ...
            log.debug("phone %s: upload failed: %s", self.device_id, e)
            ok = False
        if ok:
            self.uploads_ok += 1
        else:
            self.uploads_failed += 1
        return ok

    async def get_json(self, path: str) -> Any:
        """GET a hub JSON endpoint (``path`` relative to ``http_base``), ``None`` on failure."""
        if not self.http_base or self._session is None:
            return None
        try:
            async with self._session.get(self.http_base + path) as r:
                if r.status != 200:
                    return None
                return json.loads(await r.text())
        except Exception:
            return None
