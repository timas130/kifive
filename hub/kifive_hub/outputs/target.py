"""Destination of a UDP output (Live Link, VMC), resolved off the sending thread.

``socket.sendto`` with a host *name* runs a blocking ``getaddrinfo`` on every call. On the hub's
event loop a slow or failing resolver (a typo, a capture LAN without upstream DNS, the Windows
LLMNR / NetBIOS fallbacks for single-label names) would stall fusion, phone intake and the
dashboard on every packet. :class:`UdpTarget` keeps the configured host (for display and
persistence) apart from the numeric IPv4 address that is actually sent to:

* an IPv4 literal is used as is;
* a name is resolved in a background thread when it is set, and again every ``refresh_s``
  (a failed refresh keeps the last good address); until the first resolution succeeds
  :attr:`UdpTarget.sockaddr` is ``None`` and the output drops its packets.

:func:`resolve_ipv4_async` lets an asyncio caller validate a name before it is stored.
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import socket
import threading
from collections.abc import Callable

from ..clock import now_s

__all__ = ["UdpTarget", "ipv4_literal", "resolve_ipv4", "resolve_ipv4_async"]

#: Seconds before a name that never resolved is tried again.
RETRY_UNRESOLVED_S = 5.0


def ipv4_literal(host: str) -> str | None:
    """``host`` in canonical dotted form if it is an IPv4 literal, else ``None``."""
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        return None


def resolve_ipv4(host: str, port: int) -> str:
    """Blocking resolution of ``host`` to an IPv4 address for UDP (raises ``OSError``)."""
    infos = socket.getaddrinfo(host, int(port), socket.AF_INET, socket.SOCK_DGRAM)
    if not infos:
        raise OSError(f"no IPv4 address for {host!r}")
    return str(infos[0][4][0])


async def resolve_ipv4_async(host: str, port: int, timeout_s: float = 3.0) -> str:
    """:func:`resolve_ipv4` without blocking the event loop; raises ``OSError`` when the name
    does not resolve within ``timeout_s``."""
    lit = ipv4_literal(host)
    if lit is not None:
        return lit
    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, int(port), family=socket.AF_INET, type=socket.SOCK_DGRAM), timeout_s)
    except TimeoutError:
        raise OSError(f"resolving {host!r} timed out") from None
    except UnicodeError as e:
        raise OSError(f"invalid host name {host!r}: {e}") from None
    if not infos:
        raise OSError(f"no IPv4 address for {host!r}")
    return str(infos[0][4][0])


class UdpTarget:
    """Configured ``host:port`` plus the resolved numeric address (see the module docstring).

    ``resolver(host, port) -> ip`` defaults to :func:`resolve_ipv4`; ``background=False`` resolves
    synchronously inside :meth:`set` / :attr:`sockaddr` (tests, command-line tools)."""

    def __init__(self, host: str, port: int, *, sockaddr: tuple[str, int] | None = None,
                 refresh_s: float = 30.0, resolver: Callable[[str, int], str] | None = None,
                 background: bool = True) -> None:
        self.refresh_s = float(refresh_s)
        self.background = bool(background)
        self._resolver = resolver or resolve_ipv4
        self._lock = threading.Lock()
        self._gen = 0
        self.host = ""
        self.port = 0
        self.error: str | None = None
        self._sockaddr: tuple[str, int] | None = None
        self._next_refresh = math.inf
        self._resolving = False
        self.set(host, port, sockaddr)

    def set(self, host: str, port: int, sockaddr: tuple[str, int] | None = None) -> None:
        """Change the destination. ``sockaddr`` = an already resolved ``(ip, port)`` for ``host``.
        An empty host or a port outside 1..65535 leaves the target unusable (see :attr:`error`)."""
        host = str(host).strip()
        port = int(port)
        known = ipv4_literal(host)
        if known is None and sockaddr is not None:
            known = ipv4_literal(str(sockaddr[0]))
            if known is None:
                raise ValueError(f"sockaddr must hold an IPv4 address, got {sockaddr!r}")
        invalid = None
        if not host:
            invalid = "no target host"
        elif not 0 < port < 65536:
            invalid = f"target port out of range: {port}"
        with self._lock:
            self._gen += 1
            self.host, self.port = host, port
            self.error = invalid
            self._resolving = False
            self._sockaddr = None if known is None or invalid else (known, port)
            if invalid or ipv4_literal(host) is not None:
                self._next_refresh = math.inf
            elif known is None:
                self._next_refresh = 0.0
            else:
                self._next_refresh = now_s() + self.refresh_s
        self._maybe_resolve()

    @property
    def addr(self) -> tuple[str, int]:
        """The configured ``(host, port)``."""
        return self.host, self.port

    @property
    def sockaddr(self) -> tuple[str, int] | None:
        """Numeric ``(ip, port)`` to send to, ``None`` while a name has not resolved yet. Starts a
        background refresh when one is due; never blocks when ``background`` is set."""
        self._maybe_resolve()
        return self._sockaddr

    def _maybe_resolve(self) -> None:
        with self._lock:
            if self._resolving or now_s() < self._next_refresh:
                return
            self._resolving = True
            job = (self._gen, self.host, self.port)
        if self.background:
            threading.Thread(target=self._resolve, args=job, name="kf-resolve", daemon=True).start()
        else:
            self._resolve(*job)

    def _resolve(self, gen: int, host: str, port: int) -> None:
        try:
            ip, err = ipv4_literal(self._resolver(host, port)), None
            if ip is None:
                err = f"cannot resolve {host!r}: not an IPv4 address"
        except (OSError, UnicodeError, ValueError) as e:
            ip, err = None, f"cannot resolve {host!r}: {e}"
        with self._lock:
            if gen != self._gen:          # the target changed meanwhile
                return
            self._resolving = False
            if ip is not None:
                self._sockaddr = (ip, port)
                self.error = None
                self._next_refresh = now_s() + self.refresh_s
            else:
                self.error = err
                retry = self.refresh_s if self._sockaddr is not None else min(self.refresh_s, RETRY_UNRESOLVED_S)
                self._next_refresh = now_s() + retry

    def describe(self) -> str:
        return f"{self.host}:{self.port}"

    def stats(self) -> dict:
        sa = self._sockaddr
        return {"target": self.describe(), "resolved": None if sa is None else f"{sa[0]}:{sa[1]}",
                "resolve_error": self.error}
