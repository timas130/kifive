"""Minimal OSC 1.0 encoder (stdlib only), adapted from docs/research/reference/vmc_osc.py
(verified byte-for-byte against python-osc 1.10.3 during research).

* int32 ``i`` and float32 ``f`` are big-endian; strings are UTF-8 followed by 1..4 NULs so the
  length is a multiple of 4 (always at least one NUL).
* A message is address + type-tag string (``,`` + tags) + arguments.
* A bundle is ``#bundle\\0`` + 8-byte timetag + (int32 size, element)*; timetag 1 = immediately.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Sequence

__all__ = ["IMMEDIATE", "osc_string", "osc_blob", "osc_message", "osc_bundle", "pack_bundles"]

#: OSC timetag "immediately" (63 zero bits followed by a one).
IMMEDIATE = 1


def osc_string(s: str) -> bytes:
    """UTF-8 bytes + 1..4 NULs so the total length is a multiple of 4."""
    b = s.encode("utf-8")
    return b + b"\x00" * (4 - (len(b) % 4))


def osc_blob(data: bytes) -> bytes:
    """int32 size + bytes + 0..3 NULs."""
    pad = (-len(data)) % 4
    return struct.pack(">i", len(data)) + bytes(data) + b"\x00" * pad


def osc_message(address: str, *args) -> bytes:
    """Encode one OSC message.

    Argument types: ``str`` -> ``s``, ``int`` -> ``i`` (int32), ``float`` -> ``f`` (float32),
    ``bytes`` -> ``b``. ``bool`` is rejected on purpose (send int 0/1). numpy scalars must be cast
    to ``float()`` / ``int()`` first (``np.float64`` is a ``float`` subclass and is accepted).
    """
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/': {address!r}")
    tags = [","]
    payload: list[bytes] = []
    for a in args:
        if isinstance(a, str):
            tags.append("s")
            payload.append(osc_string(a))
        elif isinstance(a, bool):
            raise TypeError("bool is not used by VMC; send int 0/1")
        elif isinstance(a, int):
            if not -(1 << 31) <= a < (1 << 31):
                raise OverflowError(f"OSC int32 out of range: {a}")
            tags.append("i")
            payload.append(struct.pack(">i", a))
        elif isinstance(a, float):
            tags.append("f")
            payload.append(struct.pack(">f", a))
        elif isinstance(a, (bytes, bytearray)):
            tags.append("b")
            payload.append(osc_blob(bytes(a)))
        else:
            raise TypeError(f"unsupported OSC argument type {type(a)!r}; cast to float()/int()/str()")
    return osc_string(address) + osc_string("".join(tags)) + b"".join(payload)


def osc_bundle(messages: Sequence[bytes], timetag: int = IMMEDIATE) -> bytes:
    """``#bundle\\0`` + timetag (u64, NTP fixed point) + (int32 size + element) per element."""
    out = [b"#bundle\x00", struct.pack(">Q", int(timetag))]
    for m in messages:
        out.append(struct.pack(">i", len(m)))
        out.append(m)
    return b"".join(out)


def pack_bundles(messages: Iterable[bytes], max_bytes: int = 1400, timetag: int = IMMEDIATE) -> list[bytes]:
    """Greedily pack messages, in order, into bundles of at most ``max_bytes`` each
    (bundle overhead: 16 bytes + 4 per element). A single message larger than the limit gets a
    bundle of its own."""
    bundles: list[bytes] = []
    cur: list[bytes] = []
    size = 16
    for m in messages:
        need = 4 + len(m)
        if cur and size + need > max_bytes:
            bundles.append(osc_bundle(cur, timetag))
            cur, size = [], 16
        cur.append(m)
        size += need
    if cur:
        bundles.append(osc_bundle(cur, timetag))
    return bundles
