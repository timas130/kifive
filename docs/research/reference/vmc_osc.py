"""Minimal, dependency-free OSC 1.0 encoder + VMC protocol sender (stdlib only).

Verified byte-for-byte against python-osc 1.10.3 (see test_vmc_osc.py).
"""
import socket
import struct

_IMMEDIATE = b"\x00\x00\x00\x00\x00\x00\x00\x01"  # OSC timetag "immediately" (63 zero bits + 1)


def osc_string(s: str) -> bytes:
    """UTF-8 bytes + 1..4 NULs so total length is a multiple of 4 (always >= 1 NUL)."""
    b = s.encode("utf-8")
    return b + b"\x00" * (4 - (len(b) % 4))


def osc_message(address: str, *args) -> bytes:
    """Encode one OSC message. Supported arg types: str -> 's', int -> 'i', float -> 'f'.
    bool is rejected on purpose (VMC never uses T/F). numpy scalars: cast before calling."""
    tags = [","]
    payload = []
    for a in args:
        if isinstance(a, str):
            tags.append("s")
            payload.append(osc_string(a))
        elif isinstance(a, bool):
            raise TypeError("bool not used by VMC; send int 0/1")
        elif isinstance(a, int):
            tags.append("i")
            payload.append(struct.pack(">i", a))
        elif isinstance(a, float):
            tags.append("f")
            payload.append(struct.pack(">f", a))
        else:
            raise TypeError(f"unsupported OSC arg type {type(a)!r}; cast to float()/int()/str()")
    return osc_string(address) + osc_string("".join(tags)) + b"".join(payload)


def osc_bundle(messages, timetag: bytes = _IMMEDIATE) -> bytes:
    """'#bundle\\0' + 8-byte timetag + (int32 size + element) for each element."""
    out = [b"#bundle\x00", timetag]
    for m in messages:
        out.append(struct.pack(">i", len(m)))
        out.append(m)
    return b"".join(out)


def pack_bundles(messages, max_bytes: int = 1400):
    """Greedily pack encoded messages into as few bundles as possible, each <= max_bytes.
    Bundle overhead = 16 bytes header + 4 bytes per element."""
    bundles, cur, size = [], [], 16
    for m in messages:
        need = 4 + len(m)
        if cur and size + need > max_bytes:
            bundles.append(osc_bundle(cur))
            cur, size = [], 16
        cur.append(m)
        size += need
    if cur:
        bundles.append(osc_bundle(cur))
    return bundles


# ---------------------------------------------------------------- VMC helpers
def vmc_root(px, py, pz, qx, qy, qz, qw) -> bytes:
    return osc_message("/VMC/Ext/Root/Pos", "root",
                       float(px), float(py), float(pz),
                       float(qx), float(qy), float(qz), float(qw))


def vmc_bone(name: str, px, py, pz, qx, qy, qz, qw) -> bytes:
    return osc_message("/VMC/Ext/Bone/Pos", name,
                       float(px), float(py), float(pz),
                       float(qx), float(qy), float(qz), float(qw))


def vmc_blend(name: str, value) -> bytes:
    return osc_message("/VMC/Ext/Blend/Val", name, float(value))


VMC_BLEND_APPLY = osc_message("/VMC/Ext/Blend/Apply")


def vmc_ok(loaded: int = 1) -> bytes:
    return osc_message("/VMC/Ext/OK", int(loaded))


def vmc_time(t: float) -> bytes:
    return osc_message("/VMC/Ext/T", float(t))


class VmcSender:
    """Sends one VMC frame per call. Order matters for VRM4U: data first, then
    Blend/Apply, then OK and T (VRM4U only publishes received data to the anim
    node when it sees /VMC/Ext/OK, /VMC/Ext/T or /VMC/Ext/Blend/Apply)."""

    def __init__(self, host="127.0.0.1", port=39539, max_bytes=1400):
        self.addr = (host, port)
        self.max_bytes = max_bytes
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_frame(self, t, root, bones, blends=None):
        """root: (px,py,pz,qx,qy,qz,qw) Unity coords; bones: {HumanBodyBones name: same 7-tuple};
        blends: {name: value}."""
        msgs = [vmc_root(*root)]
        msgs += [vmc_bone(n, *v) for n, v in bones.items()]
        if blends:
            msgs += [vmc_blend(n, v) for n, v in blends.items()]
            msgs.append(VMC_BLEND_APPLY)
        msgs += [vmc_ok(1), vmc_time(t)]
        for pkt in pack_bundles(msgs, self.max_bytes):
            self.sock.sendto(pkt, self.addr)
