"""VMC protocol output (SPEC section 11; docs/research/vmc-osc.md), OSC over UDP to 39539.

Per frame, in this order, packed into bundles (timetag 1 = immediately) of at most 1400 bytes:
``/VMC/Ext/Root/Pos "root"`` (identity at the origin), one ``/VMC/Ext/Bone/Pos <HumanBodyBone> px py
pz qx qy qz qw`` per mapped bone (Hips first, parents before children), ``/VMC/Ext/Blend/Val <name>
v`` for every blend value (0 sent explicitly), ``/VMC/Ext/Blend/Apply``, ``/VMC/Ext/OK 1`` and
``/VMC/Ext/T <time_s>`` last. Every numeric argument is float32 except ``OK``'s int.

Bone values use the normalised-rig convention: the rotation is the local rotation relative to the
**VMC hierarchy parent**, ``q_local = inv(G_parent) * G_bone`` computed from KiFive global rotations
(identity rest T-pose); the position is the rest offset from that parent in metres, except
``Hips`` which carries the world position. Everything is converted to Unity's frame
(left-handed, +Y up, avatar faces +Z, +X = avatar's right) with SPEC 2.1:
``p_Y = (-x, z, -y)``, ``(w, x, y, z)_W -> (w, x, -z, y)_Y``.

The target host may be a name: it is resolved off the sending thread (:class:`~.target.UdpTarget`),
never per packet.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .. import quat as Q
from ..clock import now_s
from ..skeleton import BONE_INDEX, BONES, FACE_CURVE_NAMES, NUM_BONES, PARENTS, REST_OFFSETS
from .osc import osc_message, pack_bundles
from .target import UdpTarget

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import PoseResult

__all__ = [
    "VMC_BONE_MAP",
    "VMC_PARENTS",
    "w_to_unity_positions",
    "w_to_unity_quats",
    "vrm0_blends",
    "VmcOutput",
]


def _build_map() -> dict[str, str]:
    m = {
        "pelvis": "Hips", "spine_01": "Spine", "spine_03": "Chest", "spine_05": "UpperChest",
        "neck_01": "Neck", "head": "Head",
    }
    for s, side in (("l", "Left"), ("r", "Right")):
        m.update({
            f"clavicle_{s}": f"{side}Shoulder", f"upperarm_{s}": f"{side}UpperArm",
            f"lowerarm_{s}": f"{side}LowerArm", f"hand_{s}": f"{side}Hand",
            f"thigh_{s}": f"{side}UpperLeg", f"calf_{s}": f"{side}LowerLeg",
            f"foot_{s}": f"{side}Foot", f"ball_{s}": f"{side}Toes",
        })
        for kb, vb in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"),
                       ("pinky", "Little")):
            for k, seg in ((1, "Proximal"), (2, "Intermediate"), (3, "Distal")):
                m[f"{kb}_0{k}_{s}"] = f"{side}{vb}{seg}"
    return m


#: KiFive bone -> Unity HumanBodyBones name (SPEC 11).
VMC_BONE_MAP: dict[str, str] = _build_map()


def _vmc_parents(send_upper_chest: bool) -> dict[str, str | None]:
    """VMC humanoid parent of every sent bone (VRM humanoid hierarchy)."""
    upper = "UpperChest" if send_upper_chest else "Chest"
    p: dict[str, str | None] = {"Hips": None, "Spine": "Hips", "Chest": "Spine", "Neck": upper, "Head": "Neck"}
    if send_upper_chest:
        p["UpperChest"] = "Chest"
    for side in ("Left", "Right"):
        p[f"{side}Shoulder"] = upper
        p[f"{side}UpperArm"] = f"{side}Shoulder"
        p[f"{side}LowerArm"] = f"{side}UpperArm"
        p[f"{side}Hand"] = f"{side}LowerArm"
        p[f"{side}UpperLeg"] = "Hips"
        p[f"{side}LowerLeg"] = f"{side}UpperLeg"
        p[f"{side}Foot"] = f"{side}LowerLeg"
        p[f"{side}Toes"] = f"{side}Foot"
        for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
            p[f"{side}{f}Proximal"] = f"{side}Hand"
            p[f"{side}{f}Intermediate"] = f"{side}{f}Proximal"
            p[f"{side}{f}Distal"] = f"{side}{f}Intermediate"
    return p


VMC_PARENTS: dict[str, str | None] = _vmc_parents(True)


def w_to_unity_positions(p_w: np.ndarray) -> np.ndarray:
    """Hub world -> Unity: ``(-x, z, -y)`` (metres)."""
    p = np.asarray(p_w, dtype=np.float64)
    return np.stack((-p[..., 0], p[..., 2], -p[..., 1]), axis=-1)


def w_to_unity_quats(q_wxyz: np.ndarray) -> np.ndarray:
    """Hub ``(w, x, y, z)`` -> Unity quaternion in wire order ``(x, y, z, w)``:
    ``(w, x, y, z)_W -> (w, x, -z, y)_Y``."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.stack((q[..., 1], -q[..., 3], q[..., 2], q[..., 0]), axis=-1)


def vrm0_blends(curves: dict[str, float]) -> dict[str, float]:
    """VRM 0.x preset expressions from the ARKit curves (heuristic viseme / blink mapping).

    ``Blink`` is the common part of both eyes; ``Blink_L`` / ``Blink_R`` the remainder, so an avatar
    that sums the clips does not over-close the eyes.
    """
    g = lambda n: float(np.clip(curves.get(n, 0.0), 0.0, 1.0))  # noqa: E731
    jaw = g("JawOpen")
    pucker, funnel = g("MouthPucker"), g("MouthFunnel")
    wide = 0.5 * (max(g("MouthStretchLeft"), g("MouthSmileLeft")) + max(g("MouthStretchRight"), g("MouthSmileRight")))
    rnd = max(pucker, funnel)
    a = jaw * (1.0 - rnd) * (1.0 - 0.5 * wide)
    i = wide * (1.0 - jaw)
    u = pucker * (1.0 - jaw)
    e = min(jaw, wide)
    o = funnel * max(jaw, 0.3)
    bl, br = g("EyeBlinkLeft"), g("EyeBlinkRight")
    blink = min(bl, br)
    out = {"A": a, "I": i, "U": u, "E": e, "O": o, "Blink": blink, "Blink_L": bl - blink, "Blink_R": br - blink}
    return {k: float(np.clip(v, 0.0, 1.0)) for k, v in out.items()}


def _rest_globals(local_pos: np.ndarray) -> np.ndarray:
    """Rest global positions from rest local offsets (identity rotations)."""
    g = np.zeros((NUM_BONES, 3))
    for i, p in enumerate(PARENTS):
        g[i] = local_pos[i] if p < 0 else g[p] + local_pos[i]
    return g


class VmcOutput:
    """VMC Performer: sends one frame per :meth:`send`.

    ``sockaddr``: the already resolved ``(ip, port)`` of a host name (else it is resolved in the
    background; packets are dropped until it is); ``resolver``: see :class:`~.target.UdpTarget`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 39539, max_bytes: int = 1400,
                 send_upper_chest: bool = True, vrm0: bool = True, perfect_sync: bool = False,
                 sock: socket.socket | None = None, sockaddr: tuple[str, int] | None = None,
                 resolver: Callable[[str, int], str] | None = None) -> None:
        self.target = UdpTarget(host, port, sockaddr=sockaddr, resolver=resolver)
        self.max_bytes = int(max_bytes)
        self.send_upper_chest = bool(send_upper_chest)
        self.vrm0 = bool(vrm0)
        self.perfect_sync = bool(perfect_sync)
        self._own_sock = sock is None
        self.sock = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self._t0 = now_s()
        self.packets_sent = 0
        self.errors = 0
        self.last_error: str | None = None
        parents = _vmc_parents(self.send_upper_chest)
        # sent bones in KiFive order (parents first, Hips first)
        self._bones: list[tuple[str, int, int]] = []     # (vmc name, kifive index, kifive index of vmc parent or -1)
        name_to_kf = {v: BONE_INDEX[k] for k, v in VMC_BONE_MAP.items()}
        for i in range(NUM_BONES):
            kb = BONES[i]
            vn = VMC_BONE_MAP.get(kb)
            if vn is None or vn not in parents:
                continue
            pn = parents[vn]
            self._bones.append((vn, i, -1 if pn is None else name_to_kf[pn]))
        self._idx = np.array([b[1] for b in self._bones], dtype=np.intp)
        self._pidx = np.array([b[2] for b in self._bones], dtype=np.intp)
        self._names = [b[0] for b in self._bones]
        self._hips = self._names.index("Hips")

    def messages(self, pose: "PoseResult", t_s: float | None = None) -> list[bytes]:
        """All OSC messages of one VMC frame, in sending order."""
        g = np.asarray(pose.bone_global_rot, dtype=np.float64)
        par = np.maximum(self._pidx, 0)
        q_local = Q.mul(Q.conj(g[par]), g[self._idx])
        q_local[self._pidx < 0] = g[self._idx[self._pidx < 0]]
        q_local = Q.normalize(q_local)
        rest_local = np.array(pose.bone_local_pos, dtype=np.float64)
        rest_local[BONE_INDEX["pelvis"]] = REST_OFFSETS[BONE_INDEX["pelvis"]]
        rg = _rest_globals(rest_local)
        off = rg[self._idx] - np.where((self._pidx >= 0)[:, None], rg[par], 0.0)
        off[self._hips] = pose.bone_global_pos[BONE_INDEX["pelvis"]]
        pos_u = w_to_unity_positions(off)
        q_u = w_to_unity_quats(q_local)
        msgs = [osc_message("/VMC/Ext/Root/Pos", "root", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)]
        for k, name in enumerate(self._names):
            p, q = pos_u[k], q_u[k]
            msgs.append(osc_message("/VMC/Ext/Bone/Pos", name, float(p[0]), float(p[1]), float(p[2]),
                                    float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        blends: dict[str, float] = {}
        if self.vrm0:
            blends.update(vrm0_blends(pose.curves))
        if self.perfect_sync:
            for n in FACE_CURVE_NAMES:
                blends[n] = float(np.clip(pose.curves.get(n, 0.0), 0.0, 1.0))
        for n, v in blends.items():
            msgs.append(osc_message("/VMC/Ext/Blend/Val", n, float(v)))
        msgs.append(osc_message("/VMC/Ext/Blend/Apply"))
        msgs.append(osc_message("/VMC/Ext/OK", 1))
        t = (now_s() - self._t0) if t_s is None else float(t_s)
        msgs.append(osc_message("/VMC/Ext/T", float(t)))
        return msgs

    def packets(self, pose: "PoseResult", t_s: float | None = None) -> list[bytes]:
        return pack_bundles(self.messages(pose, t_s), self.max_bytes)

    @property
    def addr(self) -> tuple[str, int]:
        """The configured ``(host, port)``."""
        return self.target.addr

    def send(self, pose: "PoseResult") -> None:
        sa = self.target.sockaddr
        if sa is None:                # host name not resolved (yet): never resolve per packet
            self.errors += 1
            self.last_error = self.target.error or f"resolving {self.target.host!r}"
            return
        for pkt in self.packets(pose):
            try:
                self.sock.sendto(pkt, sa)
                self.packets_sent += 1
            except (BlockingIOError, InterruptedError):
                self.errors += 1
            except OSError as e:
                self.errors += 1
                self.last_error = str(e)

    def set_target(self, host: str, port: int, sockaddr: tuple[str, int] | None = None) -> None:
        """Change the destination (``sockaddr``: the resolved address of a host name, if known)."""
        self.target.set(host, port, sockaddr)

    def close(self) -> None:
        if self._own_sock:
            try:
                self.sock.close()
            except OSError:
                pass

    def stats(self) -> dict:
        return {**self.target.stats(), "packets": self.packets_sent,
                "errors": self.errors, "last_error": self.last_error, "bones": len(self._names)}
