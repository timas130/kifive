"""KiFive skeleton -> ``KiFive.glb`` for Unreal Engine 5.5+ Interchange (SPEC section 8).

Unreal's glTF importer maps glTF ``(x, y, z)`` metres to UE ``(x, z, y) * 100`` cm and quaternions
``(x, y, z, w)`` to ``(-x, -z, -y, w)`` (docs/research/layouts.md 5.2). The exporter therefore writes
hub-world positions as glTF ``(x_W, z_W, -y_W)`` with identity joint rotations: in Unreal this gives
``100 (x, -y, z)`` = the SPEC 2.1 ``W -> U`` mapping, so the asset faces +Y with its left at +X (like
the UE5 Mannequin) and its reference pose equals the streamed rest pose (all bone frames aligned
with the component axes, rest local rotation identity).

Layout rules followed (research 5.3): one top-level root joint (``root``, no "Armature" parent),
all 64 bones in ``skins[0].joints`` parent-first, inverse bind matrices = inverse global bind
transforms (column-major, bufferView without target / byteStride), a single top-level skinned mesh
node with identity transform, ``JOINTS_0`` u16 / ``WEIGHTS_0`` f32 with at most 4 influences summing
to 1, POSITION min / max, 4-byte aligned views, JSON chunk padded with spaces and BIN with zeros.

The mesh is a simple visible body: capsules for limbs, neck and fingers, boxes for pelvis, torso,
head, palms and feet. Each primitive is bound rigidly to its bone, and capsule vertices near a
joint blend with the neighbouring bone for smoother bending.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .skeleton import BONE_INDEX, BONES, PARENTS, REST_TIPS_W, rest_local_offsets

__all__ = ["w_to_gltf", "build_gltf", "write_glb", "export_glb", "read_glb", "GLB_MAGIC"]

FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
GLB_MAGIC, GLB_JSON, GLB_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942

# hub world -> glTF: (x, y, z) -> (x, z, -y); a proper rotation (det +1), so winding is preserved
_M_W2G = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def w_to_gltf(v: np.ndarray) -> np.ndarray:
    """Hub world vectors ``(..., 3)`` -> glTF ``(x, z, -y)``."""
    return np.asarray(v, dtype=np.float64) @ _M_W2G.T


# --------------------------------------------------------------------------------------------
# geometry (built in hub world coordinates, metres)
# --------------------------------------------------------------------------------------------


@dataclass
class _Mesh:
    pos: list[np.ndarray] = field(default_factory=list)
    nrm: list[np.ndarray] = field(default_factory=list)
    jnt: list[np.ndarray] = field(default_factory=list)
    wgt: list[np.ndarray] = field(default_factory=list)
    idx: list[np.ndarray] = field(default_factory=list)
    n: int = 0

    def add(self, pos, nrm, joints, weights, tris) -> None:
        self.pos.append(np.asarray(pos, dtype=np.float64))
        self.nrm.append(np.asarray(nrm, dtype=np.float64))
        self.jnt.append(np.asarray(joints, dtype=np.int64))
        self.wgt.append(np.asarray(weights, dtype=np.float64))
        self.idx.append(np.asarray(tris, dtype=np.int64) + self.n)
        self.n += len(pos)


def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(u, ref)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    return u, v, w


def _capsule(a: np.ndarray, b: np.ndarray, r: float, seg: int = 10, cap_rings: int = 3):
    """Capsule from ``a`` to ``b`` (radius ``r``). Returns positions, normals, triangles and the
    parameter ``s`` in [0, 1] of each vertex along the axis (for skin weights)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    L = float(np.linalg.norm(b - a))
    u, v, w = _basis(b - a)
    rings = []   # (center offset along u, ring radius, normal axial component)
    for k in range(cap_rings, 0, -1):          # bottom cap (toward a), pole excluded
        th = (np.pi / 2) * k / (cap_rings + 1)
        rings.append((-r * np.sin(th), r * np.cos(th), -np.sin(th)))
    rings.append((0.0, r, 0.0))
    rings.append((L, r, 0.0))
    for k in range(1, cap_rings + 1):          # top cap (toward b), pole excluded
        th = (np.pi / 2) * k / (cap_rings + 1)
        rings.append((L + r * np.sin(th), r * np.cos(th), np.sin(th)))
    ang = 2 * np.pi * np.arange(seg) / seg
    circ = np.cos(ang)[:, None] * v + np.sin(ang)[:, None] * w      # (seg, 3)
    pos, nrm, par = [], [], []
    # bottom pole
    pos.append(a - r * u)
    nrm.append(-u)
    par.append(0.0)
    for off, rr, nz in rings:
        for c in circ:
            pos.append(a + off * u + rr * c)
            n = c * np.sqrt(max(0.0, 1.0 - nz * nz)) + nz * u
            nrm.append(n / np.linalg.norm(n))
            par.append(np.clip(off / max(L, 1e-9), 0.0, 1.0))
    pos.append(b + r * u)
    nrm.append(u)
    par.append(1.0)
    nr = len(rings)
    tris = []
    top = 1 + nr * seg
    for i in range(seg):                         # bottom fan: outward normal -u
        j = (i + 1) % seg
        tris.append((0, 1 + j, 1 + i))
    for k in range(nr - 1):
        for i in range(seg):
            j = (i + 1) % seg
            a0, a1 = 1 + k * seg + i, 1 + k * seg + j
            b0, b1 = 1 + (k + 1) * seg + i, 1 + (k + 1) * seg + j
            tris.append((a0, a1, b1))
            tris.append((a0, b1, b0))
    last = 1 + (nr - 1) * seg
    for i in range(seg):
        j = (i + 1) % seg
        tris.append((last + i, last + j, top))
    return np.array(pos), np.array(nrm), np.array(tris), np.array(par)


def _box(center: np.ndarray, half: np.ndarray):
    """Axis-aligned box (flat-shaded), outward CCW triangles."""
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half, dtype=np.float64)
    pos, nrm, tris = [], [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sgn
            a1, a2 = [i for i in range(3) if i != axis]
            # tangent vectors such that t1 x t2 = n
            t1 = np.zeros(3)
            t2 = np.zeros(3)
            t1[a1] = 1.0
            t2[a2] = 1.0
            if np.dot(np.cross(t1, t2), n) < 0:
                t1, t2 = t2, t1
            base = len(pos)
            for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = c + n * h + s1 * t1 * h + s2 * t2 * h
                pos.append(p)
                nrm.append(n)
            tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(pos), np.array(nrm), np.array(tris)


def _body_mesh(gpos: np.ndarray) -> _Mesh:
    """Simple skinned body around the rest skeleton (hub world coordinates)."""
    m = _Mesh()
    B = BONE_INDEX

    def P(name):
        return gpos[B[name]]

    def rigid(pos, nrm, tris, bone):
        n = len(pos)
        j = np.zeros((n, 4), dtype=np.int64)
        w = np.zeros((n, 4))
        j[:, 0] = B[bone]
        w[:, 0] = 1.0
        m.add(pos, nrm, j, w, tris)

    def limb(bone, a, b, r, child: str | None = None, blend: float = 0.2):
        pos, nrm, tris, s = _capsule(a, b, r)
        n = len(pos)
        j = np.zeros((n, 4), dtype=np.int64)
        w = np.zeros((n, 4))
        bi = B[bone]
        pi = PARENTS[bi]
        j[:, 0] = bi
        w[:, 0] = 1.0
        if pi > 0:
            near = s < blend
            wp = np.where(near, 0.5 * (1.0 - s / blend), 0.0)
            j[:, 1] = pi
            w[:, 1] = wp
            w[:, 0] -= wp
        if child is not None:
            near = s > 1.0 - blend
            wc = np.where(near, 0.5 * (s - (1.0 - blend)) / blend, 0.0)
            j[:, 2] = B[child]
            w[:, 2] = wc
            w[:, 0] -= wc
        m.add(pos, nrm, j, w, tris)

    # torso: pelvis box + spine boxes
    hip_w = abs(P("thigh_l")[0] - P("thigh_r")[0])
    rigid(*_box(P("pelvis") + np.array([0, 0.0, -0.01]), np.array([hip_w / 2 + 0.06, 0.09, 0.07])), "pelvis")
    spine = ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"]
    nxt = spine[1:] + ["neck_01"]
    for sb, nb in zip(spine, nxt):
        a, b = P(sb), P(nb)
        width = 0.15 if sb != "spine_05" else 0.17
        rigid(*_box(0.5 * (a + b), np.array([width, 0.09, 0.5 * abs(b[2] - a[2])])), sb)
    limb("neck_01", P("neck_01"), P("neck_02"), 0.05, "neck_02")
    limb("neck_02", P("neck_02"), P("head"), 0.05, "head")
    hc = P("head") + np.array([0.0, -0.04, 0.10])
    rigid(*_box(hc, np.array([0.08, 0.10, 0.12])), "head")
    for s in ("l", "r"):
        limb(f"clavicle_{s}", P(f"clavicle_{s}"), P(f"upperarm_{s}"), 0.04, f"upperarm_{s}")
        limb(f"upperarm_{s}", P(f"upperarm_{s}"), P(f"lowerarm_{s}"), 0.045, f"lowerarm_{s}")
        limb(f"lowerarm_{s}", P(f"lowerarm_{s}"), P(f"hand_{s}"), 0.035, f"hand_{s}")
        # palm box from the wrist to the knuckles
        wr = P(f"hand_{s}")
        kn = 0.5 * (P(f"index_01_{s}") + P(f"pinky_01_{s}"))
        rigid(*_box(0.5 * (wr + kn), np.array([abs(kn[0] - wr[0]) / 2 + 0.005, 0.045, 0.013])), f"hand_{s}")
        for f in ("index", "middle", "ring", "pinky", "thumb"):
            r = 0.011 if f == "thumb" else 0.0085
            for k in (1, 2, 3):
                bn = f"{f}_0{k}_{s}"
                a = P(bn)
                b = P(f"{f}_0{k + 1}_{s}") if k < 3 else REST_TIPS_W[f"{f}_tip_{s}"]
                limb(bn, a, b, r, f"{f}_0{k + 1}_{s}" if k < 3 else None, blend=0.25)
        limb(f"thigh_{s}", P(f"thigh_{s}"), P(f"calf_{s}"), 0.07, f"calf_{s}")
        limb(f"calf_{s}", P(f"calf_{s}"), P(f"foot_{s}"), 0.05, f"foot_{s}")
        ft = P(f"foot_{s}")
        ball = P(f"ball_{s}")
        rigid(*_box(np.array([ft[0], 0.5 * (ft[1] + 0.05 + ball[1]), 0.045]),
                    np.array([0.045, 0.5 * abs(ball[1] - ft[1] - 0.05), 0.045])), f"foot_{s}")
        rigid(*_box(np.array([ball[0], ball[1] - 0.035, 0.02]), np.array([0.045, 0.035, 0.02])), f"ball_{s}")
    return m


# --------------------------------------------------------------------------------------------
# glTF assembly
# --------------------------------------------------------------------------------------------


def build_gltf(proportions: dict | None = None, mesh_name: str = "KiFive", with_mesh: bool = True
               ) -> tuple[dict, bytes]:
    """glTF JSON + binary buffer for the KiFive skeleton (and body mesh)."""
    local_w = rest_local_offsets(proportions)
    n = len(BONES)
    gpos_w = np.zeros((n, 3))
    for i, p in enumerate(PARENTS):
        gpos_w[i] = local_w[i] if p < 0 else gpos_w[p] + local_w[i]
    local_g = w_to_gltf(local_w)
    gpos_g = w_to_gltf(gpos_w)

    blob = bytearray()
    views: list[dict] = []
    accs: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        blob.extend(data)
        views.append(v)
        return len(views) - 1

    def add_acc(arr: np.ndarray, ctype: int, atype: str, target: int | None = None, minmax: bool = False) -> int:
        a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype,
             "count": int(arr.shape[0]), "type": atype}
        if minmax:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    # inverse bind matrices: global bind = translation(gpos_g) (identity rotations)
    ibm = np.tile(np.eye(4), (n, 1, 1))
    ibm[:, :3, 3] = -gpos_g
    ibm_cm = np.ascontiguousarray(ibm.transpose(0, 2, 1)).astype("<f4").reshape(n, 16)   # column-major

    nodes: list[dict] = []
    for i in range(n):
        nd: dict = {"name": BONES[i], "translation": [float(x) for x in local_g[i]]}
        kids = [k for k, p in enumerate(PARENTS) if p == i]
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    root = PARENTS.index(-1)
    scene_nodes = [root]
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "kifive-hub gltf_export"},
        "scene": 0,
        "scenes": [{"name": "KiFive", "nodes": scene_nodes}],
        "nodes": nodes,
    }
    if with_mesh:
        body = _body_mesh(gpos_w)
        Pw = np.concatenate(body.pos)
        Nw = np.concatenate(body.nrm)
        J = np.concatenate(body.jnt)
        W = np.concatenate(body.wgt)
        W = np.clip(W, 0.0, None)
        W /= W.sum(axis=1, keepdims=True)
        # unused slots: joint 0, weight 0 (joints with non-zero weight are unique by construction)
        J = np.where(W > 0, J, 0)
        I = np.concatenate(body.idx).reshape(-1)
        Pg = w_to_gltf(Pw).astype("<f4")
        Ng = w_to_gltf(Nw)
        Ng = (Ng / np.linalg.norm(Ng, axis=1, keepdims=True)).astype("<f4")
        a_pos = add_acc(Pg, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)
        a_nrm = add_acc(Ng, FLOAT, "VEC3", ARRAY_BUFFER)
        a_jnt = add_acc(J.astype("<u2"), UNSIGNED_SHORT, "VEC4", ARRAY_BUFFER)
        a_wgt = add_acc(W.astype("<f4"), FLOAT, "VEC4", ARRAY_BUFFER)
        if len(Pg) < 65536:
            a_idx = add_acc(I.astype("<u2"), UNSIGNED_SHORT, "SCALAR", ELEMENT_ARRAY_BUFFER)
        else:
            a_idx = add_acc(I.astype("<u4"), UNSIGNED_INT, "SCALAR", ELEMENT_ARRAY_BUFFER)
        a_ibm = add_acc(ibm_cm, FLOAT, "MAT4")
        mesh_node = len(nodes)
        nodes.append({"name": mesh_name, "mesh": 0, "skin": 0})
        scene_nodes.append(mesh_node)
        gltf["meshes"] = [{"name": mesh_name, "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
            "indices": a_idx, "mode": 4}]}]
    else:
        a_ibm = add_acc(ibm_cm, FLOAT, "MAT4")
    gltf["skins"] = [{"name": "KiFive", "inverseBindMatrices": a_ibm, "joints": list(range(n)), "skeleton": root}]
    gltf["accessors"] = accs
    gltf["bufferViews"] = views
    while len(blob) % 4:
        blob.append(0)
    gltf["buffers"] = [{"byteLength": len(blob)}]
    return gltf, bytes(blob)


def write_glb(path: str | Path, gltf: dict, binary: bytes) -> int:
    """Write a GLB container; returns the file size."""
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    bn = binary + b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(bn)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total))
        f.write(struct.pack("<II", len(js), GLB_JSON))
        f.write(js)
        f.write(struct.pack("<II", len(bn), GLB_BIN))
        f.write(bn)
    return total


def export_glb(path: str | Path, proportions: dict | None = None, with_mesh: bool = True) -> dict:
    """Export ``KiFive.glb``. Returns a small summary (bones, vertices, bytes)."""
    gltf, binary = build_gltf(proportions, with_mesh=with_mesh)
    size = write_glb(path, gltf, binary)
    verts = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"] if with_mesh else 0
    return {"path": str(path), "bones": len(BONES), "vertices": int(verts), "bytes": int(size)}


def read_glb(data: bytes) -> tuple[dict, bytes]:
    """Parse a GLB container (validates header and chunk layout). Returns (json, bin)."""
    if len(data) < 20:
        raise ValueError("GLB too short")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError("bad GLB header")
    jl, jt = struct.unpack_from("<II", data, 12)
    if jt != GLB_JSON or jl % 4:
        raise ValueError("bad JSON chunk")
    js = json.loads(data[20:20 + jl].decode("utf-8"))
    off = 20 + jl
    binary = b""
    if off < len(data):
        bl, bt = struct.unpack_from("<II", data, off)
        if bt != GLB_BIN or bl % 4 or off + 8 + bl != len(data):
            raise ValueError("bad BIN chunk")
        binary = data[off + 8: off + 8 + bl]
    return js, binary
