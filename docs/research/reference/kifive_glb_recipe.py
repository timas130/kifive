import json
import struct

import numpy as np

# glTF enums
FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
GLB_MAGIC, GLB_JSON, GLB_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


def ue_to_gltf_pos(p_cm):
    x, y, z = p_cm
    return np.array([x, z, y], dtype=np.float64) / 100.0


def ue_to_gltf_quat(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([-x, -z, -y, w], dtype=np.float64)


def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs(t, q=(0, 0, 0, 1)):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat3(q)
    m[:3, 3] = t
    return m


def _octahedron(a, b, radius):
    """Flat-shaded octahedron spanning a->b (bone shape). Returns (pos[24,3], nrm[24,3])."""
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-6:                      # leaf joint: small diamond around a
        d = np.array([0.0, 1.0, 0.0]) * radius * 2
        length = np.linalg.norm(d)
    u = d / length
    tmp = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 0, 1.0])
    v = np.cross(u, tmp); v /= np.linalg.norm(v)
    w = np.cross(u, v)
    mid = a + d * 0.2
    ring = [mid + radius * v, mid + radius * w, mid - radius * v, mid - radius * w]
    tip0, tip1 = a, a + d
    tris = []
    for i in range(4):
        r0, r1 = ring[i], ring[(i + 1) % 4]
        tris.append((tip0, r1, r0))       # CCW seen from outside (glTF front face = CCW)
        tris.append((tip1, r0, r1))
    pos, nrm = [], []
    for p0, p1, p2 in tris:
        n = np.cross(p1 - p0, p2 - p0)
        n /= (np.linalg.norm(n) or 1.0)
        pos += [p0, p1, p2]
        nrm += [n, n, n]
    return np.array(pos), np.array(nrm)


def write_skinned_glb(path, names, parents, local_t, local_q=None, radius=0.01, mesh_name="Body"):
    """names[i], parents[i] (-1 for the single root), local_t[i] (m, glTF), local_q[i] (xyzw).
    Joints must be ordered parent-before-child."""
    n = len(names)
    local_q = [np.array([0, 0, 0, 1.0])] * n if local_q is None else [np.asarray(q, float) for q in local_q]
    assert sum(1 for p in parents if p < 0) == 1, "exactly one root joint"
    glob = [None] * n
    for i in range(n):
        L = trs(local_t[i], local_q[i])
        glob[i] = L if parents[i] < 0 else glob[parents[i]] @ L
    world = np.array([g[:3, 3] for g in glob])
    ibm = np.array([np.linalg.inv(g) for g in glob])          # inverse bind matrices

    # geometry: one octahedron per joint, toward its first child
    first_child = {}
    for i, p in enumerate(parents):
        if p >= 0:
            first_child.setdefault(p, i)
    P, N, J, W = [], [], [], []
    for i in range(n):
        b = world[first_child[i]] if i in first_child else world[i]
        pos, nrm = _octahedron(world[i], b, radius)
        P.append(pos); N.append(nrm)
        J.append(np.tile([i, 0, 0, 0], (len(pos), 1)))
        W.append(np.tile([1.0, 0, 0, 0], (len(pos), 1)))
    P = np.concatenate(P).astype("<f4"); N = np.concatenate(N).astype("<f4")
    J = np.concatenate(J).astype("<u2"); W = np.concatenate(W).astype("<f4")
    idx = np.arange(len(P), dtype="<u4")
    idx_type = UNSIGNED_INT
    if len(P) < 65536:
        idx = idx.astype("<u2"); idx_type = UNSIGNED_SHORT

    blob = bytearray(); views = []; accs = []

    def add_view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        blob.extend(data); views.append(v)
        return len(views) - 1

    def add_acc(arr, ctype, atype, target=None, minmax=False):
        a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype,
             "count": int(arr.shape[0]), "type": atype}
        if minmax:
            a["min"] = arr.min(axis=0).astype(float).tolist()
            a["max"] = arr.max(axis=0).astype(float).tolist()
        accs.append(a)
        return len(accs) - 1

    a_pos = add_acc(P, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)   # POSITION needs min/max
    a_nrm = add_acc(N, FLOAT, "VEC3", ARRAY_BUFFER)
    a_jnt = add_acc(J, UNSIGNED_SHORT, "VEC4", ARRAY_BUFFER)       # JOINTS_0: u8/u16, not normalized
    a_wgt = add_acc(W, FLOAT, "VEC4", ARRAY_BUFFER)                # WEIGHTS_0: f32 (sum = 1)
    a_idx = add_acc(idx, idx_type, "SCALAR", ELEMENT_ARRAY_BUFFER)
    # MAT4 is column-major in glTF: numpy row-major M -> write M.T in C order
    ibm_cm = np.ascontiguousarray(ibm.transpose(0, 2, 1)).astype("<f4").reshape(n, 16)
    a_ibm = add_acc(ibm_cm, FLOAT, "MAT4")                         # no target / byteStride allowed

    nodes = []
    for i in range(n):
        nd = {"name": names[i], "translation": [float(x) for x in local_t[i]]}
        if not np.allclose(local_q[i], [0, 0, 0, 1]):
            nd["rotation"] = [float(x) for x in local_q[i]]
        kids = [k for k, p in enumerate(parents) if p == i]
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    root = parents.index(-1)
    mesh_node = len(nodes)
    nodes.append({"name": mesh_name, "mesh": 0, "skin": 0})      # top-level, identity transform

    gltf = {
        "asset": {"version": "2.0", "generator": "kifive make_skinned_glb"},
        "scene": 0,
        "scenes": [{"nodes": [root, mesh_node]}],                   # root joint is top-level (no 'Armature' parent)
        "nodes": nodes,
        "meshes": [{"name": mesh_name, "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
            "indices": a_idx, "mode": 4}]}],
        "skins": [{"name": "skin", "inverseBindMatrices": a_ibm, "joints": list(range(n)), "skeleton": root}],
        "accessors": accs,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)                                     # JSON chunk padded with spaces
    bin_ = bytes(blob) + b"\x00" * (-len(blob) % 4)                 # BIN chunk padded with zeros
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, 2, total))
        f.write(struct.pack("<II", len(js), GLB_JSON)); f.write(js)
        f.write(struct.pack("<II", len(bin_), GLB_BIN)); f.write(bin_)
    return gltf, P, J, W, glob, ibm


# --- UE5 Manny core skeleton, reference pose, UE component space (cm), center + left side.
#     Right side = mirror (x -> -x, "_l" -> "_r"). Source: SKM_Manny UE 5.8 export (see section 3).
MANNY_CORE_CL = [
    ("root", None, (0.00, 0.00, 0.00)), ("pelvis", "root", (0.00, 2.28, 95.90)),
    ("spine_01", "pelvis", (0.00, 2.05, 99.57)), ("spine_02", "spine_01", (0.00, 3.32, 106.24)),
    ("spine_03", "spine_02", (0.00, 4.25, 113.42)), ("spine_04", "spine_03", (0.00, 3.72, 121.93)),
    ("spine_05", "spine_04", (0.00, 0.53, 141.10)), ("neck_01", "spine_05", (0.00, -1.57, 152.80)),
    ("neck_02", "neck_01", (0.00, -0.35, 157.77)), ("head", "neck_02", (0.00, 0.66, 162.58)),
    ("clavicle_l", "spine_05", (1.43, -1.74, 146.30)), ("upperarm_l", "clavicle_l", (19.01, -2.56, 143.58)),
    ("lowerarm_l", "upperarm_l", (35.01, -1.91, 120.89)), ("hand_l", "lowerarm_l", (47.77, 15.70, 104.47)),
    ("thumb_01_l", "hand_l", (46.23, 18.50, 102.96)), ("thumb_02_l", "thumb_01_l", (45.19, 22.22, 100.91)),
    ("thumb_03_l", "thumb_02_l", (45.05, 24.23, 98.57)),
    ("index_metacarpal_l", "hand_l", (48.14, 19.70, 103.23)), ("index_01_l", "index_metacarpal_l", (50.53, 23.73, 99.68)),
    ("index_02_l", "index_01_l", (50.99, 25.94, 96.28)), ("index_03_l", "index_02_l", (50.81, 26.93, 93.89)),
    ("middle_metacarpal_l", "hand_l", (49.69, 18.13, 102.92)), ("middle_01_l", "middle_metacarpal_l", (52.65, 21.98, 99.22)),
    ("middle_02_l", "middle_01_l", (52.97, 24.27, 94.60)), ("middle_03_l", "middle_02_l", (52.39, 24.88, 92.28)),
    ("ring_metacarpal_l", "hand_l", (50.33, 17.13, 102.40)), ("ring_01_l", "ring_metacarpal_l", (53.69, 19.78, 98.72)),
    ("ring_02_l", "ring_01_l", (54.47, 21.69, 94.19)), ("ring_03_l", "ring_02_l", (54.15, 22.25, 92.01)),
    ("pinky_metacarpal_l", "hand_l", (50.95, 16.07, 101.90)), ("pinky_01_l", "pinky_metacarpal_l", (53.54, 17.63, 97.97)),
    ("pinky_02_l", "pinky_01_l", (54.55, 18.76, 94.47)), ("pinky_03_l", "pinky_02_l", (54.36, 19.20, 92.48)),
    ("thigh_l", "pelvis", (9.97, 2.54, 93.54)), ("calf_l", "thigh_l", (12.33, 2.60, 50.27)),
    ("foot_l", "calf_l", (14.09, -0.99, 8.24)), ("ball_l", "foot_l", (15.78, 13.93, 0.75)),
]


def manny_core():
    rows = list(MANNY_CORE_CL)
    for name, par, (x, y, z) in MANNY_CORE_CL:
        if name.endswith("_l"):
            rows.append((name[:-2] + "_r", par[:-2] + "_r" if par.endswith("_l") else par, (-x, y, z)))
    return rows


if __name__ == "__main__":
    import sys
    rows = manny_core()                                 # parent-before-child order preserved
    names = [r[0] for r in rows]
    parents = [-1 if r[1] is None else names.index(r[1]) for r in rows]
    world = {r[0]: ue_to_gltf_pos(r[2]) for r in rows}
    local_t = [world[n] - (world[rows[i][1]] if rows[i][1] else 0) for i, n in enumerate(names)]
    write_skinned_glb(sys.argv[1], names, parents, local_t)   # identity joint rotations
    print("wrote", sys.argv[1], len(names), "joints")
