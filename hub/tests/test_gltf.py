"""KiFive.glb export: container layout, accessors, skin, inverse bind matrices, UE axis mapping."""

from __future__ import annotations

import numpy as np
import pytest

from kifive_hub import gltf_export as G
from kifive_hub import skeleton as S
from kifive_hub.outputs.livelink import w_to_u_positions

_NP = {5126: ("<f4", 4), 5123: ("<u2", 2), 5125: ("<u4", 4), 5121: ("u1", 1)}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _accessor(js, binary, i):
    a = js["accessors"][i]
    v = js["bufferViews"][a["bufferView"]]
    dt, size = _NP[a["componentType"]]
    nc = _NC[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    assert off % 4 == 0 or a["componentType"] == 5123 and a["type"] == "SCALAR"
    assert off + a["count"] * nc * size <= v.get("byteOffset", 0) + v["byteLength"]
    assert v["byteOffset"] + v["byteLength"] <= len(binary)
    return np.frombuffer(binary, dtype=dt, count=a["count"] * nc, offset=off).reshape(a["count"], nc)


@pytest.fixture(scope="module")
def glb(tmp_path_factory):
    path = tmp_path_factory.mktemp("glb") / "KiFive.glb"
    info = G.export_glb(path)
    data = path.read_bytes()
    assert info["bytes"] == len(data) and info["bones"] == 64
    return G.read_glb(data)


def test_container_and_chunks(glb):
    js, binary = glb
    assert js["asset"]["version"] == "2.0"
    assert js["buffers"][0]["byteLength"] == len(binary)
    assert "uri" not in js["buffers"][0]
    for v in js["bufferViews"]:
        assert v["byteOffset"] % 4 == 0
        assert v["byteOffset"] + v["byteLength"] <= len(binary)


def test_skeleton_nodes_and_skin(glb):
    js, binary = glb
    skin = js["skins"][0]
    joints = skin["joints"]
    assert len(joints) == 64
    names = [js["nodes"][j]["name"] for j in joints]
    assert names == list(S.BONES)
    scene_nodes = js["scenes"][js["scene"]]["nodes"]
    root = joints[0]
    assert root in scene_nodes and js["nodes"][root]["name"] == "root"
    # hierarchy matches PARENTS; no node rotations (identity)
    parent_of = {}
    for i, nd in enumerate(js["nodes"]):
        for c in nd.get("children", []):
            parent_of[c] = i
        assert "rotation" not in nd and "scale" not in nd
    for i, j in enumerate(joints):
        p = S.PARENTS[i]
        assert parent_of.get(j, -1) == (-1 if p < 0 else joints[p])
    mesh_nodes = [n for n in js["nodes"] if "mesh" in n]
    assert len(mesh_nodes) == 1 and mesh_nodes[0]["skin"] == 0
    assert "translation" not in mesh_nodes[0] and js["nodes"].index(mesh_nodes[0]) in scene_nodes
    ibm_view = js["bufferViews"][js["accessors"][skin["inverseBindMatrices"]]["bufferView"]]
    assert "target" not in ibm_view and "byteStride" not in ibm_view


def test_inverse_bind_matrices_match_rest_pose(glb):
    js, binary = glb
    skin = js["skins"][0]
    ibm = _accessor(js, binary, skin["inverseBindMatrices"]).reshape(64, 4, 4).transpose(0, 2, 1)  # column-major
    # global bind from the node hierarchy (translations only)
    t = np.array([js["nodes"][j]["translation"] for j in skin["joints"]])
    glob = np.zeros((64, 3))
    for i, p in enumerate(S.PARENTS):
        glob[i] = t[i] if p < 0 else glob[p] + t[i]
    for i in range(64):
        M = np.eye(4)
        M[:3, 3] = glob[i]
        np.testing.assert_allclose(ibm[i] @ M, np.eye(4), atol=1e-6)
        np.testing.assert_allclose(ibm[i][3], [0, 0, 0, 1])
    # glTF rest = (x, z, -y) of the hub rest pose; in UE (x, z, y)*100 -> SPEC W->U
    np.testing.assert_allclose(glob, G.w_to_gltf(S.REST_POS_W), atol=1e-6)
    ue = np.stack((glob[:, 0], glob[:, 2], glob[:, 1]), axis=1) * 100.0
    np.testing.assert_allclose(ue, w_to_u_positions(S.REST_POS_W), atol=1e-4)
    # Manny-like: faces +Y_U (ball in front of foot), left at +X_U, up +Z
    b = S.BONE_INDEX
    assert ue[b["ball_l"], 1] > ue[b["foot_l"], 1]
    assert ue[b["upperarm_l"], 0] > 0 and ue[b["head"], 2] > 150


def test_mesh_accessors_and_weights(glb):
    js, binary = glb
    prim = js["meshes"][0]["primitives"][0]
    pos = _accessor(js, binary, prim["attributes"]["POSITION"])
    a = js["accessors"][prim["attributes"]["POSITION"]]
    np.testing.assert_allclose(a["min"], pos.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(a["max"], pos.max(axis=0), atol=1e-6)
    nrm = _accessor(js, binary, prim["attributes"]["NORMAL"])
    np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-5)
    jnt = _accessor(js, binary, prim["attributes"]["JOINTS_0"]).astype(int)
    wgt = _accessor(js, binary, prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
    idx = _accessor(js, binary, prim["indices"]).reshape(-1)
    assert len(pos) == len(nrm) == len(jnt) == len(wgt)
    assert idx.max() < len(pos) and len(idx) % 3 == 0
    assert jnt.max() < 64 and (wgt >= 0).all()
    np.testing.assert_allclose(wgt.sum(axis=1), 1.0, atol=2e-6 * 4)
    for j, w in zip(jnt, wgt):
        nz = j[w > 0]
        assert len(nz) == len(set(nz.tolist()))
    assert set(np.unique(jnt[wgt > 0])) >= {S.BONE_INDEX[n] for n in ("pelvis", "head", "hand_l", "foot_r", "index_03_l")}
    # skinning at bind pose reproduces the vertices: sum w * (G_j * IBM_j) v = v
    ibm = _accessor(js, binary, js["skins"][0]["inverseBindMatrices"]).reshape(64, 4, 4).transpose(0, 2, 1)
    t = np.array([js["nodes"][j]["translation"] for j in js["skins"][0]["joints"]])
    glob = np.zeros((64, 3))
    for i, p in enumerate(S.PARENTS):
        glob[i] = t[i] if p < 0 else glob[p] + t[i]
    Gm = np.tile(np.eye(4), (64, 1, 1))
    Gm[:, :3, 3] = glob
    skin = Gm @ ibm
    vh = np.concatenate((pos, np.ones((len(pos), 1))), axis=1)
    out = np.einsum("vk,vkij,vj->vi", wgt, skin[jnt], vh)[:, :3]
    np.testing.assert_allclose(out, pos, atol=1e-5)


def test_with_proportions_and_pygltflib(tmp_path):
    props = dict(S.REST_SEGMENTS)
    props["thigh"] = 0.5
    js, binary = G.build_gltf(props)
    skin = js["skins"][0]
    t = np.array([js["nodes"][j]["translation"] for j in skin["joints"]])
    assert np.linalg.norm(t[S.BONE_INDEX["calf_l"]]) == pytest.approx(0.5)
    pygltflib = pytest.importorskip("pygltflib")
    path = tmp_path / "k.glb"
    G.write_glb(path, js, binary)
    g = pygltflib.GLTF2().load(str(path))
    assert len(g.skins[0].joints) == 64 and g.nodes[0].name == "root"
