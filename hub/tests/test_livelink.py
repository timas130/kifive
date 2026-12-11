"""KFLL encoder: golden vectors, W -> U conversion, LiveLinkOutput over a real UDP socket."""

from __future__ import annotations

import json
import socket
import zlib
from pathlib import Path

import numpy as np
import pytest

from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.engine import PoseResult
from kifive_hub.outputs import livelink as LL

REPO = Path(__file__).resolve().parents[2]
TV = REPO / "protocol" / "testvectors"
VECTORS = json.loads((TV / "vectors.json").read_text())


@pytest.mark.parametrize("name", ["kfll_static", "kfll_static_basic"])
def test_static_golden(name):
    v = VECTORS[name]
    f = v["fields"]
    data = (TV / v["file"]).read_bytes()
    pkt, sid = LL.encode_static(f["subject"], f["role"], [b[0] for b in f["bones"]],
                                [b[1] for b in f["bones"]], f["curves"])
    assert sid == f["static_id"]
    assert pkt == data
    d = LL.decode(data)
    assert d["static_id"] == sid and d["role"] == f["role"] and d["curves"] == f["curves"]
    assert [list(b) for b in d["bones"]] == f["bones"]


def test_frame_golden():
    v = VECTORS["kfll_frame"]
    f = v["fields"]
    data = (TV / v["file"]).read_bytes()
    pkt = LL.encode_frame(f["subject"], f["static_id"], f["frame_seq"], f["timestamp_s"],
                          np.array(f["transforms"], dtype=np.float64), f["curves"])
    assert pkt == data
    d = LL.decode(data)
    assert d["frame_seq"] == f["frame_seq"] and d["timestamp_s"] == f["timestamp_s"]
    np.testing.assert_allclose(d["transforms"], f["transforms"], atol=1e-6)


def test_static_id_is_crc_of_tail():
    pkt, sid = LL.encode_static("KiFive", 0, S.BONES, S.PARENTS, S.CURVE_NAMES)
    n = int.from_bytes(pkt[8:10], "little")
    tail = pkt[8 + 2 + n + 4:]
    assert zlib.crc32(tail) == sid
    d = LL.decode(pkt)
    assert [b[0] for b in d["bones"]] == list(S.BONES)
    assert [b[1] for b in d["bones"]] == list(S.PARENTS)
    assert d["curves"] == list(S.CURVE_NAMES)


def test_w_to_u_conversion_matches_axis_map():
    """q' = (w, -M v) for the det -1 map M = diag(1, -1, 1): R_U = M R_W M^T."""
    rng = np.random.default_rng(0)
    q = Q.normalize(rng.normal(size=(50, 4)))
    M = np.diag([1.0, -1.0, 1.0])
    R_w = Q.to_matrix(q)
    R_u_expected = M @ R_w @ M.T
    qu_xyzw = LL.w_to_u_quats(q)
    R_u = Q.to_matrix(Q.from_xyzw(qu_xyzw))
    np.testing.assert_allclose(R_u, R_u_expected, atol=1e-12)
    np.testing.assert_allclose(LL.w_to_u_positions([[1.0, 2.0, 3.0]]), [[100.0, -200.0, 300.0]])
    # character rest frame: faces -Y_W (forward) -> +Y_U; left +X_W -> +X_U
    np.testing.assert_allclose(LL.w_to_u_positions([0.0, -1.0, 0.0]), [0.0, 100.0, 0.0])


def _pose(rng) -> PoseResult:
    lr = Q.normalize(rng.normal(size=(64, 4)) * 0.1 + np.array([1, 0, 0, 0]))
    lp = S.rest_local_offsets()
    lp[1] = [0.1, -0.2, 0.93]
    gr, gp = S.fk(lr, lp)
    K = 133
    return PoseResult(timestamp_ns=1_234_567_812_500, joints_w=np.zeros((K, 3)), joint_conf=np.zeros(K),
                      views_used=np.zeros(K, int), bone_local_rot=lr, bone_local_pos=lp, bone_global_rot=gr,
                      bone_global_pos=gp, curves={n: 0.01 * i for i, n in enumerate(S.CURVE_NAMES)},
                      contacts=(True, False), per_camera={})


def test_pose_to_ue_transforms_and_fk_consistency():
    rng = np.random.default_rng(3)
    pose = _pose(rng)
    tr = LL.pose_to_ue_transforms(pose)
    assert tr.shape == (64, 7)
    # FK in Unreal space from the converted locals equals the converted W globals
    q_u = Q.from_xyzw(tr[:, 3:])
    gr_u, gp_u = S.fk(q_u, tr[:, :3])
    np.testing.assert_allclose(gp_u, LL.w_to_u_positions(pose.bone_global_pos), atol=1e-9)
    R_expected = np.diag([1.0, -1.0, 1.0]) @ Q.to_matrix(pose.bone_global_rot) @ np.diag([1.0, -1.0, 1.0])
    np.testing.assert_allclose(Q.to_matrix(gr_u), R_expected, atol=1e-9)


def test_livelink_output_sends_static_every_second_and_frames():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]
    out = LL.LiveLinkOutput("127.0.0.1", port)
    try:
        pose = _pose(np.random.default_rng(5))
        pk = out.packets(pose, now_s=100.0)
        assert len(pk) == 4                      # 2 STATIC + 2 FRAME
        pk2 = out.packets(pose, now_s=100.5)
        assert len(pk2) == 2                     # frames only
        pk3 = out.packets(pose, now_s=101.0)
        assert len(pk3) == 4                     # static again after 1 s
        st = LL.decode(pk[0])
        fr = LL.decode(pk[2])
        assert st["type"] == LL.TYPE_STATIC and st["subject"] == "KiFive" and st["role"] == 0
        assert fr["static_id"] == st["static_id"] and len(fr["transforms"]) == 64
        assert len(fr["curves"]) == len(S.CURVE_NAMES)
        assert fr["timestamp_s"] == pytest.approx(1234.5678125)
        assert fr["curves"][S.CURVE_NAMES.index("kf_contact_l")] == pytest.approx(0.01 * S.CURVE_NAMES.index("kf_contact_l"))
        face_st = LL.decode(pk[1])
        face_fr = LL.decode(pk[3])
        assert face_st["role"] == LL.ROLE_BASIC and face_st["bones"] == [] and face_st["curves"] == list(S.FACE_CURVE_NAMES)
        assert face_fr["static_id"] == face_st["static_id"] and len(face_fr["transforms"]) == 0
        assert fr["frame_seq"] + 1 == LL.decode(pk2[0])["frame_seq"]
        # real socket path
        out.force_static()
        out.send(pose)
        got = [rx.recv(65535) for _ in range(4)]
        kinds = sorted((LL.decode(g)["type"], LL.decode(g)["subject"]) for g in got)
        assert kinds == [(1, "KiFive"), (1, "KiFive_Face"), (2, "KiFive"), (2, "KiFive_Face")]
    finally:
        out.close()
        rx.close()
