"""OSC encoder (against python-osc when installed, and hand-checked bytes) and the VMC mapping."""

from __future__ import annotations

import socket
import struct

import numpy as np
import pytest

from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.engine import PoseResult
from kifive_hub.outputs import osc as OSC
from kifive_hub.outputs import vmc as V


def test_osc_hand_checked_bytes():
    # research note 6: /VMC/Ext/Bone/Pos "Hips" 0 0.95 0 0 0 0 1 (68 bytes)
    m = OSC.osc_message("/VMC/Ext/Bone/Pos", "Hips", 0.0, 0.95, 0.0, 0.0, 0.0, 0.0, 1.0)
    expected = bytes.fromhex(
        "2f564d432f4578742f426f6e652f506f"
        "730000002c7366666666666666000000"
        "4869707300000000000000003f733333"
        "00000000000000000000000000000000"
        "3f800000")
    assert m == expected and len(m) == 68
    assert OSC.osc_message("/VMC/Ext/Blend/Apply") == b"/VMC/Ext/Blend/Apply\x00\x00\x00\x00,\x00\x00\x00"
    assert OSC.osc_message("/VMC/Ext/OK", 1) == b"/VMC/Ext/OK\x00,i\x00\x00\x00\x00\x00\x01"
    assert OSC.osc_string("abcd") == b"abcd\x00\x00\x00\x00"
    assert OSC.osc_string("") == b"\x00\x00\x00\x00"
    assert len(OSC.osc_message("/VMC/Ext/Blend/Val", "Blink_L", 0.5)) == 36
    b = OSC.osc_bundle([m])
    assert b[:16] == b"#bundle\x00" + b"\x00" * 7 + b"\x01"
    assert struct.unpack(">i", b[16:20])[0] == 68 and b[20:] == m
    with pytest.raises(TypeError):
        OSC.osc_message("/x", True)
    with pytest.raises(TypeError):
        OSC.osc_message("/x", np.float32(1.0))


def test_osc_matches_python_osc():
    pytest.importorskip("pythonosc")
    from pythonosc.osc_bundle_builder import IMMEDIATELY, OscBundleBuilder
    from pythonosc.osc_message_builder import OscMessageBuilder

    def ref(address, *args):
        b = OscMessageBuilder(address=address)
        for a in args:
            b.add_arg(a)
        return b.build().dgram

    cases = [
        ("/VMC/Ext/OK", (1,)),
        ("/VMC/Ext/OK", (1, 3, 0, 1)),
        ("/VMC/Ext/T", (12.5,)),
        ("/VMC/Ext/Root/Pos", ("root", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        ("/VMC/Ext/Bone/Pos", ("Jaw", 0.1, -0.2, 0.3, 0.0, 0.7071, 0.0, 0.7071)),
        ("/VMC/Ext/Bone/Pos", ("LeftThumbIntermediate", 1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9)),
        ("/VMC/Ext/Blend/Val", ("EyeBlinkLeft", 0.25)),
        ("/VMC/Ext/Blend/Val", ("あ", 1.0)),
        ("/VMC/Ext/Blend/Apply", ()),
    ]
    msgs = []
    for addr, args in cases:
        mine = OSC.osc_message(addr, *args)
        assert mine == ref(addr, *args), addr
        msgs.append(mine)
    bb = OscBundleBuilder(IMMEDIATELY)
    for addr, args in cases:
        mb = OscMessageBuilder(address=addr)
        for a in args:
            mb.add_arg(a)
        bb.add_content(mb.build())
    assert OSC.osc_bundle(msgs) == bb.build().dgram
    # python-osc parses our bundles back
    from pythonosc.osc_bundle import OscBundle
    parsed = OscBundle(OSC.osc_bundle(msgs))
    assert parsed.num_contents == len(cases)


def test_pack_bundles_limit_and_order():
    msgs = [OSC.osc_message("/VMC/Ext/Bone/Pos", f"B{i}", *([0.0] * 7)) for i in range(60)]
    packed = OSC.pack_bundles(msgs, 1400)
    assert all(len(p) <= 1400 for p in packed)
    out = []
    for p in packed:
        off = 16
        while off < len(p):
            (n,) = struct.unpack_from(">i", p, off)
            out.append(p[off + 4: off + 4 + n])
            off += 4 + n
    assert out == msgs


def test_w_to_unity_conversion():
    """SPEC 2.1: p_Y = (-x, z, -y); q -> (w, x, -z, y); i.e. R_Y = M R_W M^T with det M = -1."""
    M = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    rng = np.random.default_rng(1)
    q = Q.normalize(rng.normal(size=(40, 4)))
    R_y = Q.to_matrix(Q.from_xyzw(V.w_to_unity_quats(q)))
    np.testing.assert_allclose(R_y, M @ Q.to_matrix(q) @ M.T, atol=1e-12)
    np.testing.assert_allclose(V.w_to_unity_positions([1.0, 2.0, 3.0]), [-1.0, 3.0, -2.0])
    # avatar forward (-Y_W) -> +Z_Y, avatar left (+X_W) -> -X_Y
    np.testing.assert_allclose(V.w_to_unity_positions([0.0, -1.0, 0.0]), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(V.w_to_unity_positions([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0])


def _decode_osc(msg: bytes):
    def rs(off):
        end = msg.index(b"\x00", off)
        s = msg[off:end].decode()
        return s, (end + 4) & ~3
    addr, off = rs(0)
    tags, off = rs(off)
    args = []
    for t in tags[1:]:
        if t == "s":
            s, off = rs(off)
            args.append(s)
        elif t == "f":
            args.append(struct.unpack_from(">f", msg, off)[0])
            off += 4
        elif t == "i":
            args.append(struct.unpack_from(">i", msg, off)[0])
            off += 4
    return addr, tags, args


def _pose_from_locals(lr):
    lp = S.rest_local_offsets()
    lp[1] = [0.05, -0.1, 0.9]
    gr, gp = S.fk(lr, lp)
    K = 133
    curves = {n: 0.0 for n in S.CURVE_NAMES}
    curves.update({"EyeBlinkLeft": 1.0, "EyeBlinkRight": 0.6, "JawOpen": 0.8})
    return PoseResult(timestamp_ns=0, joints_w=np.zeros((K, 3)), joint_conf=np.zeros(K), views_used=np.zeros(K, int),
                      bone_local_rot=lr, bone_local_pos=lp, bone_global_rot=gr, bone_global_pos=gp,
                      curves=curves, contacts=(False, False), per_camera={})


def test_vmc_frame_structure_and_local_rotations():
    rng = np.random.default_rng(7)
    lr = Q.normalize(rng.normal(size=(64, 4)) * 0.2 + np.array([1, 0, 0, 0]))
    pose = _pose_from_locals(lr)
    out = V.VmcOutput("127.0.0.1", 9, perfect_sync=True)
    try:
        msgs = out.messages(pose, t_s=3.5)
        dec = [_decode_osc(m) for m in msgs]
        addrs = [d[0] for d in dec]
        assert addrs[0] == "/VMC/Ext/Root/Pos" and dec[0][2][0] == "root" and dec[0][2][1:] == [0, 0, 0, 0, 0, 0, 1]
        assert addrs[-3:] == ["/VMC/Ext/Blend/Apply", "/VMC/Ext/OK", "/VMC/Ext/T"]
        assert dec[-2][1] == ",i" and dec[-2][2] == [1]
        assert dec[-1][1] == ",f" and dec[-1][2][0] == pytest.approx(3.5)
        bones = [d for d in dec if d[0] == "/VMC/Ext/Bone/Pos"]
        names = [b[2][0] for b in bones]
        assert names[0] == "Hips" and len(names) == 52 and len(set(names)) == 52   # 55 minus eyes and jaw
        for b in bones + [d for d in dec if d[0] == "/VMC/Ext/Blend/Val"]:
            assert set(b[1][2:]) == {"f"}                        # every numeric arg is float32
        blends = {d[2][0]: d[2][1] for d in dec if d[0] == "/VMC/Ext/Blend/Val"}
        assert blends["Blink"] == pytest.approx(0.6) and blends["Blink_L"] == pytest.approx(0.4)
        assert blends["Blink_R"] == pytest.approx(0.0, abs=1e-7) and "JawOpen" in blends
        # rotations: recompose Unity globals through the VMC hierarchy and compare with W globals
        parents = V._vmc_parents(True)
        q_y = {b[2][0]: Q.from_xyzw(np.array(b[2][4:8])) for b in bones}
        g_y = {}
        for n in names:
            p = parents[n]
            g_y[n] = q_y[n] if p is None else Q.mul(g_y[p], q_y[n])
        M = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
        inv_map = {v: k for k, v in V.VMC_BONE_MAP.items()}
        for n in names:
            kf = S.BONE_INDEX[inv_map[n]]
            R_expected = M @ Q.to_matrix(pose.bone_global_rot[kf]) @ M.T
            np.testing.assert_allclose(Q.to_matrix(g_y[n]), R_expected, atol=2e-6)
        # positions: Hips = world position, others = rest offsets from the VMC parent
        hips = np.array(bones[0][2][1:4])
        np.testing.assert_allclose(hips, V.w_to_unity_positions(pose.bone_global_pos[1]), atol=1e-6)
        chest = [b for b in bones if b[2][0] == "Chest"][0]
        off_w = S.REST_POS_W[S.BONE_INDEX["spine_03"]] - S.REST_POS_W[S.BONE_INDEX["spine_01"]]
        np.testing.assert_allclose(chest[2][1:4], V.w_to_unity_positions(off_w), atol=1e-6)
        packets = out.packets(pose, 3.5)
        assert all(len(p) <= 1400 for p in packets) and len(packets) >= 4
    finally:
        out.close()


def test_vmc_without_upper_chest_and_udp_send():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    pose = _pose_from_locals(Q.identity(64))
    out = V.VmcOutput("127.0.0.1", rx.getsockname()[1], send_upper_chest=False)
    try:
        names = [_decode_osc(m)[2][0] for m in out.messages(pose) if m.startswith(b"/VMC/Ext/Bone/Pos")]
        assert "UpperChest" not in names and len(names) == 51
        out.send(pose)
        n = len(out.packets(pose))
        got = [rx.recv(65535) for _ in range(n)]
        assert all(g.startswith(b"#bundle\x00") for g in got)
    finally:
        out.close()
        rx.close()
