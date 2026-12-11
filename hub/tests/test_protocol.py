"""KFV1 protocol: golden vectors (protocol/testvectors) decode and re-encode byte-exactly."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from kifive_hub import protocol as P

REPO = Path(__file__).resolve().parents[2]
TV = REPO / "protocol" / "testvectors"
VECTORS = json.loads((TV / "vectors.json").read_text())


def _bin(name: str) -> bytes:
    v = VECTORS[name]
    data = (TV / v["file"]).read_bytes()
    assert len(data) == v["size"]
    return data


def test_frame_golden_decode_and_reencode():
    data = _bin("kfv1_frame")
    f = VECTORS["kfv1_frame"]["fields"]
    pkt = P.decode(data)
    assert isinstance(pkt, P.FramePacket)
    assert pkt.flags == f["flags"]
    assert pkt.has_person and pkt.ts_realtime
    assert pkt.device_id == f["device_id"]
    assert pkt.frame_seq == f["frame_seq"]
    assert pkt.capture_ts_ns == f["capture_ts_ns"]
    assert pkt.exposure_ns == f["exposure_ns"]
    assert pkt.rolling_skew_ns == f["rolling_skew_ns"]
    assert (pkt.image_w, pkt.image_h) == (f["image_w"], f["image_h"])
    assert pkt.layout_id == f["layout_id"]
    assert pkt.infer_time_ms == pytest.approx(f["infer_time_100us"] / 10.0)
    assert pkt.person_score == pytest.approx(f["person_score_q"] / 1000.0)
    assert list(pkt.bbox) == f["bbox"]
    assert pkt.kpts.dtype == np.float32 and pkt.kpts.shape == (5, 3)
    np.testing.assert_allclose(pkt.kpts, np.array(f["decoded_keypoints"]), rtol=0, atol=1e-6)
    expected_eff = f["capture_ts_ns"] + f["exposure_ns"] // 2 + f["rolling_skew_ns"] // 2
    assert pkt.effective_ts_ns == expected_eff
    assert P.encode_frame(pkt) == data


def test_frame_encode_from_raw_fields_matches_golden():
    """Encoding the *unquantised* vector inputs must reproduce the golden bytes (rounding,
    clamping of x/y and of conf > 1)."""
    f = VECTORS["kfv1_frame"]["fields"]
    pkt = P.FramePacket(
        device_id=f["device_id"], frame_seq=f["frame_seq"], capture_ts_ns=f["capture_ts_ns"],
        exposure_ns=f["exposure_ns"], rolling_skew_ns=f["rolling_skew_ns"], image_w=f["image_w"],
        image_h=f["image_h"], layout_id=f["layout_id"], infer_time_ms=f["infer_time_100us"] / 10.0,
        person_score=f["person_score_q"] / 1000.0, bbox=tuple(f["bbox"]), flags=f["flags"],
        kpts=np.array(f["keypoints"], dtype=np.float64))
    assert P.encode_frame(pkt) == _bin("kfv1_frame")


def test_frame_converted_golden():
    """FRAME flags bit3 TS_CONVERTED with PERSON and without TS_REALTIME (0x09), u32 max frame_seq,
    large phone clock, layout 2: decode and re-encode byte-exactly."""
    data = _bin("kfv1_frame_converted")
    f = VECTORS["kfv1_frame_converted"]["fields"]
    assert f["flags"] == P.FLAG_PERSON | P.FLAG_TS_CONVERTED == 0x09
    pkt = P.decode(data)
    assert isinstance(pkt, P.FramePacket)
    assert pkt.flags == 0x09 and pkt.has_person and pkt.ts_converted and not pkt.ts_realtime
    assert (pkt.device_id, pkt.frame_seq, pkt.capture_ts_ns) == (f["device_id"], f["frame_seq"], f["capture_ts_ns"])
    assert (pkt.image_w, pkt.image_h, pkt.layout_id) == (f["image_w"], f["image_h"], f["layout_id"])
    assert pkt.infer_time_ms == pytest.approx(f["infer_time_100us"] / 10.0)
    assert pkt.person_score == pytest.approx(f["person_score_q"] / 1000.0)
    assert list(pkt.bbox) == f["bbox"]
    np.testing.assert_allclose(pkt.kpts, np.array(f["decoded_keypoints"]), rtol=0, atol=1e-6)
    assert pkt.effective_ts_ns == f["capture_ts_ns"] + f["exposure_ns"] // 2 + f["rolling_skew_ns"] // 2
    assert P.encode_frame(pkt) == data
    raw = P.FramePacket(
        device_id=f["device_id"], frame_seq=f["frame_seq"], capture_ts_ns=f["capture_ts_ns"],
        exposure_ns=f["exposure_ns"], rolling_skew_ns=f["rolling_skew_ns"], image_w=f["image_w"],
        image_h=f["image_h"], layout_id=f["layout_id"], infer_time_ms=f["infer_time_100us"] / 10.0,
        person_score=f["person_score_q"] / 1000.0, bbox=tuple(f["bbox"]), flags=f["flags"],
        kpts=np.array(f["keypoints"], dtype=np.float64))
    assert P.encode_frame(raw) == data


@pytest.mark.parametrize("name,cls", [("kfv1_sync_ping", P.SyncPing), ("kfv1_sync_pong", P.SyncPong)])
def test_sync_golden(name, cls):
    data = _bin(name)
    pkt = P.decode(data)
    assert isinstance(pkt, cls)
    for k, v in VECTORS[name]["fields"].items():
        assert getattr(pkt, k) == v
    enc = P.encode_ping(pkt) if cls is P.SyncPing else P.encode_pong(pkt)
    assert enc == data


def test_hello_golden():
    data = _bin("kfv1_hello")
    msg = P.decode(data)
    assert isinstance(msg, P.JsonMessage)
    assert msg.type == P.MSG_HELLO and msg.name == "HELLO"
    assert msg.body == VECTORS["kfv1_hello"]["fields"]
    assert P.encode_json(P.MSG_HELLO, msg.body) == data


def test_all_golden_kfv1_files_roundtrip():
    for name, v in VECTORS.items():
        if not name.startswith("kfv1_"):
            continue
        data = (TV / v["file"]).read_bytes()
        pkt = P.decode(data)
        assert pkt is not None, name
        if isinstance(pkt, P.FramePacket):
            enc = P.encode_frame(pkt)
        elif isinstance(pkt, P.SyncPing):
            enc = P.encode_ping(pkt)
        elif isinstance(pkt, P.SyncPong):
            enc = P.encode_pong(pkt)
        else:
            enc = P.encode_json(pkt.type, pkt.body)
        assert enc == data, name


def test_quantisation_rounds_half_up():
    # floor(v + 0.5): halves round toward +inf, never to even
    vals = np.array([0.0625, 0.1875, -0.0625, -0.1875, 2.0625, -2.0625])  # x*8 = 0.5, 1.5, -0.5, -1.5, 16.5, -16.5
    q = P.quantize_xy(vals)
    assert q.tolist() == [1, 2, 0, -1, 17, -16]
    assert [math.floor(v * 8 + 0.5) for v in vals] == q.tolist()
    # banker's rounding would give 0, 2, 0, -2, 16, -16
    assert np.round(vals * 8).astype(int).tolist() != q.tolist()
    # clamping
    assert P.quantize_xy(np.array([1e6, -1e6])).tolist() == [32767, -32768]
    # confidence: clamp to [0,1] then floor(c*255+0.5)
    c = np.array([-0.5, 0.0, 0.5 / 255, 1.5 / 255, 0.5, 1.0, 1.7, np.nan])
    assert P.quantize_conf(c).tolist() == [0, 0, 1, 2, 128, 255, 255, 0]
    assert P.round_half_up(2.5) == 3 and P.round_half_up(-2.5) == -2


def test_scalar_fields_round_half_up():
    pkt = P.FramePacket(device_id="0000000000000001", frame_seq=1, capture_ts_ns=0, exposure_ns=0,
                        rolling_skew_ns=0, image_w=10, image_h=10, layout_id=2, infer_time_ms=0.05,
                        person_score=0.0005, bbox=(0.5, -0.5, 1.5, 2.5), flags=1,
                        kpts=np.zeros((26, 3)))
    d = P.encode_frame(pkt)
    hdr = P.FRAME_HEADER.unpack_from(d, 0)
    infer_q, score_q, x1, y1, x2, y2 = hdr[14], hdr[15], *hdr[16:20]
    assert infer_q == 1 and score_q == 1
    assert (x1, y1, x2, y2) == (1, 0, 2, 3)


def test_decode_rejects_bad_datagrams():
    good = _bin("kfv1_sync_ping")
    assert P.decode(b"XXXX" + good[4:]) is None                              # wrong magic
    assert P.decode(good[:4] + bytes([0x7F]) + good[5:]) is None             # unknown type
    assert P.decode(good[:5] + bytes([2]) + good[6:]) is None                # higher version
    assert P.decode(good[:-1]) is None                                       # truncated
    frame = _bin("kfv1_frame")
    assert P.decode(frame[:-1]) is None
    assert P.decode(frame + b"\x00") is None
    # num_kpts consistent with the datagram length is required
    bad = bytearray(frame)
    bad[42:44] = struct.pack("<H", 4)
    assert P.decode(bytes(bad)) is None
    assert P.decode(bytes(bad[:56 + 4 * 5])).num_kpts == 4
    # the golden vector carries 5 keypoints with layout 1: rejected only in strict mode
    assert P.decode(frame, strict_layout=True) is None
    assert P.decode(frame) is not None
    assert P.decode(P.HEADER.pack(P.MAGIC, P.MSG_STATUS, 1, 0) + b"[1,2]") is None  # not an object
    assert P.decode(P.HEADER.pack(P.MAGIC, P.MSG_STATUS, 1, 0) + b"{bad") is None
    assert P.decode(b"") is None


def test_full_layout_frame_roundtrip_and_layout_check():
    rng = np.random.default_rng(1)
    for layout_id, k in ((1, 133), (2, 26)):
        kp = np.column_stack((rng.uniform(-10, 1300, k), rng.uniform(-10, 730, k), rng.uniform(0, 1, k)))
        pkt = P.FramePacket(device_id="9f3c2a1b7d4e5f60", frame_seq=2**32 - 1, capture_ts_ns=-5,
                            exposure_ns=1, rolling_skew_ns=2, image_w=1280, image_h=720,
                            layout_id=layout_id, infer_time_ms=12.3, person_score=0.9,
                            bbox=(1, 2, 3, 4), flags=P.FLAG_PERSON, kpts=kp)
        data = P.encode_frame(pkt)
        assert len(data) == 56 + 5 * k
        back = P.decode(data)
        assert back.num_kpts == k
        np.testing.assert_allclose(back.kpts[:, :2], kp[:, :2], atol=1 / 16 + 1e-6)
        assert P.encode_frame(back) == data
        assert P.decode(data, strict_layout=True) is not None
        # wrong count for a known layout is rejected in strict mode
        wrong = P.encode_frame(P.FramePacket(**{**back.__dict__, "kpts": back.kpts[:-1]}))
        assert P.decode(wrong, strict_layout=True) is None
        assert P.decode(wrong).num_kpts == k - 1
    assert len(P.encode_frame(P.FramePacket(device_id="1", frame_seq=0, capture_ts_ns=0, exposure_ns=0,
                                            rolling_skew_ns=0, image_w=1, image_h=1, layout_id=1,
                                            infer_time_ms=0, person_score=0, bbox=(0, 0, 0, 0), flags=0,
                                            kpts=np.zeros((133, 3))))) == 721


def test_json_messages_and_limits():
    for t in (P.MSG_HELLO, P.MSG_STATUS, P.MSG_CONFIG, P.MSG_COMMAND, P.MSG_BEACON):
        body = {"cmd": "set_name", "name": "Téléphone ✓", "n": [1, 2.5, None]}
        data = P.encode_json(t, body)
        assert data[:4] == b"KFV1" and data[4] == t and data[5] == 1
        assert P.decode(data).body == body
    with pytest.raises(ValueError):
        P.encode_json(P.MSG_FRAME, {})
    with pytest.raises(ValueError):
        P.encode_json(P.MSG_STATUS, {"x": "a" * 9000})


def test_device_id_helpers():
    assert P.device_id_from_int(P.device_id_to_int("9F3C2A1B7D4E5F60")) == "9f3c2a1b7d4e5f60"
    assert P.device_id_from_int(1) == "0000000000000001"
    with pytest.raises(ValueError):
        P.device_id_to_int("1" * 17)


def test_frame_flag_bits():
    """SPEC 4.2 FRAME flags: bit0 PERSON, bit1 TS_REALTIME, bit2 ROTATED_CROP, bit3 TS_CONVERTED
    (timestamp source UNKNOWN, converted by the phone to the elapsedRealtime base)."""
    assert (P.FLAG_PERSON, P.FLAG_TS_REALTIME, P.FLAG_ROTATED_CROP, P.FLAG_TS_CONVERTED) == (1, 2, 4, 8)
    for flags, realtime, converted in ((P.FLAG_PERSON | P.FLAG_TS_CONVERTED, False, True),
                                       (P.FLAG_PERSON | P.FLAG_TS_REALTIME, True, False)):
        pkt = P.FramePacket(device_id="9f3c2a1b7d4e5f60", frame_seq=1, capture_ts_ns=123, exposure_ns=0,
                            rolling_skew_ns=0, image_w=1280, image_h=720, layout_id=2, infer_time_ms=1.0,
                            person_score=0.5, bbox=(0, 0, 1, 1), flags=flags, kpts=np.zeros((26, 3)))
        back = P.decode(P.encode_frame(pkt))
        assert back.flags == flags and back.has_person
        assert back.ts_realtime is realtime and back.ts_converted is converted
