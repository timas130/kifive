#!/usr/bin/env python3
"""Generate the golden packets shared by the Python, Kotlin and C++ test suites.

Run from anywhere: `python3 protocol/testvectors/generate.py`. It rewrites the .bin files and
vectors.json next to this script. The encoders here are deliberately written straight from
docs/SPEC.md (sections 4 and 10) with `struct`, independently of the hub's protocol module, so
the hub tests check the hub against the spec rather than against itself.
"""
import json
import math
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kfv1_header(msg_type: int, flags: int = 0) -> bytes:
    return struct.pack('<4sBBH', b'KFV1', msg_type, 1, flags)


def q(v: float) -> int:
    """Round half up, as every implementation must: floor(v + 0.5)."""
    return math.floor(v + 0.5)


def frame_packet(v: dict) -> bytes:
    head = struct.pack(
        '<4sBBHQIqIIHHBBHHH4h',
        b'KFV1', 0x10, 1, v['flags'],
        int(v['device_id'], 16), v['frame_seq'], v['capture_ts_ns'],
        v['exposure_ns'], v['rolling_skew_ns'], v['image_w'], v['image_h'],
        v['layout_id'], 0, len(v['keypoints']), v['infer_time_100us'], v['person_score_q'],
        *v['bbox'])
    body = b''
    for x, y, c in v['keypoints']:
        xq = max(-32768, min(32767, q(x * 8)))
        yq = max(-32768, min(32767, q(y * 8)))
        cq = max(0, min(255, q(max(0.0, min(1.0, c)) * 255)))
        body += struct.pack('<hhB', xq, yq, cq)
    return head + body


def json_packet(msg_type: int, obj: dict) -> bytes:
    return kfv1_header(msg_type) + json.dumps(obj, separators=(',', ':'), sort_keys=True).encode()


def kfll_str16(s: str) -> bytes:
    b = s.encode()
    return struct.pack('<H', len(b)) + b


def kfll_str8(s: str) -> bytes:
    b = s.encode()
    return struct.pack('<B', len(b)) + b


def kfll_static(v: dict) -> bytes:
    rest = struct.pack('<B', v['role']) + struct.pack('<H', len(v['bones']))
    for name, parent in v['bones']:
        rest += kfll_str8(name) + struct.pack('<h', parent)
    rest += struct.pack('<H', len(v['curves']))
    for c in v['curves']:
        rest += kfll_str8(c)
    static_id = zlib.crc32(rest) & 0xFFFFFFFF
    v['static_id'] = static_id
    return struct.pack('<4sBBH', b'KFLL', 1, 1, 0) + kfll_str16(v['subject']) + struct.pack('<I', static_id) + rest


def kfll_frame(v: dict) -> bytes:
    out = struct.pack('<4sBBH', b'KFLL', 2, 1, 0) + kfll_str16(v['subject'])
    out += struct.pack('<IId', v['static_id'], v['frame_seq'], v['timestamp_s'])
    out += struct.pack('<H', len(v['transforms']))
    for t in v['transforms']:
        out += struct.pack('<7f', *t)
    out += struct.pack('<H', len(v['curves']))
    for c in v['curves']:
        out += struct.pack('<f', c)
    return out


def main() -> None:
    vectors = {}

    frame = {
        'flags': 0b011, 'device_id': '9f3c2a1b7d4e5f60', 'frame_seq': 4242,
        'capture_ts_ns': 123456789012345, 'exposure_ns': 4000000, 'rolling_skew_ns': 16500000,
        'image_w': 1280, 'image_h': 720, 'layout_id': 1, 'infer_time_100us': 94,
        'person_score_q': 873, 'bbox': [410, 35, 905, 702],
        # x, y, conf. Values chosen to exercise rounding, negatives, clamping and conf > 1.
        'keypoints': [[640.125, 360.5, 0.9], [-12.3, 700.0625, 0.31], [1279.875, 0.0, 1.7],
                      [5000.0, -5000.0, 0.0], [100.06, 200.94, 0.5]],
    }
    data = frame_packet(frame)
    (HERE / 'kfv1_frame.bin').write_bytes(data)
    frame['decoded_keypoints'] = [
        [max(-32768, min(32767, q(x * 8))) / 8, max(-32768, min(32767, q(y * 8))) / 8,
         max(0, min(255, q(max(0.0, min(1.0, c)) * 255))) / 255]
        for x, y, c in frame['keypoints']]
    vectors['kfv1_frame'] = {'file': 'kfv1_frame.bin', 'size': len(data), 'fields': frame}

    # flags bit3 TS_CONVERTED (timestamp source UNKNOWN, converted to elapsedRealtime) with PERSON,
    # without TS_REALTIME (SPEC 2.2, 4.2)
    conv = {
        'flags': 0b1001, 'device_id': '00000000000000c3', 'frame_seq': 4294967295,
        'capture_ts_ns': 7012345678901234, 'exposure_ns': 8333333, 'rolling_skew_ns': 9999999,
        'image_w': 1920, 'image_h': 1080, 'layout_id': 2, 'infer_time_100us': 65535,
        'person_score_q': 1000, 'bbox': [-5, 0, 1919, 1079],
        'keypoints': [[0.0625, 1079.9375, 1.0], [960.0, 540.0, 0.0039]],
    }
    data = frame_packet(conv)
    (HERE / 'kfv1_frame_converted.bin').write_bytes(data)
    conv['decoded_keypoints'] = [
        [max(-32768, min(32767, q(x * 8))) / 8, max(-32768, min(32767, q(y * 8))) / 8,
         max(0, min(255, q(max(0.0, min(1.0, c)) * 255))) / 255]
        for x, y, c in conv['keypoints']]
    vectors['kfv1_frame_converted'] = {'file': 'kfv1_frame_converted.bin', 'size': len(data), 'fields': conv}

    ping = {'seq': 77, 't_hub_send_ns': 987654321098765}
    data = kfv1_header(0x20) + struct.pack('<Iq', ping['seq'], ping['t_hub_send_ns'])
    (HERE / 'kfv1_sync_ping.bin').write_bytes(data)
    vectors['kfv1_sync_ping'] = {'file': 'kfv1_sync_ping.bin', 'size': len(data), 'fields': ping}

    pong = {'device_id': '9f3c2a1b7d4e5f60', 'seq': 77, 't_hub_send_ns': 987654321098765,
            't_phone_recv_ns': 123456789000000, 't_phone_send_ns': 123456789000250}
    data = kfv1_header(0x21) + struct.pack('<QIqqq', int(pong['device_id'], 16), pong['seq'],
                                           pong['t_hub_send_ns'], pong['t_phone_recv_ns'],
                                           pong['t_phone_send_ns'])
    (HERE / 'kfv1_sync_pong.bin').write_bytes(data)
    vectors['kfv1_sync_pong'] = {'file': 'kfv1_sync_pong.bin', 'size': len(data), 'fields': pong}

    hello = {'device_id': '9f3c2a1b7d4e5f60', 'name': 'Phone A', 'state': 'idle',
             'camera': {'width': 1280, 'height': 720, 'fps': 60, 'timestamp_source': 'REALTIME'},
             'model': {'id': 'rtmw-m-256', 'layout_id': 1, 'backend': 'qnn-htp', 'loaded': True}}
    data = json_packet(0x01, hello)
    (HERE / 'kfv1_hello.bin').write_bytes(data)
    vectors['kfv1_hello'] = {'file': 'kfv1_hello.bin', 'size': len(data), 'fields': hello}

    static = {'subject': 'KiFive', 'role': 0,
              'bones': [['root', -1], ['pelvis', 0], ['spine_01', 1]],
              'curves': ['JawOpen', 'kf_contact_l']}
    data = kfll_static(static)
    (HERE / 'kfll_static.bin').write_bytes(data)
    vectors['kfll_static'] = {'file': 'kfll_static.bin', 'size': len(data), 'fields': static}

    s = math.sqrt(0.5)
    frame_ll = {'subject': 'KiFive', 'static_id': static['static_id'], 'frame_seq': 9001,
                'timestamp_s': 1234.5678125,
                'transforms': [[0, 0, 0, 0, 0, 0, 1],
                               [12.5, -3.25, 95.0, 0, 0, s, s],
                               [0, 0, 5.0, 0.5, -0.5, 0.5, 0.5]],
                'curves': [0.25, 1.0]}
    data = kfll_frame(frame_ll)
    (HERE / 'kfll_frame.bin').write_bytes(data)
    vectors['kfll_frame'] = {'file': 'kfll_frame.bin', 'size': len(data), 'fields': frame_ll}

    face_static = {'subject': 'KiFive_Face', 'role': 1, 'bones': [], 'curves': ['JawOpen', 'EyeBlinkLeft']}
    data = kfll_static(face_static)
    (HERE / 'kfll_static_basic.bin').write_bytes(data)
    vectors['kfll_static_basic'] = {'file': 'kfll_static_basic.bin', 'size': len(data), 'fields': face_static}

    (HERE / 'vectors.json').write_text(json.dumps(vectors, indent=2) + '\n')
    for k, v in vectors.items():
        print(f"{k:20s} {v['size']:5d} bytes")


if __name__ == '__main__':
    main()
