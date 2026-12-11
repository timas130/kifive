#!/usr/bin/env python3
"""Generate the hub -> Unreal cross-implementation fixture used by Tests/test_hub_fixture.cpp.

Uses the hub's own KFLL encoder (kifive_hub.outputs.livelink) and forward kinematics
(kifive_hub.skeleton.fk) - not a re-implementation - so the C++ tests check the plugin against
reference numbers produced by the Python hub (docs/SPEC.md section 13).

Run with the hub's venv from the repository root:
    hub/.venv/bin/python unreal/KiFiveLiveLink/Tests/tools/make_hub_fixture.py

Writes unreal/KiFiveLiveLink/Tests/fixtures/:
    hub_static.bin, hub_static_face.bin, hub_frame_<k>.bin, hub_face_frame_<k>.bin
    hub_fixture.json  (expected decoded fields + the hub's global poses converted to Unreal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "fixtures"
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "hub"))

from kifive_hub import skeleton as sk  # noqa: E402
from kifive_hub.outputs import livelink as ll  # noqa: E402


def random_quat_wxyz(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.radians(rng.uniform(-max_deg, max_deg))
    return np.concatenate(([np.cos(ang / 2)], np.sin(ang / 2) * axis))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261211)
    static, static_id = ll.encode_static("KiFive", ll.ROLE_ANIMATION, sk.BONES, sk.PARENTS, sk.CURVE_NAMES)
    face_static, face_id = ll.encode_static("KiFive_Face", ll.ROLE_BASIC, (), (), sk.FACE_CURVE_NAMES)
    (OUT / "hub_static.bin").write_bytes(static)
    (OUT / "hub_static_face.bin").write_bytes(face_static)

    rest = sk.rest_local_offsets()
    frames = []
    for k in range(4):
        local_rot = np.array([random_quat_wxyz(rng, 0.0 if i == 0 else 70.0) for i in range(sk.NUM_BONES)])
        # np.sin/np.cos and the BLAS dot product of np.linalg.norm differ in the last bit between CPUs
        # (numpy's AVX-512 SVML loops vs libm, OpenBLAS kernels). Round to float32 (the wire precision)
        # and renormalise with elementwise arithmetic only, so that everything below - and
        # hub_fixture.json, which CI regenerates and compares byte for byte - is the same everywhere.
        local_rot = local_rot.astype(np.float32).astype(np.float64)
        local_rot /= np.sqrt(np.sum(local_rot * local_rot, axis=-1, keepdims=True))
        local_pos = rest.copy()
        local_pos[sk.BONE_INDEX["pelvis"]] = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.7, 1.0)]
        g_rot, g_pos = sk.fk(local_rot, local_pos)
        transforms = np.concatenate((ll.w_to_u_positions(local_pos), ll.w_to_u_quats(local_rot)), axis=-1)
        curves = rng.uniform(0.0, 1.0, size=len(sk.CURVE_NAMES))
        ts = 1000.0 + k / 60.0
        frame = ll.encode_frame("KiFive", static_id, 100 + k, ts, transforms, curves)
        (OUT / f"hub_frame_{k}.bin").write_bytes(frame)
        face_curves = curves[: len(sk.FACE_CURVE_NAMES)]
        face = ll.encode_frame("KiFive_Face", face_id, 100 + k, ts, np.zeros((0, 7)), face_curves)
        (OUT / f"hub_face_frame_{k}.bin").write_bytes(face)
        frames.append({
            "file": f"hub_frame_{k}.bin",
            "face_file": f"hub_face_frame_{k}.bin",
            "frame_seq": 100 + k,
            "timestamp_s": ts,
            "curves": [float(c) for c in curves],
            # Hub globals (world frame) converted with SPEC 2.1 to Unreal: cm, quaternion x y z w.
            "global_pos_ue": ll.w_to_u_positions(g_pos).tolist(),
            "global_rot_ue_xyzw": ll.w_to_u_quats(g_rot).tolist(),
        })

    fixture = {
        "generator": "unreal/KiFiveLiveLink/Tests/tools/make_hub_fixture.py (kifive_hub encoder + fk)",
        "static": {"file": "hub_static.bin", "subject": "KiFive", "static_id": static_id,
                   "bones": list(sk.BONES), "parents": list(sk.PARENTS), "curves": list(sk.CURVE_NAMES),
                   "rest_local_ue": ll.w_to_u_positions(rest).tolist()},
        "face_static": {"file": "hub_static_face.bin", "subject": "KiFive_Face", "static_id": face_id,
                        "curves": list(sk.FACE_CURVE_NAMES)},
        "frames": frames,
    }
    (OUT / "hub_fixture.json").write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {OUT} ({len(frames)} frames, static {len(static)} B, frame {len(frame)} B)")


if __name__ == "__main__":
    main()
