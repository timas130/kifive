#!/usr/bin/env python3
"""Generate the golden fixtures of the phone's 2D pipeline: ``protocol/testvectors/pose2d/``.

The Android unit tests (``android/core``) load these files and must reproduce every
intermediate result of :mod:`kifive_hub.pose2d` (SPEC 4.7): YUV sampling through the crop
affine, BT.601 conversion, normalisation, SimCC decoding, inverse mapping, detector letterbox,
detection selection and the keypoint tracker box. See ``protocol/testvectors/pose2d/README.md``
for the file formats and tolerances.

Usage (from the repository root)::

    KIFIVE_MODEL_CACHE=/path/to/zips python hub/tools/make_pose2d_fixtures.py [--out DIR]

The RTMW-m and detector zips are taken from the model cache (``KIFIVE_MODEL_CACHE`` /
``--cache-dir``) or downloaded. The person image is ``output_onnxruntime.jpg`` from the
RTMW-m zip. Output is deterministic: running the script twice (same ONNX Runtime / OpenCV
build) gives byte-identical files; ``hub/tests/test_pose2d.py`` checks that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HUB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = HUB_DIR.parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from kifive_hub import models, pose2d  # noqa: E402

MODEL_ID = "rtmw-m-256"
SOURCE_MEMBER = "output_onnxruntime.jpg"
FRAME_W, FRAME_H = 320, 240
UPRIGHT_DEG = 90.0  # the person's head points to image -x (back camera, portrait phone)
FRAME_BACKGROUND = 160.0  # grey bars around the scaled person image

#: Files written by this script (README.md is maintained by hand).
OUTPUT_FILES = (
    "pose2d.json",
    "frame_320x240.i420",
    "frame_320x240.nv21",
    "input_rtmw_192x256.f32",
    "simcc_x.f32",
    "simcc_y.f32",
)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def flist(a) -> list:
    """numpy -> nested lists of Python floats (exact float64 values)."""
    return np.asarray(a, dtype=np.float64).tolist()


def box_json(b: pose2d.PersonBox) -> dict:
    return {"center": flist(b.center), "size": flist(b.size), "upright_deg": b.upright_deg,
            "score": float(b.score), "source": b.source, "bounds": flist(b.bounds())}


def make_frame(src_bgr: np.ndarray) -> np.ndarray:
    """320x240 BGR frame showing the source image rotated 90 deg counter-clockwise (head to
    the left), scaled to fit and centred on a grey background. Uses the module's own
    deterministic float64 sampler (no OpenCV resize), rounded half up to uint8."""
    sh, sw = src_bgr.shape[:2]
    # rotated (CCW) source is sh x sw (w x h); scale it into the frame
    k = min(FRAME_W / sh, FRAME_H / sw)
    oy = (FRAME_H - sw * k) / 2.0
    ox = (FRAME_W - sh * k) / 2.0
    # frame (fx, fy) -> rotated (xr, yr) = ((fx - ox)/k, (fy - oy)/k)
    # cv2.ROTATE_90_COUNTERCLOCKWISE: rotated(xr, yr) = src(sw - 1 - yr, xr)
    inv = np.array([[0.0, -1.0 / k, sw - 1 + oy / k],
                    [1.0 / k, 0.0, -ox / k]], dtype=np.float64)
    t = pose2d.sample_bgr_affine(src_bgr, inv, FRAME_W, FRAME_H, (0.0, 0.0, 0.0),
                                 (1.0, 1.0, 1.0), to_rgb=False, border=FRAME_BACKGROUND)
    return np.clip(np.floor(t.transpose(1, 2, 0).astype(np.float64) + 0.5), 0, 255).astype(np.uint8)


def spot_values(t: np.ndarray, positions: list[tuple[int, int]]) -> list[list[float]]:
    """[[u, v, c0, c1, c2], ...] from a (3, H, W) tensor."""
    return [[u, v] + [float(t[c, v, u]) for c in range(3)] for u, v in positions]


def generate(model_dir: Path, rtmw_zip: Path) -> dict[str, bytes]:
    """Compute all fixture files; returns {file name: bytes}."""
    meta = models.load_meta(model_dir)
    p = pose2d.TopDownPose2D(model_dir, intra_op_num_threads=1)
    files: dict[str, bytes] = {}

    jpeg = models.read_zip_member(rtmw_zip, SOURCE_MEMBER)
    src = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    frame_bgr = make_frame(src)
    y, u, v = pose2d.bgr_to_i420(frame_bgr)
    files["frame_320x240.i420"] = pose2d.i420_bytes(y, u, v)
    files["frame_320x240.nv21"] = pose2d.nv21_bytes(y, u, v)
    yuv = pose2d._YuvSource(y, u, v)

    # ---- detector -------------------------------------------------------------------------
    theta_q = pose2d.quantize_upright(UPRIGHT_DEG)
    det_x, lb_inv, lb_s = p.detector_input(yuv, UPRIGHT_DEG)
    uw, uh = (FRAME_W, FRAME_H) if theta_q in (0, 180) else (FRAME_H, FRAME_W)
    content_w, content_h = int(np.floor(uw * lb_s + 0.5)), int(np.floor(uh * lb_s + 0.5))
    us = sorted({0, 1, 57, 150, 233, content_w - 2, content_w - 1, content_w, content_w + 1,
                 p.det_w - 1})
    vs = sorted({0, 1, 90, 207, 300, content_h - 2, content_h - 1, p.det_h - 1})
    lb_samples = spot_values(det_x, [(uu, vv) for vv in vs for uu in us])
    dets, labels = p.run_detector_tensor(det_x)
    cands = pose2d.decode_detections(dets, labels, lb_inv, UPRIGHT_DEG, p.det_thr, p.det_label)
    chosen = pose2d.select_detection(cands, None)
    if chosen is None:
        raise SystemExit("detector found no person in the fixture frame")
    box = cands[chosen]

    # ---- pose crop + model + decode -------------------------------------------------------
    x, center, scale, warp, inv = p.crop(yuv, box, UPRIGHT_DEG)
    x32 = np.ascontiguousarray(x, dtype="<f4")
    files["input_rtmw_192x256.f32"] = x32.tobytes()
    sx, sy = p.run_pose_tensor(x32)
    sx = np.ascontiguousarray(sx, dtype="<f4")
    sy = np.ascontiguousarray(sy, dtype="<f4")
    files["simcc_x.f32"] = sx.tobytes()
    files["simcc_y.f32"] = sy.tobytes()
    locs, conf = pose2d.decode_simcc(sx, sy, p.split_ratio, refine=True)
    pts = pose2d.apply_affine(inv, locs)
    kpts = np.zeros((locs.shape[0], 3), dtype=np.float64)
    valid = conf > 0
    kpts[valid, :2] = pts[valid]
    kpts[valid, 2] = conf[valid]
    locs_plain, _ = pose2d.decode_simcc(sx, sy, p.split_ratio, refine=False)
    # same keypoints the pipeline returns (float32), as a cross-check of this script
    pipe_kpts, _ = p.estimate(yuv, box, UPRIGHT_DEG)
    assert np.allclose(pipe_kpts, kpts.astype(np.float32), atol=1e-3)

    crop_spots = [(0, 0), (1, 0), (95, 0), (191, 0), (0, 127), (96, 128), (191, 128),
                  (17, 201), (150, 33), (0, 255), (95, 255), (191, 255)]

    # ---- tracker box for the next frame ---------------------------------------------------
    tracked = p.tracked_box(kpts.astype(np.float32), UPRIGHT_DEG)
    body = kpts[:pose2d.TRACK_KPT_COUNT]
    n_valid = int((body[:, 2] >= p.track_conf).sum())

    # ---- detection selection with a previous box (synthetic letterbox detections) ----------
    sel_dets = np.array([[40.0, 60.0, 250.0, 400.0, 0.62],    # 0: person
                         [30.0, 20.0, 300.0, 410.0, 0.97],    # 1: not a person (label 1)
                         [190.0, 40.0, 400.0, 380.0, 0.80],   # 2: person, best raw score, far from prev
                         [45.0, 70.0, 245.0, 395.0, 0.29],    # 3: below threshold
                         [50.0, 65.0, 255.0, 405.0, 0.55]],   # 4: person
                        dtype=np.float32)
    sel_labels = np.array([0, 1, 0, 0, 0], dtype=np.int64)
    sel_cands_idx = [i for i in range(len(sel_dets))
                     if sel_labels[i] == 0 and sel_dets[i, 4] >= p.det_thr]
    sel_cands = pose2d.decode_detections(sel_dets, sel_labels, lb_inv, UPRIGHT_DEG, p.det_thr,
                                         p.det_label)
    prev_box = pose2d.decode_detections(np.array([[48.0, 66.0, 252.0, 402.0, 1.0]], np.float32),
                                        np.array([0]), lb_inv, UPRIGHT_DEG)[0].bounds()
    selection_cases = []
    for prev in (None, prev_box):
        i = pose2d.select_detection(sel_cands, prev)
        selection_cases.append({
            "prev_bounds": None if prev is None else flist(prev),
            "expected_index": sel_cands_idx[i],
            "expected_box": box_json(sel_cands[i]),
            "values": [float(c.score if prev is None else
                             c.score * (0.5 + 0.5 * pose2d.iou(c.bounds(), prev))) for c in sel_cands],
        })

    # ---- warp matrix cases ------------------------------------------------------------------
    warp_cases = []
    for c, s, rot, ow, oh in (((160.0, 120.0), (200.0, 266.6666666666667), 0.0, 192, 256),
                              ((150.5, 99.25), (240.0, 320.0), 90.0, 192, 256),
                              ((150.5, 99.25), (240.0, 320.0), -90.0, 192, 256),
                              ((10.0, 300.0), (120.0, 160.0), 180.0, 192, 256),
                              ((640.0, 360.0), (300.0, 400.0), 30.0, 192, 256),
                              ((640.0, 360.0), (288.0, 384.0), -37.5, 288, 384),
                              ((321.7, 99.1), (90.0, 120.0), 123.4, 192, 256)):
        warp_cases.append({"center": list(c), "scale": list(s), "rot_deg": rot, "out_w": ow,
                           "out_h": oh, "warp": flist(pose2d.warp_matrix(c, s, rot, ow, oh)),
                           "inv_warp": flist(pose2d.warp_matrix(c, s, rot, ow, oh, inv=True))})

    # ---- continuous-angle crop (30 deg) of the same frame: spot values only ------------------
    box30 = pose2d.PersonBox(center=box.center.copy(), size=box.size.copy(), upright_deg=30.0,
                             score=box.score, source="detector")
    x30, c30, s30, w30, i30 = p.crop(yuv, box30, 30.0)
    spots30 = [(0, 0), (191, 0), (0, 255), (191, 255), (96, 128), (20, 40), (170, 30),
               (60, 200), (130, 240), (5, 128), (186, 128), (96, 3), (96, 252), (33, 77),
               (150, 180), (101, 19)]

    doc = {
        "about": "Golden fixtures of the phone 2D pipeline (SPEC 4.7); see README.md.",
        "generator": "hub/tools/make_pose2d_fixtures.py",
        "model": {
            "id": meta["id"], "layout_id": meta["layout_id"], "num_kpts": meta["num_kpts"],
            "pose_sha256": meta["pose"]["sha256"], "det_sha256": meta["det"]["sha256"],
            "input_w": p.input_w, "input_h": p.input_h, "simcc_split_ratio": p.split_ratio,
            "mean": list(p.mean), "std": list(p.std), "color": meta["pose"]["color"],
            "bbox_padding": p.padding,
        },
        "source_image": {"zip": rtmw_zip.name, "member": SOURCE_MEMBER, "sha256": sha256(jpeg),
                         "size": [int(src.shape[1]), int(src.shape[0])]},
        "yuv_to_rgb": dict(pose2d.BT601_FULL),
        "frame": {
            "width": FRAME_W, "height": FRAME_H,
            "i420": {"file": "frame_320x240.i420", "sha256": sha256(files["frame_320x240.i420"])},
            "nv21": {"file": "frame_320x240.nv21", "sha256": sha256(files["frame_320x240.nv21"])},
            "upright_deg": UPRIGHT_DEG,
        },
        "detector": {
            "input_w": p.det_w, "input_h": p.det_h, "pad_value": p.det_pad,
            "color": "BGR" if not p.det_rgb else "RGB",
            "theta_q": theta_q, "upright_size": [uw, uh], "letterbox_scale": lb_s,
            "letterbox_inv": flist(lb_inv), "content_size": [content_w, content_h],
            "letterbox_samples": lb_samples,
            "score_threshold": p.det_thr, "person_label": p.det_label,
            "dets": flist(dets), "labels": [int(v) for v in labels],
            "candidates": [box_json(c) for c in cands],
            "chosen_candidate": chosen,
            "chosen_box": box_json(box),
        },
        "crop": {
            "box": box_json(box), "upright_deg": UPRIGHT_DEG, "rot_deg": -UPRIGHT_DEG,
            "center": flist(center), "scale": flist(scale),
            "warp": flist(warp), "inv_warp": flist(inv),
            "input": {"file": "input_rtmw_192x256.f32", "shape": [1, 3, p.input_h, p.input_w],
                      "dtype": "float32 little-endian, NCHW, RGB normalised",
                      "sha256": sha256(files["input_rtmw_192x256.f32"])},
            "spot_values": spot_values(x32, crop_spots),
        },
        "simcc": {
            "x": {"file": "simcc_x.f32", "shape": list(sx.shape), "sha256": sha256(files["simcc_x.f32"])},
            "y": {"file": "simcc_y.f32", "shape": list(sy.shape), "sha256": sha256(files["simcc_y.f32"])},
        },
        "decoded": {
            "argmax_x": [int(i) for i in np.argmax(sx, axis=1)],
            "argmax_y": [int(i) for i in np.argmax(sy, axis=1)],
            "locs_input_no_refine": flist(locs_plain),
            "locs_input": flist(locs),
            "conf": flist(conf),
            "keypoints": flist(kpts),
        },
        "tracker": {
            "upright_deg": UPRIGHT_DEG, "kpt_indices": [0, pose2d.TRACK_KPT_COUNT - 1],
            "min_conf": p.track_conf, "min_count": p.track_min_kpts,
            "expand_per_side": p.track_expand, "valid_count": n_valid,
            "box": None if tracked is None else box_json(tracked),
        },
        "selection": {
            "theta_q": theta_q, "letterbox_inv": flist(lb_inv),
            "dets": flist(sel_dets), "labels": [int(v) for v in sel_labels],
            "cases": selection_cases,
        },
        "warp_cases": warp_cases,
        "rotated_crop_30": {
            "box": box_json(box30), "upright_deg": 30.0, "rot_deg": -30.0,
            "center": flist(c30), "scale": flist(s30), "warp": flist(w30), "inv_warp": flist(i30),
            "spot_values": spot_values(x30, spots30),
        },
    }
    files["pose2d.json"] = (json.dumps(doc, indent=1) + "\n").encode()
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_DIR / "protocol" / "testvectors" / "pose2d")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="hub data dir to fetch the model into (default: a temporary dir)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="model zip cache (default: $KIFIVE_MODEL_CACHE or <data-dir>/model-cache)")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="kifive-fixtures-") as tmp:
        data_dir = args.data_dir or Path(tmp)
        model_dir = models.fetch(MODEL_ID, data_dir, cache_dir=args.cache_dir)
        rtmw_zip = models.resolve_cache_dir(data_dir, args.cache_dir) / models.CATALOG[MODEL_ID].zip_name
        files = generate(model_dir, rtmw_zip)
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in OUTPUT_FILES:
        (args.out / name).write_bytes(files[name])
        total += len(files[name])
        print(f"wrote {args.out / name} ({len(files[name])} bytes)")
    print(f"total {total} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
