"""Tests for kifive_hub.quantize (a16w8 QDQ variants for the phone NPU) and the variant
support in kifive_hub.models.

* Pure tests (augmentation, crops, planning, splits, upright detection, metrics, store
  ordering) and a tiny synthetic model pair (pose model with an RTMW-like channel-attention
  branch + constant detector) run everywhere in a few seconds.
* Real-model tests need the mmpose zips in ``$KIFIVE_MODEL_CACHE`` (or
  ``KIFIVE_TEST_DOWNLOAD=1``) and quantize RTMW-m (about 20 s each).
* HTP tests need the ``onnxruntime-qnn`` wheel (QNN HTP backend for x86_64; compile for
  v68/v73 and run the host emulation) and are skipped without it.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kifive_hub import models, pose2d
from kifive_hub import quantize as q

MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
META_KEYS = ["id", "name", "layout_id", "num_kpts", "pose", "det", "precision", "base_id",
             "quant_eval"]
EVAL_KEYS = {"split", "runtime", "crops", "keypoints", "invalid_mismatch", "median_px", "p95_px",
             "max_px", "conf_threshold", "keypoints_conf", "median_px_conf", "p95_px_conf",
             "within_1px_conf", "conf_abs_diff_median", "conf_abs_diff_p95", "simcc_sqnr_db"}


# ------------------------------------------------------------------------------------------
# tiny synthetic models
# ------------------------------------------------------------------------------------------

TINY_W, TINY_H, TINY_K = 12, 16, 4
ATT_WEIGHT = "att.fc.weight"


def _tiny_pose_model() -> onnx.ModelProto:
    """input [1,3,16,12] -> Conv+Relu -> channel attention (GAP -> 1x1 Conv -> Sigmoid -> Mul,
    as in RTMW's CSPNeXt blocks; channel 0 has tiny weights and a large bias, so its int32 bias
    overflows with asymmetric uint8 weights) -> flatten -> MatMuls -> simcc_x [1,4,24],
    simcc_y [1,4,32] (+0.5 so that confidences are > 0.3)."""
    rng = np.random.default_rng(7)
    c = TINY_K
    w1 = (rng.standard_normal((c, 3, 3, 3)) * 0.3).astype(np.float32)
    b1 = (rng.standard_normal(c) * 0.1).astype(np.float32)
    wa = (rng.standard_normal((c, c, 1, 1)) * 0.5).astype(np.float32)
    wa[0] = 1e-6 * np.sign(wa[0]) + 1e-7
    ba = np.array([2.0, 0.1, -0.2, 0.3], np.float32)
    n = TINY_W * TINY_H
    wx = (rng.standard_normal((n, 2 * TINY_W)) * 0.05).astype(np.float32)
    wy = (rng.standard_normal((n, 2 * TINY_H)) * 0.05).astype(np.float32)
    inits = [numpy_helper.from_array(a, name) for a, name in (
        (w1, "conv1.weight"), (b1, "conv1.bias"), (wa, ATT_WEIGHT), (ba, "att.fc.bias"),
        (np.array([1, c, n], np.int64), "flat_shape"), (wx, "wx"), (wy, "wy"),
        (np.array(0.5, np.float32), "offset"))]
    nodes = [
        helper.make_node("Conv", ["input", "conv1.weight", "conv1.bias"], ["c1"], pads=[1, 1, 1, 1],
                         name="conv1"),
        helper.make_node("Relu", ["c1"], ["h"], name="relu1"),
        helper.make_node("GlobalAveragePool", ["h"], ["gap"], name="gap"),
        helper.make_node("Conv", ["gap", ATT_WEIGHT, "att.fc.bias"], ["att"], name="att_fc"),
        helper.make_node("Sigmoid", ["att"], ["att_s"], name="att_sig"),
        helper.make_node("Mul", ["h", "att_s"], ["h2"], name="att_mul"),
        helper.make_node("Reshape", ["h2", "flat_shape"], ["flat"], name="flatten"),
        helper.make_node("MatMul", ["flat", "wx"], ["mx"], name="mm_x"),
        helper.make_node("MatMul", ["flat", "wy"], ["my"], name="mm_y"),
        helper.make_node("Add", ["mx", "offset"], ["simcc_x"], name="add_x"),
        helper.make_node("Add", ["my", "offset"], ["simcc_y"], name="add_y"),
    ]
    g = helper.make_graph(
        nodes, "tiny_pose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, TINY_H, TINY_W])],
        [helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, [1, c, 2 * TINY_W]),
         helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, [1, c, 2 * TINY_H])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _tiny_det_model(box=(52.0, 39.0, 364.0, 273.0), score=0.9) -> onnx.ModelProto:
    """input [1,3,416,416] -> one constant detection (dets [1,1,5], labels [1,1] = 0).
    The outputs depend on the input (x 0) so that no graph output is a bare constant."""
    dets = np.array([[[*box, score]]], np.float32)
    inits = [numpy_helper.from_array(dets, "dets_c"),
             numpy_helper.from_array(np.zeros((1, 1), np.float32), "lab_c"),
             numpy_helper.from_array(np.array(0.0, np.float32), "zero")]
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Add", ["dets_c", "z"], ["dets"]),
        helper.make_node("Add", ["lab_c", "z"], ["lab_f"]),
        helper.make_node("Cast", ["lab_f"], ["labels"], to=TensorProto.INT64),
    ]
    g = helper.make_graph(
        nodes, "tiny_det",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 416, 416])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, 1, 5]),
         helper.make_tensor_value_info("labels", TensorProto.INT64, [1, 1])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


TINY_SPEC = models.ModelSpec(id="tiny-pose", name="Tiny pose", url="http://localhost/tiny.zip",
                             layout_id=0, input_w=TINY_W, input_h=TINY_H, num_kpts=TINY_K)
TINY_DET = models.ModelSpec(id="tiny-det", name="Tiny det", url="http://localhost/det.zip",
                            layout_id=0, input_w=416, input_h=416, kind="det",
                            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), color="BGR",
                            det_type="yolox_end2end")


def _make_tiny_base(data: Path, model_id: str = "tiny-pose", score: float = 0.9) -> Path:
    d = models.model_dir(data, model_id)
    d.mkdir(parents=True)
    onnx.save(_tiny_pose_model(), str(d / "pose.onnx"))
    onnx.save(_tiny_det_model(score=score), str(d / "det.onnx"))
    spec = models.ModelSpec(**{**TINY_SPEC.__dict__, "id": model_id})
    (d / "meta.json").write_text(json.dumps(models.build_meta(spec, TINY_DET, d / "pose.onnx",
                                                              d / "det.onnx")))
    return d


def _write_images(folder: Path, n: int, seed: int = 0, size=(320, 240)) -> list[Path]:
    """Synthetic photos (gradients, shapes, texture) as JPEGs."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    w, h = size
    for i in range(n):
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.stack([(xx * 255 / w), (yy * 255 / h), np.full((h, w), 40.0 * i % 255)], -1)
        img = img.astype(np.uint8)
        for _ in range(6):
            c = tuple(int(v) for v in rng.integers(0, 256, 3))
            p1 = tuple(int(v) for v in rng.integers(0, [w, h]))
            p2 = tuple(int(v) for v in rng.integers(0, [w, h]))
            cv2.rectangle(img, p1, p2, c, -1)
            cv2.circle(img, p2, int(rng.integers(5, 40)), c[::-1], -1)
        p = folder / f"frame_{i:03d}.jpg"
        cv2.imwrite(str(p), img)
        out.append(p)
    return out


def _sig(path: Path) -> dict:
    m = onnx.load(str(path), load_external_data=False)
    inits = {t.name for t in m.graph.initializer}

    def one(vi):
        return (vi.type.tensor_type.elem_type,
                [d.dim_value if d.HasField("dim_value") else d.dim_param
                 for d in vi.type.tensor_type.shape.dim])

    return {"in": {v.name: one(v) for v in m.graph.input if v.name not in inits},
            "out": {v.name: one(v) for v in m.graph.output}}


@pytest.fixture()
def tiny_data(tmp_path):
    data = tmp_path / "data"
    _make_tiny_base(data)
    return data


# ------------------------------------------------------------------------------------------
# ids and store
# ------------------------------------------------------------------------------------------


def test_variant_ids():
    assert models.variant_id("rtmw-m-256") == "rtmw-m-256-a16w8"
    assert models.split_variant_id("rtmw-m-256-a16w8") == ("rtmw-m-256", "a16w8")
    assert models.split_variant_id("rtmw-m-256") == ("rtmw-m-256", "fp32")
    assert models.split_variant_id("-a16w8") == ("-a16w8", "fp32")
    assert models.PRECISIONS == ("fp32", "a16w8")
    with pytest.raises(ValueError):
        models.variant_id("rtmw-m-256", "int4")
    with pytest.raises(ValueError):
        models.variant_id("../x")


def _fake_model(root: Path, mid: str, **extra) -> dict:
    d = root / "models" / mid
    d.mkdir(parents=True)
    (d / "pose.onnx").write_bytes(b"p" * 10)
    (d / "det.onnx").write_bytes(b"d" * 5)
    meta = {"id": mid, "name": mid, "layout_id": 1, "num_kpts": 133,
            "pose": {"file": "pose.onnx", "size": 10, "input_w": 192, "input_h": 256},
            "det": {"file": "det.onnx", "size": 5}, **extra}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


def test_list_local_orders_variants_after_their_base(tmp_path):
    _fake_model(tmp_path, "zzz-other")
    _fake_model(tmp_path, "zzz-other-a16w8", precision="a16w8", base_id="zzz-other")
    _fake_model(tmp_path, "rtmw-l-256-a16w8", precision="a16w8", base_id="rtmw-l-256")
    _fake_model(tmp_path, "rtmw-m-256-a16w8", precision="a16w8", base_id="rtmw-m-256",
                quant_eval={"median_px": 0.25, "p95_px": 1.2})
    _fake_model(tmp_path, "rtmw-m-256")
    _fake_model(tmp_path, "aaa-custom")
    ids = [m["id"] for m in models.list_local(tmp_path)]
    assert ids == ["rtmw-m-256", "rtmw-m-256-a16w8", "rtmw-l-256-a16w8", "aaa-custom",
                   "zzz-other", "zzz-other-a16w8"]
    assert [m["id"] for m in models.index_json(tmp_path)["models"]] == ids
    assert models.model_file(tmp_path, "rtmw-m-256-a16w8", "pose.onnx") is not None

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert models.cli_main(["--data-dir", str(tmp_path), "list"]) == 0
    lines = buf.getvalue().splitlines()
    line = [ln for ln in lines if ln.strip().startswith("rtmw-m-256-a16w8")][0]
    assert "a16w8 of rtmw-m-256" in line and "median 0.25 px" in line
    assert "(not in catalogue)" in [ln for ln in lines if "aaa-custom" in ln][0]


def test_cli_fetch_variant_id_hints_quantize(tmp_path, capsys):
    assert models.cli_main(["--data-dir", str(tmp_path), "fetch", "rtmw-m-256-a16w8"]) == 2
    err = capsys.readouterr().err
    assert "kifive-hub models quantize rtmw-m-256" in err


# ------------------------------------------------------------------------------------------
# augmentation, crops, planning
# ------------------------------------------------------------------------------------------


def _meta(w=192, h=256):
    return {"pose": {"input_w": w, "input_h": h, "mean": list(MEAN), "std": list(STD),
                     "color": "RGB", "bbox_padding": 1.25}}


def _textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8), (w, h),
                     interpolation=cv2.INTER_CUBIC)
    return img


@pytest.mark.parametrize("theta", [0.0, 90.0, 270.0, 37.0])
def test_exact_crop_equals_phone_crop(theta):
    """crop_tensor(params=None) == pose2d's crop on the full image (region sampling exact)."""
    img = _textured(900, 1200)
    box = pose2d.PersonBox(center=np.array([610.3, 455.7]), size=np.array([180.0, 400.0]),
                           upright_deg=theta)
    meta = _meta()
    got = q.crop_tensor(img, box, theta, None, meta)
    c, s = pose2d.center_scale(box.center, box.size, 1.25, 192, 256)
    inv = pose2d.warp_matrix(c, s, -theta, 192, 256, inv=True)
    ref = pose2d.sample_bgr_affine(img, inv, 192, 256, MEAN, STD, True, border=0.0)
    assert got.shape == (3, 256, 192) and got.dtype == np.float32
    np.testing.assert_allclose(got, ref, atol=2e-5)
    # a box partly outside the image: the out-of-image part is RGB 0 (border), like the phone
    edge = pose2d.PersonBox(center=np.array([30.0, 40.0]), size=np.array([200.0, 300.0]))
    got = q.crop_tensor(img, edge, 0.0, None, meta)
    c, s = pose2d.center_scale(edge.center, edge.size, 1.25, 192, 256)
    inv = pose2d.warp_matrix(c, s, 0.0, 192, 256, inv=True)
    np.testing.assert_allclose(got, pose2d.sample_bgr_affine(img, inv, 192, 256, MEAN, STD),
                               atol=2e-5)
    assert np.allclose(got[:, 0, 0], [(0 - m) / s_ for m, s_ in zip(MEAN, STD)])


def test_augmented_crops_deterministic_and_valid():
    img = _textured(480, 640, seed=3)
    box = pose2d.PersonBox(center=np.array([320.0, 240.0]), size=np.array([120.0, 300.0]))
    meta = _meta()
    aug = q.Augment()
    rng = np.random.default_rng(5)
    params = [q.CropParams.sample(rng, aug) for _ in range(40)]
    lo = np.array([(0 - m) / s for m, s in zip(MEAN, STD)]).reshape(3, 1, 1) - 1e-5
    hi = np.array([(255 - m) / s for m, s in zip(MEAN, STD)]).reshape(3, 1, 1) + 1e-5
    exact = q.crop_tensor(img, box, 0.0, None, meta)
    for p in params:
        assert aug.scale[0] <= p.scale <= aug.scale[1]
        assert abs(p.rotation) <= aug.rotation and abs(p.shift[0]) <= aug.shift
        assert p.blur in (0, 3, 5) and 0 <= p.noise_sigma <= aug.noise_sigma
        a = q.crop_tensor(img, box, 0.0, p, meta)
        b = q.crop_tensor(img, box, 0.0, p, meta)
        assert a.dtype == np.float32 and np.array_equal(a, b)
        assert np.all(a >= lo) and np.all(a <= hi)
        assert not np.allclose(a, exact)
    assert any(p.flip for p in params) and not all(p.flip for p in params)
    assert any(p.blur for p in params) and any(p.noise_sigma > 0 for p in params)
    # identity parameters reproduce the exact crop (up to float32 rounding)
    ident = q.crop_tensor(img, box, 0.0, q.CropParams(), meta)
    np.testing.assert_allclose(ident, exact, atol=1e-4)
    # a horizontal flip mirrors the crop
    flipped = q.crop_tensor(img, box, 0.0, q.CropParams(flip=True), meta)
    np.testing.assert_allclose(flipped, exact[:, :, ::-1], atol=1e-4)
    assert q.Augment().as_dict()["scale"] == [0.8, 1.3]


def _person(image, track=True):
    b = pose2d.PersonBox(center=np.array([100.0, 100.0]), size=np.array([50.0, 120.0]))
    return q.Person(image=image, upright_deg=0.0, det_box=b,
                    track_box=b if track else None, body_conf=0.9)


def test_plan_crops_and_split():
    persons = [_person(0), _person(0, track=False), _person(1), _person(2), _person(3),
               _person(4)]
    rng = np.random.default_rng(0)
    aug = q.Augment()
    plans = q.plan_crops([0, 1, 2], persons, 10, rng, aug)
    assert len(plans) == 10
    assert [(p.person, p.box, p.params) for p in plans[:5]] == [
        (0, "det", None), (0, "track", None), (1, "det", None), (2, "det", None),
        (2, "track", None)]
    assert all(p.params is not None for p in plans[5:])
    assert all(p.box == "det" for p in plans if p.person == 1)  # no tracker box
    # more exact crops than requested: evenly thinned, still exact
    thin = q.plan_crops(list(range(6)), persons, 4, rng, aug)
    assert len(thin) == 4 and all(p.params is None for p in thin)
    assert thin[0].person == 0 and thin[-1].person == 5
    noexact = q.plan_crops([3], persons, 3, rng, aug, exact=False)
    assert len(noexact) == 3 and all(p.params is not None and p.person == 3 for p in noexact)
    assert q.plan_crops([], persons, 5, rng, aug) == []

    cal, ev, split = q._split(persons, split_by_image=True)
    assert split == "held-out images"
    held_imgs = {persons[i].image for i in ev}
    assert len(held_imgs) == 1 and not held_imgs & {persons[i].image for i in cal}
    assert sorted(cal + ev) == list(range(6))
    cal, ev, split = q._split(persons[:2], split_by_image=True)  # one image only
    assert split == "held-out augmentations" and cal == ev == [0, 1]
    cal, ev, split = q._split(persons, split_by_image=False)  # demo images
    assert split == "held-out augmentations" and cal == ev


def _upright_person_kpts(theta: float) -> np.ndarray:
    """17 COCO keypoints of a standing person (upright frame) placed in an image whose
    upright rotation is ``theta``."""
    up = {0: (0, -80), 5: (-15, -60), 6: (15, -60), 11: (-10, 0), 12: (10, 0), 15: (-10, 80),
          16: (10, 80)}
    k = np.zeros((17, 3))
    ex, ey = pose2d.upright_axes(theta)
    center = np.array([300.0, 200.0])
    for i in range(17):
        a, b = up.get(i, (0, -40))
        k[i, :2] = center + a * ex + b * ey
        k[i, 2] = 0.9
    return k


def test_upright_score_picks_the_quarter_turn():
    for true in (0.0, 90.0, 180.0, 270.0):
        k = _upright_person_kpts(true)
        scores = {t: q.upright_score(k, t) for t in (0.0, 90.0, 180.0, 270.0)}
        assert max(scores, key=scores.get) == true
        assert scores[true] == pytest.approx(0.9, abs=1e-6)
        assert scores[(true + 180) % 360] == pytest.approx(-0.9, abs=1e-6)
    k = _upright_person_kpts(0.0)
    k[[5, 6, 11, 12, 15, 16], 2] = 0.1  # nothing confident: no cue
    assert q.upright_score(k, 0.0) == 0.0
    assert q.upright_score(np.zeros((4, 3)), 0.0) == 0.0


def test_simcc_errors_and_summary():
    k, n = 3, 40
    sx = np.full((1, k, 2 * n), -1.0, np.float32)
    sy = np.full((1, k, 2 * n), -1.0, np.float32)
    for j, (x, y) in enumerate([(10, 20), (30, 5), (50, 60)]):
        sx[0, j, x] = 1.0
        sy[0, j, y] = 1.0
    tx, ty = sx.copy(), sy.copy()
    tx[0, 0] = np.roll(sx[0, 0], 4)   # 4 bins = 2 px
    ty[0, 2] = np.roll(sy[0, 2], -6)  # 3 px
    e, ca, cb = q.simcc_keypoint_errors([sx, sy], [tx, ty], 2.0)
    np.testing.assert_allclose(e, [2.0, 0.0, 3.0])
    assert np.allclose(ca, 1.0) and np.allclose(cb, 1.0)
    s = q._summarize([e], [ca], [cb], [[sx, sy]], [[tx, ty]], 0.3)
    assert s["crops"] == 1 and s["keypoints"] == 3 and s["median_px"] == 2.0
    assert s["max_px"] == 3.0 and s["within_1px_conf"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["simcc_sqnr_db"] is not None
    # an invalid keypoint (conf <= 0) on one side is excluded and counted
    bad = tx.copy()
    bad[0, 1] = -1.0
    by = ty.copy()
    by[0, 1] = -1.0
    e, ca, cb = q.simcc_keypoint_errors([sx, sy], [bad, by], 2.0)
    assert np.isnan(e[1])
    s = q._summarize([e], [ca], [cb], [[sx, sy]], [[bad, by]], 0.3)
    assert s["keypoints"] == 2 and s["invalid_mismatch"] == 1


# ------------------------------------------------------------------------------------------
# images
# ------------------------------------------------------------------------------------------


def test_image_items_and_loading(tmp_path):
    root = tmp_path / "imgs"
    _write_images(root / "phoneA", 3)
    _write_images(root / "phoneB", 2, seed=1)
    _write_images(root / ".hidden", 2)
    (root / "notes.txt").write_text("x")
    cv2.imwrite(str(root / "big.PNG"), _textured(3000, 4000))
    items = q.image_items_from_dir(root)
    names = [i.name for i in items]
    assert names == ["big.PNG", "phoneA/frame_000.jpg", "phoneA/frame_001.jpg",
                     "phoneA/frame_002.jpg", "phoneB/frame_000.jpg", "phoneB/frame_001.jpg"]
    big = items[0].load()
    assert max(big.shape[:2]) == q.MAX_IMAGE_SIDE and big.shape[2] == 3
    assert items[1].load().shape == (240, 320, 3)
    assert len({i.fingerprint for i in items}) == len(items)
    sub = q.image_items_from_dir(root, max_images=3)
    # evenly spaced indices round(linspace(0, 5, 3)) = 0, 2, 5
    assert [i.name for i in sub] == ["big.PNG", "phoneA/frame_001.jpg", "phoneB/frame_001.jpg"]
    (root / "broken.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(q.QuantizeError):
        q.load_image(root / "broken.jpg")
    with pytest.raises(q.QuantizeError):
        q.image_items_from_dir(tmp_path / "missing")
    jpeg = cv2.imencode(".jpg", _textured(100, 80))[1].tobytes()
    assert q.load_image(jpeg).shape == (100, 80, 3)


def _demo_zip(cache: Path, spec: models.ModelSpec, jpegs: dict[str, bytes]) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / spec.zip_name
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("x/end2end.onnx", b"onnx")
        for name, data in jpegs.items():
            zf.writestr(f"x/{name}", data)
    return p


def test_demo_image_items_dedupe(tmp_path):
    a = cv2.imencode(".jpg", _textured(64, 48, 1))[1].tobytes()
    b = cv2.imencode(".jpg", _textured(64, 48, 2))[1].tobytes()
    _demo_zip(tmp_path, models.DETECTOR, {"output_onnxruntime.jpg": a, "output_pytorch.jpg": a})
    _demo_zip(tmp_path, models.CATALOG["rtmw-m-256"], {"output_onnxruntime.jpg": b})
    items = q.demo_image_items(tmp_path)
    assert [i.name for i in items] == [
        f"{models.DETECTOR.zip_name}:output_onnxruntime.jpg",
        f"{models.CATALOG['rtmw-m-256'].zip_name}:output_onnxruntime.jpg"]
    assert items[0].load().shape == (64, 48, 3)
    assert q.demo_image_items(tmp_path / "nothing") == []


# ------------------------------------------------------------------------------------------
# tiny model end to end
# ------------------------------------------------------------------------------------------


def _max_diff(a: list, b: list) -> float:
    return max(float(np.abs(u - v).max()) for x, y in zip(a, b) for u, v in zip(x, y))


def test_quantize_onnx_fixes_clipped_int32_bias(tmp_path):
    from onnxruntime.quantization import QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config

    src = tmp_path / "tiny.onnx"
    onnx.save(_tiny_pose_model(), str(src))
    calib = np.random.default_rng(0).standard_normal((16, 3, TINY_H, TINY_W)).astype(np.float32)
    fp = q._run_all(q._cpu_session(src), calib)

    # plain recipe (one pass, uint8 per-channel): the attention bias is clipped
    cfg = get_qnn_qdq_config(str(src), q._make_reader("input", calib),
                             activation_type=QuantType.QUInt16, weight_type=QuantType.QUInt8,
                             per_channel=True)
    plain = tmp_path / "tiny.plain.onnx"
    quantize(str(src), str(plain), cfg)
    assert q._clipped_bias_weights(plain, src) == [ATT_WEIGHT]
    plain_err = _max_diff(fp, q._run_all(q._cpu_session(plain), calib))

    out = tmp_path / "tiny.u8.onnx"
    info = q.quantize_onnx(src, out, calib, weight_type="uint8")
    assert info["int8_weight_overrides_for_int32_bias"] == [ATT_WEIGHT]
    assert info["clipped_bias_weights"] == []
    assert q._clipped_bias_weights(out, src) == []
    assert info["per_channel"] and info["activation_type"] == "uint16"
    assert info["nodes"]["QuantizeLinear"] > 0 and info["nodes"]["DequantizeLinear"] > 0
    m = onnx.load(str(out))
    w8 = {t.name: t.data_type for t in m.graph.initializer if t.name.endswith("_quantized")}
    assert w8[ATT_WEIGHT + "_quantized"] == TensorProto.INT8
    assert w8["conv1.weight_quantized"] == TensorProto.UINT8
    assert not list(tmp_path.glob(".quant-*"))  # scratch removed
    fixed_err = _max_diff(fp, q._run_all(q._cpu_session(out), calib))
    assert plain_err > 0.3 and fixed_err < 0.05

    # int8 weights: ORT widens the scales of symmetric weights itself, nothing to fix
    out_i8 = tmp_path / "tiny.i8.onnx"
    info8 = q.quantize_onnx(src, out_i8, calib, weight_type="int8")
    assert info8["int8_weight_overrides_for_int32_bias"] == []
    assert info8["clipped_bias_weights"] == []
    assert _max_diff(fp, q._run_all(q._cpu_session(out_i8), calib)) < 0.05
    with pytest.raises(ValueError):
        q.quantize_onnx(src, tmp_path / "x.onnx", calib, weight_type="int4")
    with pytest.raises(q.QuantizeError):
        q.quantize_onnx(src, tmp_path / "x.onnx", calib[:0])


def test_quantize_tiny_end_to_end(tiny_data, tmp_path):
    imgs = tmp_path / "imgs"
    _write_images(imgs, 5)
    events: list[tuple] = []
    d = q.quantize("tiny-pose", tiny_data, images=imgs, num_samples=16, num_eval=8,
                   progress=lambda s, a, b: events.append((s, a, b)))
    base = tiny_data / "models" / "tiny-pose"
    assert d == tiny_data / "models" / "tiny-pose-a16w8"
    assert sorted(p.name for p in d.iterdir()) == ["det.onnx", "meta.json", "pose.onnx",
                                                   "source.json"]
    assert events[-1][0] == "done"
    assert not [p for p in (tiny_data / "models").iterdir() if p.name.startswith(".")]

    meta = models.load_meta(d)
    base_meta = models.load_meta(base)
    assert list(meta) == META_KEYS
    assert meta["id"] == "tiny-pose-a16w8" and meta["name"] == "Tiny pose [a16w8]"
    assert meta["precision"] == "a16w8" and meta["base_id"] == "tiny-pose"
    assert meta["layout_id"] == base_meta["layout_id"] and meta["num_kpts"] == TINY_K
    assert list(meta["pose"]) == list(base_meta["pose"]) and list(meta["det"]) == list(base_meta["det"])
    assert {k: v for k, v in meta["pose"].items() if k not in ("sha256", "size")} == \
        {k: v for k, v in base_meta["pose"].items() if k not in ("sha256", "size")}
    assert meta["det"] == base_meta["det"]
    assert meta["pose"]["sha256"] == models.sha256_file(d / "pose.onnx")
    assert meta["pose"]["size"] == (d / "pose.onnx").stat().st_size
    assert meta["pose"]["sha256"] != base_meta["pose"]["sha256"]
    assert (d / "det.onnx").read_bytes() == (base / "det.onnx").read_bytes()

    ev = meta["quant_eval"]
    assert set(ev) == EVAL_KEYS
    assert ev["split"] == "held-out images" and ev["crops"] == 8
    assert ev["keypoints"] == 8 * TINY_K and ev["median_px"] is not None

    assert _sig(d / "pose.onnx") == _sig(base / "pose.onnx")
    qm = onnx.load(str(d / "pose.onnx"))
    props = {p.key: p.value for p in qm.metadata_props}
    assert props["kifive.precision"] == "a16w8" and props["kifive.base_id"] == "tiny-pose"
    assert props["kifive.base_pose_sha256"] == base_meta["pose"]["sha256"]

    src = json.loads((d / "source.json").read_text())
    cal = src["calibration"]
    assert cal["source"] == "images" and cal["num_images"] == 5
    assert cal["images_with_people"] == 5 and cal["num_people"] == 5
    assert cal["upright_deg"] == {"0": 5}
    assert cal["split"] == "held-out images"
    assert cal["calibration_crops"] == 16 and cal["eval_crops"] == 8
    assert cal["calibration_exact_crops"] >= 4 and cal["eval_exact_crops"] >= 1
    assert src["quantization"]["int8_weight_overrides_for_int32_bias"] == [ATT_WEIGHT]
    assert src["base"]["pose_sha256"] == base_meta["pose"]["sha256"]
    assert src["verify"]["io_signature_equal"] is True
    assert "htp" not in src

    # store
    assert [m["id"] for m in models.list_local(tiny_data)] == ["tiny-pose", "tiny-pose-a16w8"]
    assert models.index_json(tiny_data)["models"][1] == meta
    for f in models.MODEL_FILES:
        assert models.model_file(tiny_data, "tiny-pose-a16w8", f) == d / f

    # idempotent: same recipe + images -> nothing rewritten
    ino = (d / "meta.json").stat().st_ino
    assert q.quantize("tiny-pose", tiny_data, images=imgs, num_samples=16, num_eval=8) == d
    assert (d / "meta.json").stat().st_ino == ino
    # a different recipe (or images, or force) re-quantizes
    q.quantize("tiny-pose", tiny_data, images=imgs, num_samples=12, num_eval=8)
    assert (d / "meta.json").stat().st_ino != ino
    assert json.loads((d / "source.json").read_text())["calibration"]["calibration_crops"] == 12
    ino = (d / "meta.json").stat().st_ino
    q.quantize("tiny-pose", tiny_data, images=imgs, num_samples=12, num_eval=8, force=True)
    assert (d / "meta.json").stat().st_ino != ino
    # a list of files works too; one image -> augmentation split
    one = q.quantize("tiny-pose", tiny_data, images=[imgs / "frame_000.jpg"], num_samples=6,
                     num_eval=4, weight_type="int8", upright_deg=90)
    src = json.loads((one / "source.json").read_text())
    assert src["calibration"]["split"] == "held-out augmentations"
    assert src["calibration"]["upright_deg"] == {"90": 1}
    assert src["quantization"]["weight_type"] == "int8"
    assert models.load_meta(one)["quant_eval"]["split"] == "held-out augmentations"


def test_quantize_tiny_cli(tiny_data, tmp_path, capsys):
    imgs = tmp_path / "imgs"
    _write_images(imgs, 3)
    (imgs / "broken.jpg").write_bytes(b"\xff\xd8 truncated upload")
    rc = models.cli_main(["--data-dir", str(tiny_data), "quantize", "tiny-pose", "--images",
                          str(imgs), "--samples", "8", "--eval", "4", "--seed", "3"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "quantizing tiny-pose -> tiny-pose-a16w8" in out and "ok:" in out
    assert "held-out keypoint difference to fp32 (4 crops, held-out images)" in out
    src = json.loads((tiny_data / "models" / "tiny-pose-a16w8" / "source.json").read_text())
    assert src["recipe"]["seed"] == 3 and src["recipe"]["num_samples"] == 8
    assert src["calibration"]["unreadable_images"] == ["broken.jpg"]
    assert src["calibration"]["images_with_people"] == 3
    rc = models.cli_main(["--data-dir", str(tiny_data), "list", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0 and [m["id"] for m in doc["models"]] == ["tiny-pose", "tiny-pose-a16w8"]
    # errors
    assert models.cli_main(["--data-dir", str(tiny_data), "quantize", "nope"]) == 2
    assert "not in the catalogue" in capsys.readouterr().err
    assert models.cli_main(["--data-dir", str(tiny_data), "quantize", "tiny-pose",
                            "--images", str(tmp_path / "missing")]) == 1
    assert "not a directory" in capsys.readouterr().err


def test_quantize_errors_and_demo_fallback(tmp_path):
    data = tmp_path / "data"
    _make_tiny_base(data, "tiny-pose")
    _make_tiny_base(data, "tiny-blind", score=0.1)  # detector never finds anybody
    imgs = tmp_path / "imgs"
    _write_images(imgs, 2)
    empty = tmp_path / "empty"
    empty.mkdir()
    cache = tmp_path / "cache"

    with pytest.raises(KeyError):
        q.quantize("unknown-model", data, cache_dir=cache)
    with pytest.raises(q.QuantizeError, match="quantized variant id"):
        q.quantize("tiny-pose-a16w8", data, cache_dir=cache)
    with pytest.raises(q.QuantizeError, match="no images"):
        q.quantize("tiny-pose", data, images=empty, cache_dir=cache)
    with pytest.raises(ValueError):
        q.quantize("tiny-pose", data, images=imgs, num_samples=0, cache_dir=cache)
    with pytest.raises(ValueError):
        q.quantize("tiny-pose", data, images=imgs, weight_type="fp16", cache_dir=cache)
    # nobody in the images and no demo images in the cache
    with pytest.raises(q.QuantizeError, match="no calibration images"):
        q.quantize("tiny-blind", data, images=imgs, num_samples=4, num_eval=2, cache_dir=cache)
    assert not models.model_dir(data, "tiny-blind-a16w8").exists()
    # an already quantized model cannot be quantized again
    d = q.quantize("tiny-pose", data, images=imgs, num_samples=4, num_eval=2, cache_dir=cache)
    alias = data / "models" / "tiny-q"
    alias.mkdir()
    for f in ("pose.onnx", "det.onnx", "meta.json"):
        (alias / f).write_bytes((d / f).read_bytes())
    meta = json.loads((alias / "meta.json").read_text())
    meta["id"] = "tiny-q"
    (alias / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(q.QuantizeError, match="already a quantized model"):
        q.quantize("tiny-q", data, images=imgs, cache_dir=cache)
    assert not [p for p in (data / "models").iterdir() if p.name.startswith(".")]


def test_quantize_falls_back_to_demo_images(tmp_path, monkeypatch):
    """Images without people -> the demo images of the zip cache (with a recorded reason)."""
    data = tmp_path / "data"
    _make_tiny_base(data, "tiny-pose")
    imgs = tmp_path / "imgs"
    _write_images(imgs, 2)  # 320x240
    cache = tmp_path / "cache"
    jpeg = cv2.imencode(".jpg", _textured(200, 300, 9))[1].tobytes()  # 300x200
    _demo_zip(cache, models.DETECTOR, {"output_onnxruntime.jpg": jpeg})
    real = q.find_persons

    def nobody_in_user_images(pipe, img, upright_deg=None, **kw):
        if img.shape[:2] == (240, 320):
            return 0.0, []
        return real(pipe, img, upright_deg, **kw)

    monkeypatch.setattr(q, "find_persons", nobody_in_user_images)
    d = q.quantize("tiny-pose", data, images=imgs, num_samples=4, num_eval=2, cache_dir=cache)
    src = json.loads((d / "source.json").read_text())
    assert src["calibration"]["source"] == "demo"
    assert "no person found in the 2 image(s)" in src["calibration"]["fallback_reason"]
    assert src["calibration"]["image_names"] == [
        f"{models.DETECTOR.zip_name}:output_onnxruntime.jpg"]
    assert models.load_meta(d)["quant_eval"]["split"] == "held-out augmentations"


# ------------------------------------------------------------------------------------------
# real models (zip cache)
# ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def zip_cache(tmp_path_factory):
    env = os.environ.get("KIFIVE_MODEL_CACHE")
    if env and Path(env).is_dir():
        cache = Path(env)
    elif os.environ.get("KIFIVE_TEST_DOWNLOAD") == "1":
        cache = tmp_path_factory.mktemp("zipcache")
        models.fetch("rtmw-m-256", tmp_path_factory.mktemp("dl"), cache_dir=cache)
    else:
        pytest.skip("no model zip cache (set KIFIVE_MODEL_CACHE or KIFIVE_TEST_DOWNLOAD=1)")
    for spec in (models.CATALOG["rtmw-m-256"], models.DETECTOR):
        if not (cache / spec.zip_name).exists():
            pytest.skip(f"{spec.zip_name} not in the model cache")
    return cache


@pytest.fixture(scope="module")
def rtmw_q(zip_cache, tmp_path_factory):
    """rtmw-m-256 quantized from the zip cache with the demo images (base fetched on the
    fly)."""
    data = tmp_path_factory.mktemp("qdata")
    d = q.quantize("rtmw-m-256", data, num_samples=48, num_eval=24, cache_dir=zip_cache)
    return data, d


@pytest.fixture(scope="module")
def person_image(zip_cache):
    jpeg = models.read_zip_member(zip_cache / models.DETECTOR.zip_name, "output_onnxruntime.jpg")
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def test_rtmw_m_a16w8_from_demo_images(rtmw_q):
    import onnxruntime as ort

    data, d = rtmw_q
    base = data / "models" / "rtmw-m-256"
    assert d == data / "models" / "rtmw-m-256-a16w8"
    meta = models.load_meta(d)
    assert list(meta) == META_KEYS
    assert meta["precision"] == "a16w8" and meta["base_id"] == "rtmw-m-256"
    assert meta["pose"]["sha256"] == models.sha256_file(d / "pose.onnx")
    assert meta["pose"]["size"] < 40_000_000  # 8-bit weights: ~31 MB instead of 129 MB
    assert (d / "det.onnx").read_bytes() == (base / "det.onnx").read_bytes()

    # QDQ model with the base's input/output names, element types and static shapes
    assert _sig(d / "pose.onnx") == _sig(base / "pose.onnx") == {
        "in": {"input": (TensorProto.FLOAT, [1, 3, 256, 192])},
        "out": {"simcc_x": (TensorProto.FLOAT, [1, 133, 384]),
                "simcc_y": (TensorProto.FLOAT, [1, 133, 512])}}
    m = onnx.load(str(d / "pose.onnx"), load_external_data=False)
    ops = [n.op_type for n in m.graph.node]
    assert ops.count("QuantizeLinear") > 100 and ops.count("DequantizeLinear") > 100
    src = json.loads((d / "source.json").read_text())
    overrides = src["quantization"]["int8_weight_overrides_for_int32_bias"]
    # the 1x1 channel-attention convs of the CSPNeXt stages, whose int32 bias would clip
    assert overrides and all(w.endswith("attention.fc.weight") for w in overrides)
    w8 = {t.name[: -len("_quantized")]: t.data_type for t in m.graph.initializer
          if t.name.endswith("_quantized") and t.data_type in (TensorProto.UINT8, TensorProto.INT8)}
    assert sorted(n for n, t in w8.items() if t == TensorProto.INT8) == sorted(overrides)
    assert sum(t == TensorProto.UINT8 for t in w8.values()) > 100  # Conv + MatMul weights
    zps = {t.data_type for t in m.graph.initializer if t.name.endswith("_zero_point")}
    assert TensorProto.UINT16 in zps  # 16-bit activations

    # runs on ONNX Runtime CPU
    sess = ort.InferenceSession(str(d / "pose.onnx"), providers=["CPUExecutionProvider"])
    assert [(i.name, i.shape, i.type) for i in sess.get_inputs()] == [
        ("input", [1, 3, 256, 192], "tensor(float)")]
    assert [(o.name, o.shape) for o in sess.get_outputs()] == [
        ("simcc_x", [1, 133, 384]), ("simcc_y", [1, 133, 512])]
    sx, sy = sess.run(None, {"input": np.zeros((1, 3, 256, 192), np.float32)})
    assert sx.shape == (1, 133, 384) and sy.shape == (1, 133, 512)

    ev = meta["quant_eval"]
    assert set(ev) == EVAL_KEYS
    assert ev["split"] == "held-out augmentations" and ev["crops"] == 24
    assert ev["keypoints"] > 0.9 * 24 * 133
    assert ev["median_px"] < 2.0 and ev["median_px_conf"] < 2.0
    assert ev["p95_px"] < 5.0
    assert src["calibration"]["source"] == "demo"
    assert src["calibration"]["upright_deg"] == {"0": src["calibration"]["num_people"]}
    assert src["quantization"]["clipped_bias_weights"] == []
    assert [mm["id"] for mm in models.list_local(data)] == ["rtmw-m-256", "rtmw-m-256-a16w8"]


def test_rtmw_m_a16w8_through_phone_pipeline(rtmw_q, person_image):
    """Independent check: the full phone pipeline (detector, crop, decode) with the fp32 and
    the a16w8 model on the demo photo in all four sensor orientations."""
    data, d = rtmw_q
    fp = pose2d.TopDownPose2D(data / "models" / "rtmw-m-256")
    qq = pose2d.TopDownPose2D(d)
    errs = []
    for code, theta in ((None, 0.0), (cv2.ROTATE_90_COUNTERCLOCKWISE, 90.0),
                        (cv2.ROTATE_180, 180.0), (cv2.ROTATE_90_CLOCKWISE, 270.0)):
        img = person_image if code is None else cv2.rotate(person_image, code)
        a = fp.process_bgr(img, theta)
        b = qq.process_bgr(img, theta)
        assert a.person and b.person and a.box_source == b.box_source == "detector"
        px_per_crop_px = a.scale[0] / 192.0  # image px per model-input px
        valid = (a.keypoints[:, 2] > 0) & (b.keypoints[:, 2] > 0)
        assert valid.mean() > 0.95
        e = np.linalg.norm(a.keypoints[valid, :2] - b.keypoints[valid, :2], axis=1)
        errs.append(e / px_per_crop_px)
        fp.reset()
        qq.reset()
    e = np.concatenate(errs)
    assert np.median(e) < 2.0 and np.percentile(e, 90) < 4.0


def test_find_persons_detects_sensor_rotation(zip_cache, rtmw_q, person_image):
    data, _ = rtmw_q
    pipe = pose2d.TopDownPose2D(data / "models" / "rtmw-m-256")
    for code, theta in ((None, 0.0), (cv2.ROTATE_90_COUNTERCLOCKWISE, 90.0),
                        (cv2.ROTATE_180, 180.0), (cv2.ROTATE_90_CLOCKWISE, 270.0)):
        img = person_image if code is None else cv2.rotate(person_image, code)
        got, people = q.find_persons(pipe, img)
        assert got == theta
        assert len(people) == 1
        det_box, track_box, conf = people[0]
        assert det_box.score > 0.5 and track_box is not None and conf > 0.5


def test_rtmw_m_quantize_from_user_images(zip_cache, rtmw_q, person_image, tmp_path):
    """--images with phone-style raw frames (person rotated by the sensor orientation):
    upright detection per image, split by held-out images."""
    data, _ = rtmw_q
    imgs = tmp_path / "snapshots"
    imgs.mkdir()
    for name, code in (("a.jpg", cv2.ROTATE_90_COUNTERCLOCKWISE), ("b.jpg", cv2.ROTATE_180),
                       ("c.jpg", cv2.ROTATE_90_CLOCKWISE)):
        cv2.imwrite(str(imgs / name), cv2.rotate(person_image, code))
    d = q.quantize("rtmw-m-256", data, images=imgs, num_samples=24, num_eval=12,
                   cache_dir=zip_cache)
    src = json.loads((d / "source.json").read_text())
    cal = src["calibration"]
    assert cal["source"] == "images" and cal["fallback_reason"] is None
    assert cal["upright_deg"] == {"90": 1, "180": 1, "270": 1}
    assert cal["split"] == "held-out images"
    ev = models.load_meta(d)["quant_eval"]
    assert ev["split"] == "held-out images" and ev["median_px"] < 2.0


# ------------------------------------------------------------------------------------------
# HTP (onnxruntime-qnn wheel)
# ------------------------------------------------------------------------------------------


needs_qnn = pytest.mark.skipif(not q.htp_available(),
                               reason="onnxruntime-qnn (QNN HTP backend for the host) not installed")


@needs_qnn
def test_tiny_cli_htp_check(tiny_data, tmp_path, capsys):
    imgs = tmp_path / "imgs"
    _write_images(imgs, 2)
    rc = models.cli_main(["--data-dir", str(tiny_data), "quantize", "tiny-pose", "--images",
                          str(imgs), "--samples", "4", "--eval", "2", "--htp-check", "43",
                          "--htp-eval", "1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "HTP soc 43 (v73): compiled" in out
    src = json.loads((tiny_data / "models" / "tiny-pose-a16w8" / "source.json").read_text())
    r = src["htp"]["43"]
    assert r["ok"] and r["ep_context_nodes"] == 1 and r["other_nodes"] == 0
    assert r["sim_eval"]["crops"] == 1


@needs_qnn
@pytest.mark.parametrize("soc,arch", [("30", "v68"), ("43", "v73")])
def test_rtmw_m_a16w8_compiles_for_htp(rtmw_q, soc, arch, tmp_path):
    _, d = rtmw_q
    out = tmp_path / f"rtmw_m_a16w8_soc{soc}_ctx.onnx"
    r = q.compile_for_htp(d / "pose.onnx", soc, out)
    assert r["ok"], r.get("error")
    assert r["htp_arch"] == arch and r["ep_context_nodes"] == 1 and r["other_nodes"] == 0
    assert out.is_file() and 20_000_000 < r["context_bytes"] < 60_000_000
    ctx = onnx.load(str(out), load_external_data=False)
    assert [n.op_type for n in ctx.graph.node] == ["EPContext"]


@needs_qnn
def test_rtmw_m_fp32_does_not_compile_for_v68(rtmw_q):
    """The reason the variant exists (research 3.3): fp32 RTMW fails to finalize on v68."""
    data, _ = rtmw_q
    r = q.compile_for_htp(data / "models" / "rtmw-m-256" / "pose.onnx", "30")
    assert not r["ok"] and r["error"]


@needs_qnn
def test_rtmw_m_a16w8_htp_emulation_matches_fp32(rtmw_q, person_image):
    data, d = rtmw_q
    meta = models.load_meta(d)
    pipe = pose2d.TopDownPose2D(data / "models" / "rtmw-m-256")
    theta, people = q.find_persons(pipe, person_image)
    crops = np.stack([q.crop_tensor(person_image, people[0][0], theta, None, meta),
                      q.crop_tensor(person_image, people[0][1], theta, None, meta)])
    ref = q._run_all(q._cpu_session(data / "models" / "rtmw-m-256" / "pose.onnx"), crops)
    cpu = q._run_all(q._cpu_session(d / "pose.onnx"), crops)
    htp = q.run_on_htp(d / "pose.onnx", "43", crops)
    for r, c, h in zip(ref, cpu, htp):
        e_htp, _, _ = q.simcc_keypoint_errors(r, h)
        e_cpu, _, _ = q.simcc_keypoint_errors(r, c)
        assert np.nanmedian(e_htp) < 2.0
        assert abs(np.nanmedian(e_htp) - np.nanmedian(e_cpu)) < 0.5
