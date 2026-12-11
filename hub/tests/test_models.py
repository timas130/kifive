"""Tests for kifive_hub.models (catalogue, fetch, static shapes, local store, CLI).

Tests that need the real mmpose zips look for them in ``$KIFIVE_MODEL_CACHE`` (the file
names are the URL basenames, see ``models.CATALOG[...].zip_name``) and are skipped when they
are missing. Set ``KIFIVE_TEST_DOWNLOAD=1`` to let them download into a temporary cache and
``KIFIVE_TEST_LARGE_MODELS=1`` to also convert the ~220 MB RTMW-l models.
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import socketserver
import sys
import threading
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kifive_hub import models

SPEC_META_KEYS = ["id", "name", "layout_id", "num_kpts", "pose", "det"]
SPEC_POSE_KEYS = ["file", "sha256", "size", "input_w", "input_h", "simcc_split_ratio", "mean",
                  "std", "color", "bbox_padding"]
SPEC_DET_KEYS = ["file", "sha256", "size", "type", "input_w", "input_h", "color", "pad_value",
                 "score_threshold", "person_label"]


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------


def _cache_dir(tmp_path_factory) -> Path | None:
    env = os.environ.get("KIFIVE_MODEL_CACHE")
    if env and Path(env).is_dir():
        return Path(env)
    if os.environ.get("KIFIVE_TEST_DOWNLOAD") == "1":
        return tmp_path_factory.mktemp("zipcache")
    return None


def _need_zips(cache: Path | None, *specs: models.ModelSpec) -> None:
    if cache is None:
        pytest.skip("no model zip cache (set KIFIVE_MODEL_CACHE or KIFIVE_TEST_DOWNLOAD=1)")
    if os.environ.get("KIFIVE_TEST_DOWNLOAD") == "1":
        return
    missing = [s.zip_name for s in specs if not (cache / s.zip_name).exists()]
    if missing:
        pytest.skip(f"model zips not in cache: {missing}")


@pytest.fixture(scope="module")
def zip_cache(tmp_path_factory):
    return _cache_dir(tmp_path_factory)


@pytest.fixture(scope="module")
def rtmw_m(zip_cache, tmp_path_factory):
    """rtmw-m-256 fetched (from the cache) into a fresh data dir."""
    _need_zips(zip_cache, models.CATALOG["rtmw-m-256"], models.DETECTOR)
    data = tmp_path_factory.mktemp("data")
    d = models.fetch("rtmw-m-256", data, cache_dir=zip_cache)
    return data, d


def _check_meta(meta: dict, spec: models.ModelSpec, mdir: Path) -> None:
    assert list(meta) == SPEC_META_KEYS
    assert list(meta["pose"]) == SPEC_POSE_KEYS
    assert list(meta["det"]) == SPEC_DET_KEYS
    assert meta["id"] == spec.id and meta["name"] == spec.name
    assert meta["layout_id"] == spec.layout_id and meta["num_kpts"] == spec.num_kpts
    p, d = meta["pose"], meta["det"]
    assert p["file"] == "pose.onnx" and d["file"] == "det.onnx"
    assert (p["input_w"], p["input_h"]) == (spec.input_w, spec.input_h)
    assert p["simcc_split_ratio"] == 2.0 and p["bbox_padding"] == 1.25 and p["color"] == "RGB"
    assert p["mean"] == [123.675, 116.28, 103.53] and p["std"] == [58.395, 57.12, 57.375]
    assert d == {**d, "type": "yolox_end2end", "input_w": 416, "input_h": 416, "color": "BGR",
                 "pad_value": 114, "score_threshold": 0.3, "person_label": 0}
    for key in ("pose", "det"):
        f = mdir / meta[key]["file"]
        assert f.stat().st_size == meta[key]["size"]
        assert models.sha256_file(f) == meta[key]["sha256"]


def _static_dims(vi) -> list:
    return [d.dim_value if d.HasField("dim_value") else d.dim_param
            for d in vi.type.tensor_type.shape.dim]


# ------------------------------------------------------------------------------------------
# catalogue
# ------------------------------------------------------------------------------------------


def test_catalog_matches_spec_5_2():
    base = "https://download.openmmlab.com/mmpose/v1/projects/"
    expected = {
        "rtmw-m-256": ("rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip", 1, 192, 256),
        "rtmw-l-256": ("rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip", 1, 192, 256),
        "rtmw-l-384": ("rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip", 1, 288, 384),
        "rtmpose-m-halpe26": ("rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip", 2, 192, 256),
    }
    assert list(models.CATALOG) == list(expected)
    assert models.DEFAULT_MODEL_ID == "rtmw-m-256"
    assert models.CATALOG["rtmw-m-256"].name == "RTMW-m 256x192 (whole body, 133 kpts)"
    for mid, (path, layout, w, h) in expected.items():
        s = models.CATALOG[mid]
        assert s.id == mid and s.kind == "pose"
        assert s.url == base + path
        assert (s.layout_id, s.input_w, s.input_h) == (layout, w, h)
        assert s.num_kpts == {1: 133, 2: 26}[layout]
        assert s.mean == (123.675, 116.28, 103.53) and s.std == (58.395, 57.12, 57.375)
        assert s.color == "RGB" and s.simcc_split_ratio == 2.0 and s.bbox_padding == 1.25
        assert s.output_shapes() == {"simcc_x": (1, s.num_kpts, 2 * w), "simcc_y": (1, s.num_kpts, 2 * h)}
        assert s.input_shape == (1, 3, h, w)
        assert s.zip_sha256 and len(s.zip_sha256) == 64
    det = models.DETECTOR
    assert det.url == base + "rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip"
    assert (det.kind, det.input_w, det.input_h, det.color) == ("det", 416, 416, "BGR")
    assert (det.det_type, det.pad_value, det.score_threshold, det.person_label) == ("yolox_end2end", 114, 0.3, 0)
    assert det.output_shapes() is None


def test_model_file_rejects_bad_names(tmp_path):
    assert models.model_file(tmp_path, "rtmw-m-256", "pose.onnx") is None  # not fetched
    for mid, name in (("../etc", "meta.json"), ("rtmw-m-256", "../meta.json"),
                      ("rtmw-m-256", "source.json"), ("RTMW", "meta.json"), ("", "meta.json")):
        assert models.model_file(tmp_path, mid, name) is None
    with pytest.raises(ValueError):
        models.model_dir(tmp_path, "../x")
    assert models.list_local(tmp_path) == []
    assert models.index_json(tmp_path) == {"models": []}


def test_resolve_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("KIFIVE_MODEL_CACHE", raising=False)
    assert models.resolve_cache_dir(tmp_path) == tmp_path / "model-cache"
    monkeypatch.setenv("KIFIVE_MODEL_CACHE", str(tmp_path / "zips"))
    assert models.resolve_cache_dir(tmp_path) == tmp_path / "zips"
    assert models.resolve_cache_dir(tmp_path, tmp_path / "x") == tmp_path / "x"


# ------------------------------------------------------------------------------------------
# make_static / fetch with tiny synthetic models over a local HTTP server
# ------------------------------------------------------------------------------------------


def _tiny_pose_model(k: int = 4, w: int = 6, h: int = 8) -> onnx.ModelProto:
    """Dynamic-batch SimCC-like model: input [batch,3,h,w] -> simcc_x [batch,k,2w],
    simcc_y [batch,k,2h], with a Shape -> Gather -> Reshape chain like the mmdeploy exports."""
    rng = np.random.default_rng(0)
    wconv = numpy_helper.from_array(rng.standard_normal((k, 3, 3, 3)).astype(np.float32), "wconv")
    minus1 = numpy_helper.from_array(np.array([-1], np.int64), "minus1")
    kk = numpy_helper.from_array(np.array([k], np.int64), "kk")
    idx0 = numpy_helper.from_array(np.array(0, np.int64), "idx0")
    nodes = [
        helper.make_node("Conv", ["input", "wconv"], ["feat"], pads=[1, 1, 1, 1]),
        helper.make_node("ReduceMean", ["feat"], ["mx"], axes=[2], keepdims=0),  # [N,k,w]
        helper.make_node("ReduceMean", ["feat"], ["my"], axes=[3], keepdims=0),  # [N,k,h]
        helper.make_node("Concat", ["mx", "mx"], ["cx"], axis=2),
        helper.make_node("Concat", ["my", "my"], ["cy"], axis=2),
        helper.make_node("Shape", ["feat"], ["shp"]),
        helper.make_node("Gather", ["shp", "idx0"], ["n"], axis=0),
        helper.make_node("Unsqueeze", ["n"], ["n1"], axes=[0]),
        helper.make_node("Concat", ["n1", "kk", "minus1"], ["newshape"], axis=0),
        helper.make_node("Reshape", ["cx", "newshape"], ["simcc_x"]),
        helper.make_node("Identity", ["cy"], ["simcc_y"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny_pose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, h, w])],
        [helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, ["batch", "MatMulsimcc_x_dim_1", 2 * w]),
         helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, ["batch", "MatMulsimcc_x_dim_1", 2 * h])],
        [wconv, minus1, kk, idx0])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 6
    onnx.checker.check_model(m)
    return m


def _tiny_det_model(size: int = 16) -> onnx.ModelProto:
    """Static-input detector with a data-dependent number of outputs (like the NMS export)."""
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["m"], axes=[1, 2, 3], keepdims=0),  # [1]
        helper.make_node("Greater", ["m", "thr"], ["g"]),
        helper.make_node("NonZero", ["g"], ["nz"]),  # [1, n]
        helper.make_node("Cast", ["nz"], ["nzf"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["nzf"], ["nz3"], axes=[2]),  # [1, n, 1]
        helper.make_node("Tile", ["nz3", "reps"], ["dets"]),  # [1, n, 5]
        helper.make_node("Cast", ["nz"], ["labels"], to=TensorProto.INT64),
    ]
    graph = helper.make_graph(
        nodes, "tiny_det",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, "Gatherdets_dim_1", 5]),
         helper.make_tensor_value_info("labels", TensorProto.INT64, [1, "Gatherlabels_dim_1"])],
        [numpy_helper.from_array(np.array([10.0], np.float32), "thr"),
         numpy_helper.from_array(np.array([1, 1, 5], np.int64), "reps")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 6
    onnx.checker.check_model(m)
    return m


def _zip_with(model: onnx.ModelProto, member: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(member, model.SerializeToString())
        zf.writestr(str(Path(member).parent / "pipeline.json"), "{}")
    return buf.getvalue()


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves an in-memory dict of files with HTTP Range support and counts requests."""

    files: dict[str, bytes] = {}
    requests: list[tuple[str, str | None]] = []

    def do_GET(self):  # noqa: N802
        name = self.path.lstrip("/")
        rng = self.headers.get("Range")
        type(self).requests.append((name, rng))
        data = self.files.get(name)
        if data is None:
            self.send_error(404)
            return
        start = 0
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            if start >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture()
def http_server(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")
    _RangeHandler.files = {}
    _RangeHandler.requests = []
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _RangeHandler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()


def _tiny_specs(base_url: str, pose_zip: bytes, det_zip: bytes, **over):
    pose = models.ModelSpec(
        id="tiny-pose", name="tiny pose", url=base_url + "tiny_pose.zip", layout_id=1,
        num_kpts=4, input_w=6, input_h=8,
        zip_sha256=hashlib.sha256(pose_zip).hexdigest(), zip_size=len(pose_zip), **over)
    det = models.ModelSpec(
        id="tiny-det", name="tiny det", url=base_url + "tiny_det.zip", layout_id=0,
        input_w=16, input_h=16, kind="det", color="BGR", det_type="yolox_end2end",
        zip_sha256=hashlib.sha256(det_zip).hexdigest(), zip_size=len(det_zip))
    return pose, det


def test_make_static_tiny(tmp_path):
    src = tmp_path / "src.onnx"
    onnx.save(_tiny_pose_model(), str(src))
    dst = tmp_path / "dst.onnx"
    info = models.make_static(src, dst, expected_input=[1, 3, 8, 6],
                              expected_outputs={"simcc_x": [1, 4, 12], "simcc_y": [1, 4, 16]})
    assert info["changed"] and info["folded_shape_nodes"] == 1
    m = onnx.load(str(dst))
    assert _static_dims(m.graph.input[0]) == [1, 3, 8, 6]
    assert [_static_dims(o) for o in m.graph.output] == [[1, 4, 12], [1, 4, 16]]
    assert not any(n.op_type == "Shape" for n in m.graph.node)
    v = models.verify_onnx(dst, expected_input=[1, 3, 8, 6],
                           expected_outputs={"simcc_x": [1, 4, 12], "simcc_y": [1, 4, 16]},
                           reference=src)
    assert v["max_abs_diff"] is not None and v["max_abs_diff"] < 1e-6

    with pytest.raises(models.ModelFetchError):
        models.make_static(src, tmp_path / "bad.onnx", expected_input=[1, 3, 8, 7])

    # a model that is already static (detector-like) is copied byte for byte
    det_src = tmp_path / "det.onnx"
    onnx.save(_tiny_det_model(), str(det_src))
    info = models.make_static(det_src, tmp_path / "det_out.onnx", expected_input=[1, 3, 16, 16])
    assert not info["changed"]
    assert (tmp_path / "det_out.onnx").read_bytes() == det_src.read_bytes()
    assert info["outputs"]["dets"] == [1, "Gatherdets_dim_1", 5]


def test_fetch_download_cache_force_and_errors(tmp_path, http_server):
    srv, base = http_server
    pose_zip = _zip_with(_tiny_pose_model(), "20230831/rtmpose_onnx/tiny/end2end.onnx")
    det_zip = _zip_with(_tiny_det_model(), "end2end.onnx")
    _RangeHandler.files = {"tiny_pose.zip": pose_zip, "tiny_det.zip": det_zip}
    pose, det = _tiny_specs(base, pose_zip, det_zip)
    data, cache = tmp_path / "data", tmp_path / "cache"

    # resume: a partial download is continued with a Range request
    cache.mkdir()
    (cache / "tiny_pose.zip.part").write_bytes(pose_zip[:100])

    events: list[tuple[str, int, int | None]] = []
    d = models.fetch_spec(pose, det, data, cache_dir=cache,
                          progress=lambda s, a, b: events.append((s, a, b)))
    assert d == data / "models" / "tiny-pose"
    assert ("tiny_pose.zip", "bytes=100-") in _RangeHandler.requests
    assert ("tiny_det.zip", None) in _RangeHandler.requests
    assert (cache / "tiny_pose.zip").read_bytes() == pose_zip
    assert not (cache / "tiny_pose.zip.part").exists()
    downloads = [e for e in events if e[0].startswith("download tiny_det")]
    assert downloads and downloads[-1][1] == downloads[-1][2] == len(det_zip)
    assert events[-1][0] == "done"

    meta = json.loads((d / "meta.json").read_text())
    assert list(meta) == SPEC_META_KEYS and list(meta["pose"]) == SPEC_POSE_KEYS
    assert list(meta["det"]) == SPEC_DET_KEYS
    assert meta["pose"]["sha256"] == models.sha256_file(d / "pose.onnx")
    m = onnx.load(str(d / "pose.onnx"))
    assert _static_dims(m.graph.input[0]) == [1, 3, 8, 6]
    assert [_static_dims(o) for o in m.graph.output] == [[1, 4, 12], [1, 4, 16]]
    # the static detector is the original file, untouched
    assert (d / "det.onnx").read_bytes() == _tiny_det_model().SerializeToString()
    src = json.loads((d / "source.json").read_text())
    assert src["pose"]["url"] == pose.url and src["pose"]["changed"] is True
    assert src["det"]["changed"] is False
    assert [m["id"] for m in models.list_local(data)] == ["tiny-pose"]
    assert models.model_file(data, "tiny-pose", "det.onnx") == d / "det.onnx"

    # second fetch: nothing downloaded, nothing rewritten
    n_req = len(_RangeHandler.requests)
    mtime = (d / "meta.json").stat().st_mtime_ns
    assert models.fetch_spec(pose, det, data, cache_dir=cache) == d
    assert len(_RangeHandler.requests) == n_req
    assert (d / "meta.json").stat().st_mtime_ns == mtime

    # force: re-converted from the cached zips (still no download)
    ino = (d / "meta.json").stat().st_ino
    models.fetch_spec(pose, det, data, cache_dir=cache, force=True)
    assert len(_RangeHandler.requests) == n_req
    assert (d / "meta.json").stat().st_ino != ino
    assert json.loads((d / "meta.json").read_text()) == meta

    # a corrupt cached zip is replaced by a fresh download
    (cache / "tiny_det.zip").write_bytes(b"garbage")
    models.fetch_spec(pose, det, data, cache_dir=cache, force=True)
    assert (cache / "tiny_det.zip").read_bytes() == det_zip

    # sha256 mismatch of the download: error, no model dir, no temp dirs, no cached zip
    bad_pose, _ = _tiny_specs(base, pose_zip, det_zip)
    bad_pose = models.ModelSpec(**{**bad_pose.__dict__, "id": "tiny-bad",
                                   "zip_sha256": "0" * 64})
    cache2 = tmp_path / "cache2"
    with pytest.raises(models.ModelFetchError, match="does not match"):
        models.fetch_spec(bad_pose, det, data, cache_dir=cache2)
    assert not (data / "models" / "tiny-bad").exists()
    assert not (cache2 / "tiny_pose.zip").exists()
    assert sorted(p.name for p in (data / "models").iterdir()) == ["tiny-pose"]

    # 404
    missing, _ = _tiny_specs(base + "nope/", pose_zip, det_zip)
    missing = models.ModelSpec(**{**missing.__dict__, "id": "tiny-missing"})
    with pytest.raises(models.ModelFetchError, match="failed"):
        models.fetch_spec(missing, det, data, cache_dir=tmp_path / "cache3")

    # wrong input size in the catalogue -> conversion error, nothing left behind
    wrong = models.ModelSpec(**{**pose.__dict__, "id": "tiny-wrong", "input_w": 7})
    with pytest.raises(models.ModelFetchError, match="input shape"):
        models.fetch_spec(wrong, det, data, cache_dir=cache)
    assert sorted(p.name for p in (data / "models").iterdir()) == ["tiny-pose"]


# ------------------------------------------------------------------------------------------
# real models (from the zip cache)
# ------------------------------------------------------------------------------------------


def test_fetch_rtmw_m_from_cache(rtmw_m, zip_cache):
    import onnxruntime as ort

    data, d = rtmw_m
    spec = models.CATALOG["rtmw-m-256"]
    meta = models.load_meta(d)
    _check_meta(meta, spec, d)

    pose = onnx.load(str(d / "pose.onnx"), load_external_data=False)
    assert _static_dims(pose.graph.input[0]) == [1, 3, 256, 192]
    assert [_static_dims(o) for o in pose.graph.output] == [[1, 133, 384], [1, 133, 512]]
    assert not any(n.op_type == "Shape" for n in pose.graph.node)
    det = onnx.load(str(d / "det.onnx"), load_external_data=False)
    assert _static_dims(det.graph.input[0]) == [1, 3, 416, 416]
    # the detector needs no conversion: it is the original end2end.onnx
    assert meta["det"]["size"] == 20283006

    sess = ort.InferenceSession(str(d / "pose.onnx"), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].shape == [1, 3, 256, 192]
    assert [o.shape for o in sess.get_outputs()] == [[1, 133, 384], [1, 133, 512]]
    out = sess.run(None, {"input": np.zeros((1, 3, 256, 192), np.float32)})
    assert out[0].shape == (1, 133, 384) and out[1].shape == (1, 133, 512)

    src = json.loads((d / "source.json").read_text())
    assert src["pose"]["zip_sha256"] == spec.zip_sha256
    assert src["pose"]["verify"]["max_abs_diff"] < 1e-4

    assert models.list_local(data) == [meta]
    assert models.index_json(data) == {"models": [meta]}
    for f in models.MODEL_FILES:
        assert models.model_file(data, "rtmw-m-256", f) == d / f
    # idempotent
    mtime = (d / "pose.onnx").stat().st_mtime_ns
    assert models.fetch("rtmw-m-256", data, cache_dir=zip_cache) == d
    assert (d / "pose.onnx").stat().st_mtime_ns == mtime


def test_fetch_halpe26_from_cache(zip_cache, tmp_path):
    spec = models.CATALOG["rtmpose-m-halpe26"]
    _need_zips(zip_cache, spec, models.DETECTOR)
    d = models.fetch(spec.id, tmp_path, cache_dir=zip_cache)
    meta = models.load_meta(d)
    _check_meta(meta, spec, d)
    assert meta["layout_id"] == 2 and meta["num_kpts"] == 26
    pose = onnx.load(str(d / "pose.onnx"), load_external_data=False)
    assert _static_dims(pose.graph.input[0]) == [1, 3, 256, 192]
    assert [_static_dims(o) for o in pose.graph.output] == [[1, 26, 384], [1, 26, 512]]


@pytest.mark.parametrize("model_id", ["rtmw-l-256", "rtmw-l-384"])
def test_fetch_large_models_from_cache(zip_cache, tmp_path, model_id):
    if os.environ.get("KIFIVE_TEST_LARGE_MODELS") != "1":
        pytest.skip("set KIFIVE_TEST_LARGE_MODELS=1 to convert the RTMW-l models")
    spec = models.CATALOG[model_id]
    _need_zips(zip_cache, spec, models.DETECTOR)
    d = models.fetch(model_id, tmp_path, cache_dir=zip_cache)
    meta = models.load_meta(d)
    _check_meta(meta, spec, d)
    pose = onnx.load(str(d / "pose.onnx"), load_external_data=False)
    assert _static_dims(pose.graph.input[0]) == [1, 3, spec.input_h, spec.input_w]
    assert [_static_dims(o) for o in pose.graph.output] == [
        [1, 133, 2 * spec.input_w], [1, 133, 2 * spec.input_h]]


def test_cli_list_and_fetch(zip_cache, tmp_path, capsys):
    rc = models.cli_main(["--data-dir", str(tmp_path), "list"])
    out = capsys.readouterr().out
    assert rc == 0
    for mid in models.CATALOG:
        assert mid in out
    assert models.cli_main(["--data-dir", str(tmp_path), "fetch", "nope"]) == 2
    capsys.readouterr()

    _need_zips(zip_cache, models.CATALOG["rtmpose-m-halpe26"], models.DETECTOR)
    rc = models.cli_main(["fetch", "rtmpose-m-halpe26", "--cache-dir", str(zip_cache)],
                         data_dir=tmp_path)
    out = capsys.readouterr().out
    assert rc == 0 and "ok:" in out
    rc = models.cli_main(["--data-dir", str(tmp_path), "list", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0 and [m["id"] for m in doc["models"]] == ["rtmpose-m-halpe26"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        models.cli_main(["--data-dir", str(tmp_path), "list"])
    line = [ln for ln in buf.getvalue().splitlines() if "rtmpose-m-halpe26" in ln][0]
    assert "MB" in line


def test_cli_reports_a_missing_onnx_package(zip_cache, tmp_path, monkeypatch, capsys):
    """A broken install (onnx / onnxruntime are hub dependencies) gives a hint, not a traceback."""
    _need_zips(zip_cache, models.CATALOG["rtmpose-m-halpe26"], models.DETECTOR)
    monkeypatch.setitem(sys.modules, "onnx", None)                # `import onnx` raises ImportError
    rc = models.cli_main(["fetch", "rtmpose-m-halpe26", "--cache-dir", str(zip_cache)], data_dir=tmp_path)
    err = capsys.readouterr().err
    assert rc == 2 and "'onnx' is missing" in err and "pip install" in err
    assert not (tmp_path / "models" / "rtmpose-m-halpe26" / "meta.json").exists()


def test_cli_default_data_dir_is_the_hubs(monkeypatch, tmp_path):
    monkeypatch.delenv("KIFIVE_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert models._default_data_dir() == tmp_path / ".kifive"
    monkeypatch.setenv("KIFIVE_DATA_DIR", str(tmp_path / "d"))
    assert models._default_data_dir() == tmp_path / "d"


def test_catalog_layout_of_models_and_variants():
    assert models.catalog_layout_id("rtmw-m-256") == 1
    assert models.catalog_layout_id("rtmpose-m-halpe26") == 2
    assert models.catalog_layout_id("rtmpose-m-halpe26-a16w8") == 2
    assert models.catalog_layout_id("my-own-model") is None


def test_model_ids():
    for ok in ("rtmw-m-256", "rtmw-m-256-a16w8", "a", "my_model.v2"):
        assert models.is_model_id(ok), ok
    for bad in ("", "../x", "Rtmw", "-x", "x/y", "rtmw\n", "x" * 65, None, 7):
        assert not models.is_model_id(bad), bad


def test_npu_quantized_socs_match_the_android_app():
    """The hub warns about phones that need an a16w8 model with the same SoC list as the app
    (android :core ``HtpSoc.needsQuantized``: HTP v68 and the SoCs without fp16 on the HTP)."""
    assert models.soc_needs_quantized("SM8350") and models.soc_needs_quantized(" sm7325 ")
    assert not models.soc_needs_quantized("SM8650") and not models.soc_needs_quantized(None)
    kt = (Path(__file__).resolve().parents[2] / "android" / "core" / "src" / "main" / "kotlin" / "app" / "kifive"
          / "capture" / "core" / "pose" / "ModelVariants.kt")
    if not kt.is_file():
        pytest.skip("android sources not present")
    import re

    src = kt.read_text(encoding="utf-8")
    v68 = set(re.findall(r'"([A-Z0-9]+)" to 68\b', src))
    no_fp16 = set(re.findall(r'"([A-Z0-9]+)"', re.search(r"NO_FP16 = setOf\(([^)]*)\)", src).group(1)))
    assert v68 and no_fp16
    assert models.NPU_NEEDS_QUANTIZED_SOCS == v68 | no_fp16
