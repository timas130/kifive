"""Model catalogue, download / conversion, and the local model store (SPEC 5.2).

The hub serves the 2D keypoint models to the phones (``GET /models/index.json`` and
``GET /models/{model_id}/{file}``). Each served model lives in its own directory::

    <data_dir>/models/<model_id>/
        pose.onnx     top-down SimCC pose model, batch dimension made static (= 1)
        det.onnx      YOLOX-tiny HumanArt person detector (end2end, NMS inside)
        meta.json     catalogue entry (SPEC 5.2) incl. sha256 + size of both files
        source.json   provenance (source URLs, zip hashes); not served

``fetch()`` downloads the mmdeploy "onnx_sdk" zips from download.openmmlab.com (or takes
them from a local zip cache, see :func:`resolve_cache_dir`), extracts ``end2end.onnx``,
makes the shapes static (the Hexagon HTP backend of ONNX Runtime's QNN EP only accepts static
shapes), verifies the converted model with ONNX Runtime against the original, and writes the
model directory atomically (``meta.json`` is written last; a directory without it is never
listed or served).

Only the standard library, numpy, onnx and onnxruntime are used.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .clock import now_s

__all__ = [
    "ModelSpec",
    "CATALOG",
    "DETECTOR",
    "DEFAULT_MODEL_ID",
    "MODEL_FILES",
    "ModelFetchError",
    "ProgressFn",
    "fetch",
    "fetch_spec",
    "list_local",
    "index_json",
    "load_meta",
    "model_file",
    "models_root",
    "model_dir",
    "resolve_cache_dir",
    "make_static",
    "verify_onnx",
    "sha256_file",
    "read_zip_member",
    "build_meta",
    "cli_main",
    "PRECISIONS",
    "QUANTIZED_PRECISIONS",
    "variant_id",
    "split_variant_id",
    "catalog_layout_id",
    "is_model_id",
    "NPU_NEEDS_QUANTIZED_SOCS",
    "soc_needs_quantized",
]

# --------------------------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------------------------

MMPOSE_BASE_URL = "https://download.openmmlab.com/mmpose/v1/projects/"

#: ImageNet statistics used by every RTMPose / RTMW model (applied to **RGB** 0..255).
IMAGENET_MEAN: tuple[float, float, float] = (123.675, 116.28, 103.53)
IMAGENET_STD: tuple[float, float, float] = (58.395, 57.12, 57.375)

#: Files of a model directory that the HTTP server may serve.
MODEL_FILES: tuple[str, ...] = ("pose.onnx", "det.onnx", "meta.json")

_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

#: ``progress(stage, done, total)``. ``stage`` is a short human-readable label such as
#: ``"download rtmw-....zip"``, ``"extract pose"``, ``"convert pose"``, ``"verify pose"``,
#: ``"done"``. ``done``/``total`` are byte counts for downloads (``total`` may be ``None``
#: when the server sends no length) and 0/1 or 1/1 for the other stages.
ProgressFn = Callable[[str, int, "int | None"], None]


@dataclass(frozen=True)
class ModelSpec:
    """One catalogue entry (a pose model or the shared person detector).

    ``input_w``/``input_h`` are the model's input width/height in pixels (NCHW input
    ``1 x 3 x input_h x input_w``). For pose models ``layout_id``/``num_kpts`` describe the
    keypoint layout (SPEC 6); the detector uses ``layout_id = 0``.
    """

    id: str
    name: str
    url: str
    layout_id: int
    input_w: int
    input_h: int
    num_kpts: int = 0
    kind: str = "pose"  # "pose" | "det"
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    color: str = "RGB"
    simcc_split_ratio: float = 2.0
    bbox_padding: float = 1.25
    #: sha256 / byte size of the source zip (verified after download / when taken from the
    #: cache). ``None`` disables the check.
    zip_sha256: str | None = None
    zip_size: int | None = None
    #: Name of the ONNX member inside the zip (matched on the basename).
    zip_member: str = "end2end.onnx"
    # detector-only fields (SPEC 5.2 "det")
    det_type: str = ""
    pad_value: int = 114
    score_threshold: float = 0.3
    person_label: int = 0

    @property
    def zip_name(self) -> str:
        """File name of the source zip (the last URL path component)."""
        return self.url.rsplit("/", 1)[-1]

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        """Static NCHW input shape after conversion."""
        return (1, 3, self.input_h, self.input_w)

    def output_shapes(self) -> dict[str, tuple[int, ...]] | None:
        """Static output shapes of a SimCC pose model (``None`` for the detector, whose
        number of detections is data dependent)."""
        if self.kind != "pose":
            return None
        r = self.simcc_split_ratio
        return {
            "simcc_x": (1, self.num_kpts, int(round(self.input_w * r))),
            "simcc_y": (1, self.num_kpts, int(round(self.input_h * r))),
        }


def _pose(id: str, name: str, path: str, layout_id: int, num_kpts: int, input_w: int,
          input_h: int, zip_sha256: str | None, zip_size: int | None) -> ModelSpec:
    return ModelSpec(id=id, name=name, url=MMPOSE_BASE_URL + path, layout_id=layout_id,
                     num_kpts=num_kpts, input_w=input_w, input_h=input_h,
                     zip_sha256=zip_sha256, zip_size=zip_size)


#: Pose models (ids are stable; SPEC 5.2). Insertion order = display order.
CATALOG: dict[str, ModelSpec] = {
    s.id: s
    for s in (
        _pose("rtmw-m-256", "RTMW-m 256x192 (whole body, 133 kpts)",
              "rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip",
              1, 133, 192, 256,
              "a6d08a575c9d8b8da7ce6c13e1c7341047fca35594a6d35de04b739eba51139c", 120002068),
        _pose("rtmw-l-256", "RTMW-l 256x192 (whole body, 133 kpts)",
              "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip",
              1, 133, 192, 256,
              "1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c", 212739469),
        _pose("rtmw-l-384", "RTMW-l 384x288 (whole body, 133 kpts)",
              "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
              1, 133, 288, 384,
              "a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd", 213433855),
        _pose("rtmpose-m-halpe26", "RTMPose-m 256x192 (body + feet, Halpe-26)",
              "rtmposev1/onnx_sdk/"
              "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
              2, 26, 192, 256,
              "55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18", 52089522),
    )
}

#: Shared person detector (YOLOX-tiny trained on HumanArt, mmdeploy end2end export with NMS).
DETECTOR = ModelSpec(
    id="yolox-tiny-humanart",
    name="YOLOX-tiny HumanArt person detector (416x416, end2end)",
    url=MMPOSE_BASE_URL + "rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
    layout_id=0,
    num_kpts=0,
    input_w=416,
    input_h=416,
    kind="det",
    mean=(0.0, 0.0, 0.0),
    std=(1.0, 1.0, 1.0),
    color="BGR",
    zip_sha256="36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc",
    zip_size=18887737,
    det_type="yolox_end2end",
    pad_value=114,
    score_threshold=0.3,
    person_label=0,
)

DEFAULT_MODEL_ID = "rtmw-m-256"

#: ``meta.json`` ``"precision"`` values (SPEC 5.2). A missing key means ``"fp32"``.
PRECISIONS: tuple[str, ...] = ("fp32", "a16w8")
#: Precisions produced by :mod:`kifive_hub.quantize`; such a model has the id
#: ``<base_id>-<precision>`` and ``"base_id"`` in its ``meta.json``.
QUANTIZED_PRECISIONS: tuple[str, ...] = ("a16w8",)


def variant_id(base_id: str, precision: str = "a16w8") -> str:
    """Model id of a quantized variant: ``<base_id>-<precision>`` (SPEC 5.2)."""
    if precision not in QUANTIZED_PRECISIONS:
        raise ValueError(f"unknown quantized precision {precision!r}; "
                         f"known: {', '.join(QUANTIZED_PRECISIONS)}")
    vid = f"{base_id}-{precision}"
    _check_model_id(vid)
    return vid


def split_variant_id(model_id: str) -> tuple[str, str]:
    """``(base_id, precision)`` of a model id: ``"rtmw-m-256-a16w8"`` ->
    ``("rtmw-m-256", "a16w8")``; ids without a precision suffix are fp32 base ids."""
    for p in QUANTIZED_PRECISIONS:
        suffix = "-" + p
        if model_id.endswith(suffix) and len(model_id) > len(suffix):
            return model_id[: -len(suffix)], p
    return model_id, "fp32"


def catalog_layout_id(model_id: str) -> int | None:
    """Keypoint layout of a catalogue model or of its quantized variant (``None``: not in the
    catalogue, e.g. a model copied in by hand)."""
    spec = CATALOG.get(split_variant_id(model_id)[0])
    return None if spec is None else spec.layout_id


def is_model_id(model_id: Any) -> bool:
    """``True`` for a well-formed model id (lowercase letters, digits, ``.``, ``_``, ``-``; at
    most 64 characters): the name of a model directory the hub may serve."""
    return isinstance(model_id, str) and _MODEL_ID_RE.fullmatch(model_id) is not None


#: ``Build.SOC_MODEL`` values whose Hexagon NPU has no fp16: HTP v68 (Snapdragon 888 / 780G /
#: 778G(+), 8cx Gen 3) and the Snapdragon 7 Gen 4. fp32 models do not compile there, so such a
#: phone needs the a16w8 variant of its model (the Android app's ``HtpSoc.needsQuantized``).
NPU_NEEDS_QUANTIZED_SOCS: frozenset[str] = frozenset({"SM8350", "SM7325", "SM8325", "SC8280X", "SM7750"})


def soc_needs_quantized(soc: Any) -> bool:
    """``True`` when a phone with this SoC (STATUS ``soc``) can run only quantized models on its NPU."""
    return isinstance(soc, str) and soc.strip().upper() in NPU_NEEDS_QUANTIZED_SOCS


class ModelFetchError(RuntimeError):
    """Download, extraction, conversion or verification of a model failed."""


# --------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------


def models_root(data_dir: Path | str) -> Path:
    """Directory holding one sub-directory per fetched model: ``<data_dir>/models``."""
    return Path(data_dir) / "models"


def model_dir(data_dir: Path | str, model_id: str) -> Path:
    """Directory of one model (it may not exist yet)."""
    _check_model_id(model_id)
    return models_root(data_dir) / model_id


def resolve_cache_dir(data_dir: Path | str, cache_dir: Path | str | None = None) -> Path:
    """Directory where source zips are cached.

    Priority: the explicit ``cache_dir`` argument, then the ``KIFIVE_MODEL_CACHE``
    environment variable, then ``<data_dir>/model-cache``. A zip already present there (same
    file name as the URL's last component, matching size/sha256 when the catalogue pins them)
    is used instead of downloading it; downloads are stored there for the next fetch.
    """
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get("KIFIVE_MODEL_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path(data_dir) / "model-cache"


def _check_model_id(model_id: str) -> None:
    if not _MODEL_ID_RE.match(model_id):
        raise ValueError(f"invalid model id {model_id!r}")


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _report(progress: ProgressFn | None, stage: str, done: int, total: int | None) -> None:
    if progress is not None:
        progress(stage, done, total)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# Download / cache
# --------------------------------------------------------------------------------------------


def _zip_ok(path: Path, spec: ModelSpec) -> bool:
    """True when ``path`` exists and matches the pinned size / sha256 (if any)."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if spec.zip_size is not None and size != spec.zip_size:
        return False
    if spec.zip_sha256 is not None and sha256_file(path) != spec.zip_sha256:
        return False
    return zipfile.is_zipfile(path)


def _download(url: str, dest: Path, progress: ProgressFn | None, *, attempts: int = 4,
              timeout: float = 60.0) -> None:
    """Download ``url`` to ``dest`` via ``dest.part`` with resume (HTTP Range) and retries.

    Proxies are taken from the environment (``HTTPS_PROXY`` etc.) by urllib.
    """
    part = dest.with_name(dest.name + ".part")
    stage = f"download {dest.name}"
    last_err: Exception | None = None
    for attempt in range(attempts):
        start = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "kifive-hub (model fetch)"})
        if start:
            req.add_header("Range", f"bytes={start}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if start and status != 206:
                    start = 0  # server ignored the Range header: restart from scratch
                length = resp.headers.get("Content-Length")
                total = (int(length) + start) if length is not None else None
                done = start
                _report(progress, stage, done, total)
                last_t = 0.0
                with open(part, "ab" if start else "wb") as f:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        now = now_s()
                        if now - last_t > 0.1:
                            _report(progress, stage, done, total)
                            last_t = now
                _report(progress, stage, done, total)
                if total is not None and done != total:
                    raise ModelFetchError(f"short download of {url}: {done} of {total} bytes")
            os.replace(part, dest)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and start:
                # Range not satisfiable: the partial file is already complete.
                os.replace(part, dest)
                return
            last_err = e
            if 400 <= e.code < 500 and e.code not in (408, 429):
                break
        except (urllib.error.URLError, OSError, TimeoutError, ModelFetchError) as e:
            last_err = e
        if attempt + 1 < attempts:
            time.sleep(min(10.0, 1.0 + 2.0 * attempt))
    raise ModelFetchError(f"download of {url} failed: {last_err}")


def _ensure_zip(spec: ModelSpec, cache: Path, progress: ProgressFn | None) -> Path:
    """Return a verified local copy of ``spec``'s source zip, downloading it if needed."""
    path = cache / spec.zip_name
    if path.exists():
        _report(progress, f"check {spec.zip_name}", 0, 1)
        if _zip_ok(path, spec):
            _report(progress, f"check {spec.zip_name}", 1, 1)
            return path
        # Stale / corrupt cache entry: replace it (unlink only removes a symlink, never
        # its target).
        path.unlink()
    cache.mkdir(parents=True, exist_ok=True)
    _download(spec.url, path, progress)
    if not _zip_ok(path, spec):
        got = sha256_file(path)
        path.unlink(missing_ok=True)
        raise ModelFetchError(
            f"{spec.zip_name}: downloaded file does not match the catalogue "
            f"(sha256 {got}, expected {spec.zip_sha256}, size expected {spec.zip_size})")
    return path


def _extract_member(zip_path: Path, member_name: str, dest: Path) -> Path:
    """Extract the single member whose basename is ``member_name`` to ``dest``."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [i for i in zf.infolist()
                   if not i.is_dir() and PurePosixPath(i.filename).name == member_name]
        if len(members) != 1:
            raise ModelFetchError(
                f"{zip_path.name}: expected exactly one {member_name}, found {len(members)}")
        with zf.open(members[0]) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    return dest


def read_zip_member(zip_path: Path, member_name: str) -> bytes:
    """Read a member (matched by basename) of a zip into memory."""
    with zipfile.ZipFile(zip_path) as zf:
        for i in zf.infolist():
            if not i.is_dir() and PurePosixPath(i.filename).name == member_name:
                return zf.read(i)
    raise ModelFetchError(f"{zip_path.name}: no member named {member_name}")


# --------------------------------------------------------------------------------------------
# Static shapes
# --------------------------------------------------------------------------------------------


def _dims(vi: Any) -> list[Any]:
    return list(vi.type.tensor_type.shape.dim)


def _static_shape(vi: Any) -> list[int] | None:
    """Concrete dims of a ValueInfo, or None if any dim is unknown/symbolic."""
    if not vi.type.HasField("tensor_type") or not vi.type.tensor_type.HasField("shape"):
        return None
    out = []
    for d in vi.type.tensor_type.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            out.append(int(d.dim_value))
        else:
            return None
    return out


def _fold_static_shape_nodes(model: Any) -> int:
    """Replace every ``Shape`` node whose input has a fully static (inferred) shape by a
    ``Constant``. ONNX Runtime would constant-fold these itself once the input is static;
    doing it in the file keeps the graph simple for other converters (e.g. QNN tools).
    Returns the number of folded nodes."""
    import onnx
    from onnx import helper, numpy_helper

    g = model.graph
    shapes: dict[str, list[int]] = {}
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        s = _static_shape(vi)
        if s is not None:
            shapes[vi.name] = s
    for t in g.initializer:
        shapes[t.name] = [int(d) for d in t.dims]

    folded = 0
    new_nodes = []
    for node in g.node:
        if node.op_type == "Shape" and node.domain in ("", "ai.onnx") and node.input[0] in shapes:
            full = shapes[node.input[0]]
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            rank = len(full)
            start = int(attrs.get("start", 0))
            end = int(attrs.get("end", rank))
            start = min(max(start + rank if start < 0 else start, 0), rank)
            end = min(max(end + rank if end < 0 else end, 0), rank)
            value = np.asarray(full[start:end], dtype=np.int64)
            const = helper.make_node(
                "Constant", inputs=[], outputs=[node.output[0]],
                name=(node.name or node.output[0]) + "_static",
                value=numpy_helper.from_array(value, name=node.output[0] + "_value"))
            new_nodes.append(const)
            folded += 1
        else:
            new_nodes.append(node)
    if folded:
        del g.node[:]
        g.node.extend(new_nodes)
        onnx.checker.check_model(model)
    return folded


def make_static(src: Path | str, dst: Path | str, *, batch: int = 1,
                expected_input: Sequence[int] | None = None,
                expected_outputs: dict[str, Sequence[int]] | None = None) -> dict:
    """Make the batch dimension of an ONNX model static and write it to ``dst``.

    * Every graph input's first dim (if symbolic) becomes ``batch``; any other symbolic input
      dim is an error (the models we ship only have a dynamic batch).
    * ONNX shape inference (with data propagation) re-derives all intermediate and output
      shapes; ``Shape`` nodes with static inputs are folded into constants.
    * Output dims that inference cannot resolve are taken from ``expected_outputs`` (if
      given) or keep their original symbolic name (e.g. the detector's number of detections,
      which is genuinely data dependent).

    If nothing needs to change, ``src`` is copied byte-for-byte. Returns a summary dict
    ``{"changed": bool, "input": [...], "outputs": {...}, "folded_shape_nodes": int}``.
    """
    import onnx
    from onnx import shape_inference

    src, dst = Path(src), Path(dst)
    model = onnx.load(str(src))
    g = model.graph
    init_names = {t.name for t in g.initializer}
    real_inputs = [vi for vi in g.input if vi.name not in init_names]
    if len(real_inputs) != 1:
        raise ModelFetchError(f"{src.name}: expected one graph input, found {len(real_inputs)}")

    changed = False
    for vi in real_inputs:
        for k, d in enumerate(_dims(vi)):
            if d.HasField("dim_value") and d.dim_value > 0:
                continue
            if k == 0:
                d.ClearField("dim_param")
                d.dim_value = batch
                changed = True
            else:
                raise ModelFetchError(
                    f"{src.name}: input {vi.name!r} dim {k} is dynamic ({d.dim_param!r}); "
                    "only a dynamic batch dimension can be made static")
    in_shape = _static_shape(real_inputs[0])
    if expected_input is not None and in_shape != list(expected_input):
        raise ModelFetchError(
            f"{src.name}: input shape {in_shape} does not match the catalogue {list(expected_input)}")

    # Do the outputs need anything? (any non-concrete dim)
    orig_out: dict[str, list[tuple[int | None, str]]] = {}
    symbolic_outputs = False
    for o in g.output:
        orig_out[o.name] = [(int(d.dim_value) if d.HasField("dim_value") else None,
                             d.dim_param) for d in _dims(o)]
        if any(v is None for v, _ in orig_out[o.name]):
            symbolic_outputs = True
    has_shape_nodes = any(n.op_type == "Shape" for n in g.node)

    folded = 0
    resolved = 0  # output dims that went from symbolic to concrete
    if changed or symbolic_outputs or has_shape_nodes:
        work = model
        # Forget symbolic dims; inference fills them back in with concrete values.
        for o in work.graph.output:
            for d in _dims(o):
                if not (d.HasField("dim_value") and d.dim_value > 0):
                    d.ClearField("dim_param")
                    d.ClearField("dim_value")
        del work.graph.value_info[:]
        work = shape_inference.infer_shapes(work, check_type=False, strict_mode=False,
                                            data_prop=True)
        folded = _fold_static_shape_nodes(work)
        if folded:
            del work.graph.value_info[:]
            work = shape_inference.infer_shapes(work, check_type=False, strict_mode=False,
                                                data_prop=True)
        for o in work.graph.output:
            exp = (expected_outputs or {}).get(o.name)
            orig = orig_out.get(o.name, [])
            for k, d in enumerate(_dims(o)):
                was_static = k < len(orig) and orig[k][0] is not None
                if d.HasField("dim_value") and d.dim_value > 0:
                    if exp is not None and int(d.dim_value) != int(exp[k]):
                        raise ModelFetchError(
                            f"{src.name}: output {o.name!r} dim {k} = {d.dim_value}, "
                            f"expected {exp[k]}")
                    resolved += 0 if was_static else 1
                    continue
                if exp is not None:
                    d.ClearField("dim_param")
                    d.dim_value = int(exp[k])
                    resolved += 0 if was_static else 1
                else:
                    d.dim_param = orig[k][1] if k < len(orig) and orig[k][1] else f"{o.name}_dim_{k}"
        if changed or folded or resolved:
            model = work
            changed = True

    if not changed:
        # (the in-memory model may have been touched by the attempt above; the file is not)
        out_shapes = {name: [v if v is not None else p for v, p in dims]
                      for name, dims in orig_out.items()}
        shutil.copyfile(src, dst)
    else:
        out_shapes = {o.name: [int(d.dim_value) if d.HasField("dim_value") else d.dim_param
                               for d in _dims(o)] for o in model.graph.output}
        meta = {p.key: p for p in model.metadata_props}
        for key, value in (("kifive.static_batch", str(batch)),
                           ("kifive.converted_by", "kifive_hub.models.make_static")):
            if key in meta:
                meta[key].value = value
            else:
                p = model.metadata_props.add()
                p.key, p.value = key, value
        onnx.checker.check_model(model)
        onnx.save(model, str(dst))
    return {"changed": changed, "input": in_shape, "outputs": out_shapes,
            "folded_shape_nodes": folded}


def verify_onnx(path: Path | str, *, expected_input: Sequence[int],
                expected_outputs: dict[str, Sequence[int]] | None = None,
                reference: Path | str | None = None, kind: str = "pose",
                atol: float = 1e-4, rtol: float = 1e-4) -> dict:
    """Load ``path`` with ONNX Runtime (CPU) and check it.

    * The input must be static and equal ``expected_input``.
    * The model is run on a deterministic test input (random normal for pose models, a
      mid-grey noisy image in 0..255 for the detector); output shapes must equal
      ``expected_outputs`` where given.
    * With ``reference`` (the original model), the same input is run through it and the
      outputs must agree within ``atol + rtol*|ref|``.

    Returns ``{"input": [...], "outputs": {name: shape}, "max_abs_diff": float | None}``.
    Raises :class:`ModelFetchError` on any mismatch.
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise ModelFetchError(f"{Path(path).name}: expected one input, found {len(inputs)}")
    ishape = inputs[0].shape
    if not all(isinstance(d, int) for d in ishape) or list(ishape) != list(expected_input):
        raise ModelFetchError(
            f"{Path(path).name}: ONNX Runtime sees input shape {ishape}, expected {list(expected_input)}")
    for o in sess.get_outputs():
        exp = (expected_outputs or {}).get(o.name)
        if exp is not None and list(o.shape) != list(exp):
            raise ModelFetchError(
                f"{Path(path).name}: declared output {o.name} shape {o.shape}, expected {list(exp)}")

    rng = np.random.default_rng(1234)
    if kind == "det":
        x = np.clip(114.0 + 40.0 * rng.standard_normal(ishape), 0, 255).astype(np.float32)
    else:
        x = rng.standard_normal(ishape).astype(np.float32)
    outs = sess.run(None, {inputs[0].name: x})
    names = [o.name for o in sess.get_outputs()]
    got_shapes = {n: list(v.shape) for n, v in zip(names, outs)}
    for n, exp in (expected_outputs or {}).items():
        if got_shapes.get(n) != list(exp):
            raise ModelFetchError(
                f"{Path(path).name}: output {n} has shape {got_shapes.get(n)}, expected {list(exp)}")

    max_diff: float | None = None
    if reference is not None:
        ref = ort.InferenceSession(str(reference), so, providers=["CPUExecutionProvider"])
        ref_outs = ref.run(names, {ref.get_inputs()[0].name: x})
        max_diff = 0.0
        for n, a, b in zip(names, outs, ref_outs):
            if a.shape != b.shape:
                raise ModelFetchError(f"{Path(path).name}: output {n} shape {a.shape} != "
                                      f"original {b.shape}")
            if a.dtype.kind == "f":
                diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                if not np.all(diff <= atol + rtol * np.abs(b.astype(np.float64))):
                    raise ModelFetchError(
                        f"{Path(path).name}: output {n} differs from the original model "
                        f"(max abs diff {float(diff.max()):.3g})")
                max_diff = max(max_diff, float(diff.max()) if diff.size else 0.0)
            elif not np.array_equal(a, b):
                raise ModelFetchError(f"{Path(path).name}: output {n} differs from the original")
    return {"input": list(ishape), "outputs": got_shapes, "max_abs_diff": max_diff}


# --------------------------------------------------------------------------------------------
# meta.json
# --------------------------------------------------------------------------------------------


def build_meta(spec: ModelSpec, det_spec: ModelSpec, pose_path: Path, det_path: Path) -> dict:
    """The ``meta.json`` object of SPEC 5.2 (key order as in the spec)."""
    return {
        "id": spec.id,
        "name": spec.name,
        "layout_id": spec.layout_id,
        "num_kpts": spec.num_kpts,
        "pose": {
            "file": "pose.onnx",
            "sha256": sha256_file(pose_path),
            "size": pose_path.stat().st_size,
            "input_w": spec.input_w,
            "input_h": spec.input_h,
            "simcc_split_ratio": float(spec.simcc_split_ratio),
            "mean": [float(v) for v in spec.mean],
            "std": [float(v) for v in spec.std],
            "color": spec.color,
            "bbox_padding": float(spec.bbox_padding),
        },
        "det": {
            "file": "det.onnx",
            "sha256": sha256_file(det_path),
            "size": det_path.stat().st_size,
            "type": det_spec.det_type,
            "input_w": det_spec.input_w,
            "input_h": det_spec.input_h,
            "color": det_spec.color,
            "pad_value": int(det_spec.pad_value),
            "score_threshold": float(det_spec.score_threshold),
            "person_label": int(det_spec.person_label),
        },
    }


def load_meta(path: Path | str) -> dict:
    """Read ``meta.json`` from a model directory (or the file itself)."""
    p = Path(path)
    if p.is_dir():
        p = p / "meta.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _is_complete(mdir: Path, model_id: str) -> bool:
    """A model dir is complete when meta.json parses, names this id, and both ONNX files exist
    with the recorded sizes."""
    try:
        meta = load_meta(mdir)
        if meta.get("id") != model_id:
            return False
        for key in ("pose", "det"):
            f = mdir / meta[key]["file"]
            if f.stat().st_size != int(meta[key]["size"]):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


# --------------------------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------------------------


def _convert(spec: ModelSpec, zip_path: Path, work: Path, out_name: str,
             progress: ProgressFn | None, verify: bool) -> dict:
    """Extract + make static + verify one model into ``work/out_name``."""
    label = spec.kind
    raw = work / f"{out_name}.src"
    _report(progress, f"extract {label}", 0, 1)
    _extract_member(zip_path, spec.zip_member, raw)
    _report(progress, f"extract {label}", 1, 1)

    _report(progress, f"convert {label}", 0, 1)
    out = work / out_name
    summary = make_static(raw, out, batch=1, expected_input=spec.input_shape,
                          expected_outputs=spec.output_shapes())
    _report(progress, f"convert {label}", 1, 1)
    if verify:
        _report(progress, f"verify {label}", 0, 1)
        summary["verify"] = verify_onnx(out, expected_input=spec.input_shape,
                                        expected_outputs=spec.output_shapes(),
                                        reference=raw if summary["changed"] else None,
                                        kind=spec.kind)
        _report(progress, f"verify {label}", 1, 1)
    summary["source_onnx_sha256"] = sha256_file(raw)
    raw.unlink()
    return summary


def fetch_spec(spec: ModelSpec, det_spec: ModelSpec, data_dir: Path | str, *,
               force: bool = False, progress: ProgressFn | None = None,
               cache_dir: Path | str | None = None, verify: bool = True) -> Path:
    """:func:`fetch` for an explicit :class:`ModelSpec` (used by tests and tools)."""
    if spec.kind != "pose" or det_spec.kind != "det":
        raise ValueError("fetch_spec needs a pose spec and a detector spec")
    _check_model_id(spec.id)
    data_dir = Path(data_dir)
    root = models_root(data_dir)
    final = root / spec.id
    if not force and _is_complete(final, spec.id):
        _report(progress, "done", 1, 1)
        return final

    cache = resolve_cache_dir(data_dir, cache_dir)
    pose_zip = _ensure_zip(spec, cache, progress)
    det_zip = _ensure_zip(det_spec, cache, progress)

    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".tmp-{spec.id}-", dir=root))
    try:
        pose_info = _convert(spec, pose_zip, work, "pose.onnx", progress, verify)
        det_info = _convert(det_spec, det_zip, work, "det.onnx", progress, verify)
        source = {
            "fetched_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pose": {"url": spec.url, "zip_sha256": spec.zip_sha256 or sha256_file(pose_zip),
                     "member": spec.zip_member, **_jsonable(pose_info)},
            "det": {"url": det_spec.url,
                    "zip_sha256": det_spec.zip_sha256 or sha256_file(det_zip),
                    "member": det_spec.zip_member, **_jsonable(det_info)},
        }
        _write_json_atomic(work / "source.json", source)
        _write_json_atomic(work / "meta.json",
                           build_meta(spec, det_spec, work / "pose.onnx", work / "det.onnx"))
        # Swap into place. The old directory (if any) is moved aside first so that a reader
        # never sees a half-written model.
        old: Path | None = None
        if final.exists():
            old = Path(tempfile.mkdtemp(prefix=f".old-{spec.id}-", dir=root))
            os.replace(final, old / spec.id)
        os.replace(work, final)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    _report(progress, "done", 1, 1)
    return final


def _jsonable(d: dict) -> dict:
    return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def fetch(model_id: str, data_dir: Path | str, force: bool = False,
          progress: ProgressFn | None = None, *, cache_dir: Path | str | None = None,
          verify: bool = True) -> Path:
    """Make model ``model_id`` available under ``<data_dir>/models/<model_id>`` and return
    that directory (containing ``meta.json``, ``pose.onnx``, ``det.onnx``).

    Without ``force`` an already complete model directory is returned as is. Source zips are
    taken from / stored in :func:`resolve_cache_dir` (``KIFIVE_MODEL_CACHE``). With
    ``verify`` (default) the converted models are run with ONNX Runtime and compared with
    the originals.
    """
    try:
        spec = CATALOG[model_id]
    except KeyError:
        raise KeyError(f"unknown model id {model_id!r}; known: {', '.join(CATALOG)}") from None
    return fetch_spec(spec, DETECTOR, data_dir, force=force, progress=progress,
                      cache_dir=cache_dir, verify=verify)


# --------------------------------------------------------------------------------------------
# Local store
# --------------------------------------------------------------------------------------------


def list_local(data_dir: Path | str) -> list[dict]:
    """``meta.json`` objects of all complete local models (catalogue order first, then any
    other ids alphabetically). Quantized variants (``meta["base_id"]``, made by
    :func:`kifive_hub.quantize.quantize`) are listed right after their base model."""
    root = models_root(data_dir)
    if not root.is_dir():
        return []
    found: dict[str, dict] = {}
    for d in root.iterdir():
        if not d.is_dir() or d.name.startswith(".") or not _MODEL_ID_RE.match(d.name):
            continue
        if not _is_complete(d, d.name):
            continue
        found[d.name] = load_meta(d)
    order = {mid: i for i, mid in enumerate(CATALOG)}
    prec_rank = {p: i for i, p in enumerate(PRECISIONS)}

    def key(mid: str) -> tuple:
        meta = found[mid]
        base = meta.get("base_id")
        if not isinstance(base, str) or not base:
            base = mid
        prec = meta.get("precision", "fp32")
        rank = 0 if base == mid else 1 + prec_rank.get(prec, len(prec_rank))
        return (order.get(base, len(order)), base, rank, mid)

    return [found[k] for k in sorted(found, key=key)]


def index_json(data_dir: Path | str) -> dict:
    """The ``GET /models/index.json`` document: ``{"models": [<meta.json objects>]}``."""
    return {"models": list_local(data_dir)}


def model_file(data_dir: Path | str, model_id: str, filename: str) -> Path | None:
    """Path of a servable model file, or ``None`` if the id / file name is not valid or the
    model is not (completely) present. Safe against path traversal: only the ids of complete
    local models and the names in :data:`MODEL_FILES` are accepted."""
    if not _MODEL_ID_RE.match(model_id) or filename not in MODEL_FILES:
        return None
    d = models_root(data_dir) / model_id
    if not _is_complete(d, model_id):
        return None
    p = d / filename
    return p if p.is_file() else None


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _default_data_dir() -> Path:
    """The hub's data dir: ``$KIFIVE_DATA_DIR``, else ``~/.kifive`` (SPEC 5.2 models live there)."""
    from .config import resolve_data_dir   # local: config imports this module

    return resolve_data_dir(None)


def missing_dependency_message(e: ImportError) -> str:
    """User-facing text for an ImportError of one of the hub's model packages."""
    name = getattr(e, "name", None) or str(e)
    return (f"the Python package {name!r} is missing or broken: reinstall the hub "
            "(pip install -e hub, or pip install onnx 'onnxruntime>=1.30')")


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


class _CliProgress:
    """Progress printer for the CLI (single updating line on a TTY)."""

    def __init__(self, stream: Any = None) -> None:
        self.stream = stream or sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._last_stage = ""
        self._last_pct = -1

    def __call__(self, stage: str, done: int, total: int | None) -> None:
        if stage.startswith("download"):
            pct = int(100 * done / total) if total else -1
            if self.tty:
                tot = _human(total) if total else "?"
                self.stream.write(f"\r  {stage}: {_human(done)} / {tot}"
                                  + (f" ({pct}%)" if pct >= 0 else "") + "   ")
                if total and done >= total:
                    self.stream.write("\n")
            elif stage != self._last_stage or (pct >= 0 and pct // 10 != self._last_pct // 10):
                self.stream.write(f"  {stage}: {_human(done)}"
                                  + (f" / {_human(total)}" if total else "") + "\n")
            self._last_pct = pct
        elif done == 0 and stage != self._last_stage:
            self.stream.write(f"  {stage} ...\n")
        self._last_stage = stage
        self.stream.flush()


def cli_main(argv: Sequence[str] | None = None, data_dir: Path | str | None = None) -> int:
    """``kifive-hub models`` sub-command.

    ``list [--json]`` shows the catalogue and which models are present locally;
    ``fetch [ids...] [--all] [--force] [--cache-dir DIR] [--no-verify]`` fetches models (the
    default model when no id is given);
    ``quantize <base_id> [--images DIR] [--samples N] [--eval N] [--weight-type uint8|int8]
    [--upright DEG] [--seed S] [--force] [--cache-dir DIR] [--htp-check [SOCS]]
    [--htp-eval N]`` makes the a16w8 QDQ variant ``<base_id>-a16w8`` for the phone NPU
    (:func:`kifive_hub.quantize.quantize`). The data dir is ``--data-dir``, else the
    ``data_dir`` argument (the app passes its configured data dir), else ``$KIFIVE_DATA_DIR``,
    else ``~/.kifive`` (the hub's default). Returns a process exit code; 2 with a hint when onnx /
    onnxruntime cannot be imported.
    """
    parser = argparse.ArgumentParser(prog="kifive-hub models",
                                     description="Manage the 2D keypoint models served to phones.")
    parser.add_argument("--data-dir", type=Path, default=None, help="hub data directory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="show the catalogue and the local models")
    p_list.add_argument("--json", action="store_true", help="print index.json instead")
    p_fetch = sub.add_parser("fetch", help="download + convert models")
    p_fetch.add_argument("ids", nargs="*", help=f"model ids (default: {DEFAULT_MODEL_ID})")
    p_fetch.add_argument("--all", action="store_true", help="fetch every catalogue model")
    p_fetch.add_argument("--force", action="store_true", help="re-convert even if present")
    p_fetch.add_argument("--cache-dir", type=Path, default=None,
                         help="zip cache directory (default: $KIFIVE_MODEL_CACHE or "
                              "<data-dir>/model-cache)")
    p_fetch.add_argument("--no-verify", action="store_true",
                         help="skip the ONNX Runtime comparison with the original model")
    p_q = sub.add_parser(
        "quantize", help="make the a16w8 (QDQ) variant of a model for the phone NPU",
        description="Quantize a pose model to uint16 activations / 8-bit weights (QDQ) for "
                    "ONNX Runtime's QNN HTP backend. Writes <data-dir>/models/<base_id>-a16w8 "
                    "(pose.onnx, det.onnx, meta.json with the held-out accuracy in "
                    "'quant_eval').")
    p_q.add_argument("base_id", help="fp32 model to quantize (fetched first if missing)")
    p_q.add_argument("--images", type=Path, default=None,
                     help="directory of JPEG/PNG images showing people (calibration frames, "
                          "phone snapshots); default / fallback: the demo images inside the "
                          "cached model zips, augmented")
    p_q.add_argument("--samples", type=int, default=None,
                     help="number of calibration crops (default 200)")
    p_q.add_argument("--eval", type=int, default=None, dest="num_eval",
                     help="number of held-out crops for the accuracy report (default 48)")
    p_q.add_argument("--weight-type", choices=("uint8", "int8"), default=None,
                     help="weight type, per-channel for Conv (default uint8; int8 = symmetric)")
    p_q.add_argument("--upright", type=float, default=None,
                     help="upright rotation (deg, SPEC 4.7) of the person in all --images; "
                          "default: detected per image from 0/90/180/270")
    p_q.add_argument("--seed", type=int, default=None, help="augmentation seed (default 0)")
    p_q.add_argument("--force", action="store_true",
                     help="re-quantize even if an up-to-date variant exists")
    p_q.add_argument("--cache-dir", type=Path, default=None,
                     help="zip cache (base model fetch + demo images; default: "
                          "$KIFIVE_MODEL_CACHE or <data-dir>/model-cache)")
    p_q.add_argument("--htp-check", nargs="?", const="30,43", default=None, metavar="SOCS",
                     help="also compile the result for the Hexagon HTP of these QNN soc_model "
                          "ids (default 30,43 = v68 Snapdragon 888, v73 8 Gen 2); needs the "
                          "onnxruntime-qnn wheel (pip install -e 'hub[qnn]')")
    p_q.add_argument("--htp-eval", type=int, default=None, metavar="N",
                     help="with --htp-check: also run N held-out crops on the x86 HTP "
                          "simulator per SoC (slow, ~4 s per crop)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ddir = Path(args.data_dir or data_dir or _default_data_dir())
    try:
        return _cli_run(args, ddir, sys.stdout)
    except ImportError as e:
        sys.stderr.write(f"error: {missing_dependency_message(e)}\n")
        return 2


def _cli_run(args: argparse.Namespace, ddir: Path, out: Any) -> int:

    if args.cmd == "quantize":
        return _cli_quantize(args, ddir, out)

    if args.cmd == "list":
        local = {m["id"]: m for m in list_local(ddir)}
        if args.json:
            out.write(json.dumps({"models": list(local.values())}, indent=2) + "\n")
            return 0
        out.write(f"models in {models_root(ddir)}:\n")
        out.write(f"  {'id':<{_ID_W}} {'layout':<7} {'input':<8} {'local':<10} name\n")
        for mid, spec in CATALOG.items():
            m = local.get(mid)
            status = _human(m["pose"]["size"]) if m else "-"
            mark = "*" if mid == DEFAULT_MODEL_ID else " "
            out.write(f"{mark} {mid:<{_ID_W}} {spec.layout_id:<7} "
                      f"{spec.input_w}x{spec.input_h:<4} {status:<10} {spec.name}\n")
        for mid, m in local.items():
            if mid not in CATALOG:
                out.write(f"  {mid:<{_ID_W}} {m.get('layout_id', '?')!s:<7} "
                          f"{m['pose']['input_w']}x{m['pose']['input_h']:<4} "
                          f"{_human(m['pose']['size']):<10} {m.get('name', '')} "
                          f"{_variant_note(m)}\n")
        out.write("(* = default; fetch with: kifive-hub models fetch <id>; "
                  "NPU variant: kifive-hub models quantize <id>)\n")
        return 0

    ids: list[str] = list(CATALOG) if args.all else (args.ids or [DEFAULT_MODEL_ID])
    unknown = [i for i in ids if i not in CATALOG]
    if unknown:
        sys.stderr.write(f"unknown model id(s): {', '.join(unknown)}; "
                         f"known: {', '.join(CATALOG)}\n")
        for i in unknown:
            base, prec = split_variant_id(i)
            if prec != "fp32" and base in CATALOG:
                sys.stderr.write(f"  {i} is a quantized variant: "
                                 f"kifive-hub models quantize {base}\n")
        return 2
    rc = 0
    for mid in ids:
        out.write(f"fetching {mid} ...\n")
        out.flush()
        try:
            d = fetch(mid, ddir, force=args.force, progress=_CliProgress(),
                      cache_dir=args.cache_dir, verify=not args.no_verify)
        except (ModelFetchError, OSError, ValueError) as e:
            sys.stderr.write(f"error: {mid}: {e}\n")
            rc = 1
            continue
        meta = load_meta(d)
        out.write(f"  ok: {d} (pose {_human(meta['pose']['size'])}, "
                  f"sha256 {meta['pose']['sha256'][:12]}...)\n")
    return rc


#: Width of the id column of ``models list`` (fits "rtmpose-m-halpe26-a16w8").
_ID_W = 24
#: ``models quantize`` warns when the held-out median / p95 keypoint difference to fp32
#: (model-input pixels) exceeds these.
_QUANT_WARN_MEDIAN_PX = 1.0
_QUANT_WARN_P95_PX = 5.0


def _variant_note(meta: dict) -> str:
    """List annotation of a model that is not in the catalogue."""
    base = meta.get("base_id")
    if not base:
        return "(not in catalogue)"
    note = f"({meta.get('precision', '?')} of {base}"
    ev = meta.get("quant_eval")
    if isinstance(ev, dict) and "median_px" in ev and "p95_px" in ev:
        note += f"; held-out error median {ev['median_px']:.2f} px, p95 {ev['p95_px']:.2f} px"
    return note + ")"


def _cli_quantize(args: argparse.Namespace, ddir: Path, out: Any) -> int:
    """``kifive-hub models quantize``: see :func:`kifive_hub.quantize.quantize`."""
    from . import quantize as q  # local import: quantize imports this module

    kwargs: dict[str, Any] = {}
    for name, key in (("samples", "num_samples"), ("num_eval", "num_eval"),
                      ("weight_type", "weight_type"), ("upright", "upright_deg"),
                      ("seed", "seed")):
        value = getattr(args, name)
        if value is not None:
            kwargs[key] = value
    if args.htp_check:
        kwargs["htp_socs"] = [s.strip() for s in str(args.htp_check).split(",") if s.strip()]
        if args.htp_eval is not None:
            kwargs["htp_eval_crops"] = args.htp_eval
    try:
        vid = variant_id(args.base_id)
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    out.write(f"quantizing {args.base_id} -> {vid} ...\n")
    out.flush()
    try:
        d = q.quantize(args.base_id, ddir, images=args.images, force=args.force,
                       cache_dir=args.cache_dir, progress=_CliProgress(), **kwargs)
    except KeyError as e:
        sys.stderr.write(f"error: {e.args[0] if e.args else e}\n")
        return 2
    except (q.QuantizeError, ModelFetchError, OSError, ValueError) as e:
        sys.stderr.write(f"error: {args.base_id}: {e}\n")
        return 1
    meta = load_meta(d)
    ev = meta.get("quant_eval", {})
    out.write(f"  ok: {d} (pose {_human(meta['pose']['size'])}, "
              f"sha256 {meta['pose']['sha256'][:12]}...)\n")
    if ev:
        med, p95 = ev.get("median_px"), ev.get("p95_px")
        out.write(f"  held-out keypoint difference to fp32 ({ev.get('crops')} crops, "
                  f"{ev.get('split')}): median {med if med is not None else float('nan'):.3f} "
                  f"px, p95 {p95 if p95 is not None else float('nan'):.3f} px in "
                  "model-input pixels\n")
        if (med is not None and med > _QUANT_WARN_MEDIAN_PX) or \
                (p95 is not None and p95 > _QUANT_WARN_P95_PX):
            sys.stderr.write(
                f"warning: {d.name} differs noticeably from the fp32 model; use it only "
                "where fp32 cannot run (HTP v68: Snapdragon 888 / 778G) and prefer "
                f"{args.base_id} (fp16 on the HTP) on v69 and newer\n")
    try:
        source = json.loads((d / "source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        source = {}
    calib = source.get("calibration", {})
    if calib.get("fallback_reason"):
        sys.stderr.write(f"warning: {calib['fallback_reason']}\n")
    rc = 0
    for soc, r in (source.get("htp") or {}).items():
        if r.get("ok"):
            line = (f"  HTP soc {soc} ({r.get('htp_arch', '?')}): compiled, context "
                    f"{_human(r.get('context_bytes', 0))} in {r.get('seconds', 0):.1f} s")
            if r.get("sim_eval"):
                se = r["sim_eval"]
                line += (f"; simulator vs fp32 CPU: median {se['median_px']:.3f} px, "
                         f"p95 {se['p95_px']:.3f} px ({se['crops']} crops)")
            out.write(line + "\n")
        elif r.get("skipped"):
            out.write(f"  HTP soc {soc}: not checked ({r.get('error')})\n")
        else:
            out.write(f"  HTP soc {soc} ({r.get('htp_arch', '?')}): FAILED: {r.get('error')}\n")
            rc = 1
    return rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(cli_main())
