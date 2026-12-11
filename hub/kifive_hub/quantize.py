"""Quantized (a16w8 QDQ) variants of the pose models for the phone NPU (SPEC 5.2).

``kifive-hub models quantize <base_id>`` turns a fetched fp32 top-down SimCC pose model into
the variant ``<base_id>-a16w8``::

    <data_dir>/models/<base_id>-a16w8/
        pose.onnx     QDQ model: uint16 activations, 8-bit weights (per-channel for Conv),
                      same input/output names, types and static shapes as the base model
        det.onnx      copied byte for byte from the base model (the detector stays fp32)
        meta.json     the base's meta.json with the new id/name/sha256/size plus
                      "precision": "a16w8", "base_id" and "quant_eval" (held-out accuracy)
        source.json   provenance: recipe, calibration data summary, software versions, HTP
                      compile results (not served)

Why: HTP v68 (Snapdragon 888 / 778G) has no fp16 unit and cannot finalize the fp32 graph;
the QDQ model compiles there and is smaller (33 MB vs 129 MB) and faster everywhere
(docs/research/ort-qnn-android.md 3.3, 4.3).

Recipe (:func:`quantize_onnx`; verified with onnxruntime 1.30 and 1.32, research 4.3):

1. :func:`fold_constants`, ``onnxruntime.quantization.shape_inference.quant_pre_process``
   (ORT basic graph optimisation + ONNX shape inference), :func:`fold_constants` again.
   Required: a Resize ``scales`` input left as a ``Constant`` node gets Q/DQ'd and the HTP
   compile fails (research "bug 2"); ORT 1.30's pre-processing leaves it as a node on the
   hub's static models (1.32 folds it), the own folding makes this version independent.
   Symbolic shape inference is skipped: the models are fully static (and ORT 1.30's fails
   on them), and onnxruntime >= 1.32 no longer installs sympy.
2. Strip ``metadata_props`` before ``qnn_preprocess_model`` (onnxruntime 1.30 crashes on
   them, research "bug 1"), then ``qnn_preprocess_model`` (QNN fusions; a no-op for RTMW).
3. ``get_qnn_qdq_config(activation_type=QUInt16, weight_type=QUInt8, per_channel=True)`` +
   ``quantize_static`` with MinMax calibration on real person crops.
4. If int32 biases had to be clipped (uint8 weights only), a second pass (re-using the
   calibration cache) quantizes just those weights as symmetric int8, for which ORT widens
   the weight scale until the bias fits.

Deviations from the research recipe (which used ``per_channel=False`` and random
calibration data, and never measured accuracy), measured on RTMW-m (median / p95 keypoint
difference to fp32 in the 192x256 crop):

* per-tensor uint8 weights: 24 px / 101 px (SimCC SQNR 3 dB): unusable, because the
  depth-wise convolutions with folded batch-norm have per-channel weight ranges that differ
  by orders of magnitude;
* per-channel uint8 weights: 0.29 px / 1.1 px; the remaining error is dominated by four
  1x1 channel-attention convs (``backbone.stage*.attention.fc``) whose int32 bias overflows
  and is clipped;
* per-channel uint8 + the int8 bias fix (step 4, the default): 0.18 px / 0.7 px; all-int8
  symmetric per-channel weights (``weight_type="int8"``) are about the same.

The result compiles 100 % to HTP v68 and v73 (onnxruntime-qnn 2.9.0 / QAIRT 2.53), and the
x86_64 QNN HTP backend's host emulation reproduces the ONNX Runtime CPU numbers.

Known limit: RTMPose-m Halpe-26 is more sensitive to 8-bit weights (held-out median
~2 px, p95 ~12 px; int8 symmetric weights are about the same). 16-bit weights make it
lossless but do not compile for HTP v68 (Conv/MatMul with int16 weights are rejected there;
v73 accepts them), so they are not offered. ``models quantize`` prints a warning when the
held-out difference is that large: such a variant is for v68 phones only.

Calibration data (never random noise): person crops made exactly like the phone makes them
(:mod:`kifive_hub.pose2d`: YOLOX detector box or tracker box from the fp32 keypoints,
mmpose centre/scale with padding 1.25, ``get_warp_matrix`` with the upright rotation,
bilinear sampling, RGB mean/std normalisation) from user-supplied images (calibration frames,
phone snapshots; the upright rotation of each image is detected automatically from
0/90/180/270 unless given), or as a fallback from the demo images inside the cached model
zips. The first crops of every person are the exact phone crops; the rest are augmented
(:class:`Augment`: box scale/aspect/shift, rotation around the upright angle, horizontal
flips, brightness/contrast/gamma/white balance, sensor noise, blur).

Accuracy report (``meta.json`` ``"quant_eval"``): fp32 and a16w8 run on ONNX Runtime CPU
over held-out crops (other images when there are at least two user images with people,
otherwise independently drawn augmentations), both decoded like the phone
(:func:`kifive_hub.pose2d.decode_simcc` with sub-bin refinement); keypoint differences are
measured in model-input ("crop") pixels.

Optional HTP check (needs the ``onnxruntime-qnn`` wheel, Linux x86_64 / Windows): compile
the QDQ model ahead of time for given QNN ``soc_model`` ids with
``session.disable_cpu_ep_fallback=1`` (i.e. 100 % on HTP) and, optionally, run held-out
crops through the host emulation of the HTP backend.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import models, pose2d
from .models import ProgressFn

__all__ = [
    "QuantizeError",
    "Augment",
    "CropParams",
    "ImageItem",
    "Person",
    "CropPlan",
    "DEFAULT_NUM_SAMPLES",
    "DEFAULT_NUM_EVAL",
    "DEFAULT_HTP_SOCS",
    "HTP_ARCH_BY_SOC",
    "quantize",
    "quantize_onnx",
    "fold_constants",
    "image_items_from_dir",
    "demo_image_items",
    "load_image",
    "find_persons",
    "upright_score",
    "crop_tensor",
    "plan_crops",
    "render_crops",
    "simcc_keypoint_errors",
    "evaluate",
    "htp_available",
    "compile_for_htp",
    "run_on_htp",
]

#: Default number of calibration crops.
DEFAULT_NUM_SAMPLES = 200
#: Default number of held-out crops for the accuracy report.
DEFAULT_NUM_EVAL = 48
#: QNN ``soc_model`` ids checked by ``--htp-check`` without an argument: v68 (Snapdragon
#: 888, the reason the variant exists) and v73 (8 Gen 2).
DEFAULT_HTP_SOCS: tuple[str, ...] = ("30", "43")
#: QNN ``soc_model`` -> HTP architecture (research section 4.5, plugin ``soc_table.h``).
HTP_ARCH_BY_SOC: dict[str, str] = {
    "30": "v68", "34": "v68", "35": "v68", "37": "v68",
    "36": "v69", "42": "v69",
    "43": "v73", "60": "v73", "68": "v73", "70": "v73", "86": "v73",
    "57": "v75",
    "69": "v79",
    "87": "v81", "88": "v81", "94": "v81",
    "103": "v85", "113": "v85",
}

#: Image file extensions read from ``--images`` directories (searched recursively).
IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
#: At most this many images are used (evenly sub-sampled in name order beyond that).
MAX_IMAGES = 400
#: Larger images are downscaled (INTER_AREA) so that their longer side is at most this.
MAX_IMAGE_SIDE = 2560
#: At most this many people are taken from one image (highest detector scores first).
MAX_PERSONS_PER_IMAGE = 4
#: A detection counts as a person when the fp32 model's mean confidence of the body
#: keypoints (first 17) on it is at least this.
MIN_PERSON_CONF = 0.3
#: Keypoints with an fp32 confidence of at least this form the "confident" subset of the
#: accuracy report (= the phone's tracker threshold, SPEC 4.7 step 3).
EVAL_CONF = 0.3
#: Fraction of the user images (with people) held out for the accuracy report.
EVAL_IMAGE_FRACTION = 0.2

_RECIPE_VERSION = 1
_UPRIGHT_CANDIDATES = (0.0, 90.0, 180.0, 270.0)
_BODY_KPTS = 17


class QuantizeError(RuntimeError):
    """Quantization, calibration-data preparation or verification failed."""


# --------------------------------------------------------------------------------------------
# Augmentation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Augment:
    """Ranges of the random crop augmentations (uniform distributions).

    Geometry (applied to the person box before the mmpose centre/scale step, so the crop is
    still made exactly like the phone makes it, just from a perturbed box):

    * ``scale``: box size multiplier; ``aspect``: extra multiplier of the box height;
    * ``shift``: centre shift along each upright axis, as a fraction of the box size;
    * ``rotation``: +- degrees added to the upright rotation (tilted phone / leaning person).

    Photometry (on the RGB crop in 0..255 before normalisation): horizontal flip with
    probability ``flip_prob``; ``x' = (x - 128) * contrast + 128 + brightness`` with
    per-channel gains ``1 +- color`` (white balance), gamma ``255 (x'/255)^gamma``; with
    probability ``blur_prob`` a 3x3 or 5x5 box blur (defocus, motion, small people); with
    probability ``noise_prob`` Gaussian sensor noise of sigma up to ``noise_sigma``.
    """

    scale: tuple[float, float] = (0.8, 1.3)
    aspect: tuple[float, float] = (0.9, 1.1)
    shift: float = 0.12
    rotation: float = 30.0
    flip_prob: float = 0.5
    brightness: float = 40.0
    contrast: tuple[float, float] = (0.6, 1.4)
    gamma: tuple[float, float] = (0.7, 1.4)
    color: float = 0.12
    blur_prob: float = 0.25
    noise_prob: float = 0.5
    noise_sigma: float = 6.0

    def as_dict(self) -> dict:
        """JSON-friendly copy (tuples become lists)."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class CropParams:
    """One concrete draw of :class:`Augment` (deterministic rendering, independent of the
    order in which crops are rendered)."""

    scale: float = 1.0
    aspect: float = 1.0
    shift: tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0
    flip: bool = False
    brightness: float = 0.0
    contrast: float = 1.0
    gamma: float = 1.0
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    blur: int = 0
    noise_sigma: float = 0.0
    noise_seed: int = 0

    @staticmethod
    def sample(rng: np.random.Generator, aug: Augment) -> "CropParams":
        """Draw parameters from ``aug``'s ranges."""
        u = rng.uniform
        blur = int(rng.choice([3, 5])) if rng.random() < aug.blur_prob else 0
        noise = float(u(0.0, aug.noise_sigma)) if rng.random() < aug.noise_prob else 0.0
        return CropParams(
            scale=float(u(*aug.scale)),
            aspect=float(u(*aug.aspect)),
            shift=(float(u(-aug.shift, aug.shift)), float(u(-aug.shift, aug.shift))),
            rotation=float(u(-aug.rotation, aug.rotation)),
            flip=bool(rng.random() < aug.flip_prob),
            brightness=float(u(-aug.brightness, aug.brightness)),
            contrast=float(u(*aug.contrast)),
            gamma=float(u(*aug.gamma)),
            gains=tuple(float(g) for g in u(1.0 - aug.color, 1.0 + aug.color, 3)),  # type: ignore[arg-type]
            blur=blur,
            noise_sigma=noise,
            noise_seed=int(rng.integers(0, 2**31 - 1)),
        )


# --------------------------------------------------------------------------------------------
# Images and people
# --------------------------------------------------------------------------------------------


@dataclass
class ImageItem:
    """A calibration image: a display name, a loader returning BGR uint8 (already
    downscaled to :data:`MAX_IMAGE_SIDE`), and a fingerprint string for the recipe hash."""

    name: str
    loader: Callable[[], np.ndarray]
    fingerprint: str = ""

    def load(self) -> np.ndarray:
        return self.loader()


@dataclass
class Person:
    """A person found in an image: the detector box, the tracker box built from the fp32
    keypoints (SPEC 4.7 step 3, ``None`` if too few confident keypoints) and the upright
    rotation of the image."""

    image: int
    upright_deg: float
    det_box: pose2d.PersonBox
    track_box: pose2d.PersonBox | None
    body_conf: float

    def box(self, kind: str) -> pose2d.PersonBox:
        return self.track_box if kind == "track" and self.track_box is not None else self.det_box


@dataclass
class CropPlan:
    """One crop to render: person index, which of its boxes, and the augmentation
    (``None`` = the exact phone crop)."""

    person: int
    box: str = "det"  # "det" | "track"
    params: CropParams | None = None


def load_image(data: bytes | Path | str, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Decode an image file (path or encoded bytes) to BGR uint8, honouring EXIF orientation,
    and downscale it (INTER_AREA) so that its longer side is at most ``max_side``."""
    import cv2

    if isinstance(data, (bytes, bytearray, memoryview)):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        label = "<bytes>"
    else:
        label = str(data)
        buf = np.fromfile(str(data), dtype=np.uint8)  # works with non-ASCII paths too
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        raise QuantizeError(f"cannot decode image {label}")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=cv2.INTER_AREA)
    return img


def image_items_from_dir(path: Path | str, max_images: int = MAX_IMAGES) -> list[ImageItem]:
    """Images (:data:`IMAGE_EXTS`, case-insensitive) below ``path``, recursively, sorted by
    relative path; evenly sub-sampled to ``max_images``. Hidden files/directories are
    skipped."""
    root = Path(path)
    if not root.is_dir():
        raise QuantizeError(f"--images: {root} is not a directory")
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and not any(part.startswith(".") for part in p.relative_to(root).parts))
    if len(files) > max_images:
        idx = np.linspace(0, len(files) - 1, max_images).round().astype(int)
        files = [files[i] for i in sorted(set(idx.tolist()))]
    items = []
    for p in files:
        st = p.stat()
        rel = p.relative_to(root).as_posix()
        items.append(ImageItem(name=rel, loader=lambda p=p: load_image(p),
                               fingerprint=f"{rel}:{st.st_size}:{st.st_mtime_ns}"))
    return items


def demo_image_items(cache_dir: Path | str) -> list[ImageItem]:
    """The demo JPEGs inside the cached model zips (mmdeploy SDK ``output_*.jpg`` renderings
    of a real photo, some with the predicted skeleton drawn on top), de-duplicated by
    content, in catalogue order."""
    import zipfile
    from pathlib import PurePosixPath

    cache = Path(cache_dir)
    seen: set[str] = set()
    items: list[ImageItem] = []
    for spec in [models.DETECTOR, *models.CATALOG.values()]:
        zp = cache / spec.zip_name
        if not zp.is_file():
            continue
        try:
            with zipfile.ZipFile(zp) as zf:
                for info in sorted(zf.infolist(), key=lambda i: i.filename):
                    name = PurePosixPath(info.filename).name
                    if info.is_dir() or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    data = zf.read(info)
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    items.append(ImageItem(name=f"{spec.zip_name}:{name}",
                                           loader=lambda d=data: load_image(d),
                                           fingerprint=digest))
        except (OSError, zipfile.BadZipFile):
            continue
    return items


class _ImageSource:
    """Duck-typed image source for :class:`pose2d.TopDownPose2D` (``w``, ``h``,
    ``sample(...)``) that samples through :func:`pose2d.sample_bgr_affine` but only touches
    the image region the output can read (large photos stay cheap)."""

    def __init__(self, img: np.ndarray) -> None:
        self.img = np.asarray(img)
        self.h, self.w = self.img.shape[:2]

    def sample(self, inv: np.ndarray, out_w: int, out_h: int, mean: Sequence[float],
               std: Sequence[float], to_rgb: bool, border: float) -> np.ndarray:
        inv = np.asarray(inv, dtype=np.float64)
        corners = pose2d.apply_affine(inv, np.array(
            [[0.0, 0.0], [out_w - 1.0, 0.0], [0.0, out_h - 1.0], [out_w - 1.0, out_h - 1.0]]))
        # Bilinear taps are floor(x) and floor(x) + 1 for x within the corners' bounds; one
        # extra pixel of margin on each side keeps every in-image tap inside the region, so
        # the result equals sampling the full image.
        x0 = max(0, int(math.floor(corners[:, 0].min())) - 1)
        y0 = max(0, int(math.floor(corners[:, 1].min())) - 1)
        x1 = min(self.w, int(math.ceil(corners[:, 0].max())) + 2)
        y1 = min(self.h, int(math.ceil(corners[:, 1].max())) + 2)
        if x0 >= x1 or y0 >= y1 or (x0 == 0 and y0 == 0 and x1 == self.w and y1 == self.h):
            sub, sub_inv = self.img, inv
        else:
            sub = self.img[y0:y1, x0:x1]
            sub_inv = inv.copy()
            sub_inv[0, 2] -= x0
            sub_inv[1, 2] -= y0
        return pose2d.sample_bgr_affine(sub, sub_inv, out_w, out_h, mean, std, to_rgb,
                                        border=border)


def _body_conf(kpts: np.ndarray) -> float:
    body = np.asarray(kpts, dtype=np.float64)[: min(_BODY_KPTS, len(kpts))]
    return float(body[:, 2].mean()) if len(body) else 0.0


#: COCO body indices (identical in layouts 1 and 2): shoulders, hips, ankles.
_SHOULDERS, _HIPS, _ANKLES = (5, 6), (11, 12), (15, 16)


def _body_up(kpts: np.ndarray, conf: float = 0.3) -> np.ndarray | None:
    """Unit image-space direction from the feet towards the head, from the mid-points of the
    ankles, hips and shoulders (each segment normalised; ``None`` if neither hips->shoulders
    nor ankles->hips is confidently visible)."""
    k = np.asarray(kpts, dtype=np.float64)
    if len(k) <= max(_ANKLES):
        return None

    def mid(pair: tuple[int, int]) -> np.ndarray | None:
        a, b = k[pair[0]], k[pair[1]]
        return 0.5 * (a[:2] + b[:2]) if a[2] >= conf and b[2] >= conf else None

    sh, hp, an = mid(_SHOULDERS), mid(_HIPS), mid(_ANKLES)
    v = np.zeros(2)
    for top, bottom in ((sh, hp), (hp, an)):
        if top is not None and bottom is not None:
            d = top - bottom
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                v += d / n
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def upright_score(kpts: np.ndarray, upright_deg: float) -> float:
    """How well ``upright_deg`` makes the person upright: the cosine between the body's
    feet->head direction (:func:`_body_up`) and the upright frame's "up" (``-e_y``),
    times the mean body-keypoint confidence. RTMW finds the joints anatomically right even
    in a crop turned by 90 or 180 degrees (with high confidence, so confidence alone cannot
    tell the rotation), which makes the body direction a reliable cue (cosine ~0.97 for the
    right quarter turn, <= 0.25 for the others on the demo image)."""
    up = _body_up(kpts)
    if up is None:
        return 0.0
    _, ey = pose2d.upright_axes(upright_deg)
    return float(up @ -ey) * _body_conf(kpts)


def find_persons(pipe: pose2d.TopDownPose2D, img: np.ndarray, upright_deg: float | None = None,
                 *, max_persons: int = MAX_PERSONS_PER_IMAGE,
                 min_conf: float = MIN_PERSON_CONF) -> tuple[float, list[tuple]]:
    """Detect the people in a BGR image with the fp32 pipeline.

    With ``upright_deg=None`` the upright rotation is chosen among 0/90/180/270 (raw sensor
    frames are usually rotated by 90 or 270): for each candidate the best detection is run
    through the pose model and the rotation with the highest :func:`upright_score` wins
    (the first one on ties). Then up to ``max_persons`` detections (highest score first)
    whose mean body-keypoint confidence is at least ``min_conf`` are returned as
    ``(det_box, track_box | None, body_conf)``; ``track_box`` is the phone's tracker box
    built from the fp32 keypoints.

    Returns ``(upright_deg, people)``.
    """
    src = _ImageSource(img)
    thetas = _UPRIGHT_CANDIDATES if upright_deg is None else (float(upright_deg) % 360.0,)
    best_theta, best_q, best_cands = thetas[0], -math.inf, []
    for theta in thetas:
        cands = pipe.detect(src, theta)
        if not cands:
            continue
        top = cands[pose2d.select_detection(cands, None)]
        kpts, _ = pipe.estimate(src, top, theta)
        q = upright_score(kpts, theta) if len(thetas) > 1 else _body_conf(kpts)
        if q > best_q:
            best_theta, best_q, best_cands = theta, q, cands
    people = []
    for cand in sorted(best_cands, key=lambda c: -c.score)[: max(0, int(max_persons))]:
        kpts, _ = pipe.estimate(src, cand, best_theta)
        q = _body_conf(kpts)
        if q < min_conf:
            continue
        people.append((cand, pipe.tracked_box(kpts, best_theta), q))
    return best_theta, people


# --------------------------------------------------------------------------------------------
# Crops
# --------------------------------------------------------------------------------------------


def _box_blur(rgb: np.ndarray, k: int) -> np.ndarray:
    """k x k box blur of a (3, H, W) array with edge replication."""
    import cv2

    hwc = np.ascontiguousarray(rgb.transpose(1, 2, 0), dtype=np.float32)
    return cv2.blur(hwc, (k, k), borderType=cv2.BORDER_REPLICATE).transpose(2, 0, 1)


def crop_tensor(img: np.ndarray, box: pose2d.PersonBox, upright_deg: float,
                params: CropParams | None, meta: dict) -> np.ndarray:
    """Normalised (3, input_h, input_w) float32 model input for a person box.

    With ``params=None`` this is exactly the phone's crop (SPEC 4.7 step 5, as
    :meth:`pose2d.TopDownPose2D.crop`). Otherwise the box is perturbed (scale, aspect,
    shift along the upright axes, extra rotation) before the same centre/scale and warp
    steps, and the RGB crop is augmented photometrically before normalisation."""
    pose = meta["pose"]
    in_w, in_h = int(pose["input_w"]), int(pose["input_h"])
    mean = [float(v) for v in pose["mean"]]
    std = [float(v) for v in pose["std"]]
    to_rgb = str(pose.get("color", "RGB")).upper() == "RGB"
    padding = float(pose.get("bbox_padding", 1.25))
    src = _ImageSource(img)
    p = params
    center = np.asarray(box.center, dtype=np.float64)
    size = np.asarray(box.size, dtype=np.float64)
    theta = float(upright_deg)
    if p is not None:
        ex, ey = pose2d.upright_axes(upright_deg)
        center = center + p.shift[0] * size[0] * ex + p.shift[1] * size[1] * ey
        size = size * np.array([p.scale, p.scale * p.aspect])
        theta += p.rotation
    c, s = pose2d.center_scale(center, size, padding, in_w, in_h)
    inv = pose2d.warp_matrix(c, s, -theta, in_w, in_h, inv=True)
    if p is None:
        return src.sample(inv, in_w, in_h, mean, std, to_rgb, 0.0)

    raw = src.sample(inv, in_w, in_h, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), to_rgb, 0.0)
    x = raw.astype(np.float64)
    if p.flip:
        x = x[:, :, ::-1]
    x = (x - 128.0) * p.contrast + 128.0 + p.brightness
    x = x * np.asarray(p.gains, dtype=np.float64).reshape(3, 1, 1)
    x = 255.0 * (np.clip(x, 0.0, 255.0) / 255.0) ** p.gamma
    if p.blur:
        x = _box_blur(x, int(p.blur)).astype(np.float64)
    if p.noise_sigma > 0:
        x = x + np.random.default_rng(p.noise_seed).normal(0.0, p.noise_sigma, x.shape)
    x = np.clip(x, 0.0, 255.0)
    out = np.empty_like(raw, dtype=np.float32)
    for i in range(3):
        out[i] = (x[i] - mean[i]) / std[i]
    return out


def plan_crops(person_ids: Sequence[int], persons: Sequence[Person], n: int,
               rng: np.random.Generator, aug: Augment, *, exact: bool = True) -> list[CropPlan]:
    """``n`` crops over ``person_ids``: first (with ``exact``) the exact phone crops of each
    person (detector box, then tracker box), evenly thinned if there are more than ``n``;
    then augmented crops cycling over the people (detector or tracker box at random)."""
    if n <= 0 or not person_ids:
        return []
    plans: list[CropPlan] = []
    if exact:
        for pi in person_ids:
            plans.append(CropPlan(pi, "det", None))
            if persons[pi].track_box is not None:
                plans.append(CropPlan(pi, "track", None))
        if len(plans) > n:
            idx = np.linspace(0, len(plans) - 1, n).round().astype(int)
            plans = [plans[i] for i in idx]
    k = 0
    while len(plans) < n:
        pi = person_ids[k % len(person_ids)]
        k += 1
        kind = "track" if persons[pi].track_box is not None and rng.random() < 0.5 else "det"
        plans.append(CropPlan(pi, kind, CropParams.sample(rng, aug)))
    return plans


def render_crops(plans: Sequence[CropPlan], persons: Sequence[Person],
                 images: Sequence[ImageItem], meta: dict) -> np.ndarray:
    """Render planned crops into an ``(n, 3, H, W)`` float32 array, loading each image once."""
    pose = meta["pose"]
    out = np.empty((len(plans), 3, int(pose["input_h"]), int(pose["input_w"])), np.float32)
    by_image: dict[int, list[int]] = {}
    for i, pl in enumerate(plans):
        by_image.setdefault(persons[pl.person].image, []).append(i)
    for img_idx, idxs in by_image.items():
        img = images[img_idx].load()
        for i in idxs:
            pl = plans[i]
            per = persons[pl.person]
            out[i] = crop_tensor(img, per.box(pl.box), per.upright_deg, pl.params, meta)
    return out


# --------------------------------------------------------------------------------------------
# Quantization (the ONNX Runtime recipe)
# --------------------------------------------------------------------------------------------


def _require_ort_quantization() -> Any:
    """Import onnxruntime (>= 1.30) and check its quantization tools are there."""
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
        from onnxruntime.quantization import quantize as _q  # noqa: F401
        from onnxruntime.quantization.execution_providers.qnn import (  # noqa: F401
            get_qnn_qdq_config, qnn_preprocess_model)
        from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: F401
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise QuantizeError("quantization needs onnx and onnxruntime >= 1.30, dependencies of the hub: "
                            "reinstall it (pip install -e hub, or pip install onnx 'onnxruntime>=1.30')") from e
    parts = ort.__version__.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):  # pragma: no cover
        major, minor = 0, 0
    if (major, minor) < (1, 30):
        raise QuantizeError(f"onnxruntime {ort.__version__} is too old for the QNN QDQ "
                            "recipe; need >= 1.30")
    return ort


class _DropRecords(logging.Filter):
    """Drops log records whose message contains one of ``needles`` (ORT's quantization tools
    log advisory warnings on the root logger that do not apply to this recipe)."""

    def __init__(self, needles: Sequence[str]) -> None:
        super().__init__()
        self.needles = tuple(needles)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover
            return True
        return not any(n in msg for n in self.needles)


@contextlib.contextmanager
def _quiet_ort() -> Iterator[None]:
    """Silence ONNX Runtime's C++ warnings (e.g. "Removing initializer") and the Python
    quantizer's advisory warnings that this recipe handles itself (pre-processing advice,
    the automatic opset 11 -> 21 upgrade for 16-bit Q/DQ, clipped int32 biases, which
    :func:`quantize_onnx` detects and fixes). ORT has no getter for the default logger
    severity; it is restored to the library default (2 = warning)."""
    import onnxruntime as ort

    flt = _DropRecords(["pre-processing before quantization",
                        "Please consider to run pre-processing",
                        "does not support 16-bit integer quantization natively",
                        "exceeds the range of a int32"])
    root = logging.getLogger()
    root.addFilter(flt)
    ort.set_default_logger_severity(3)
    try:
        yield
    finally:
        ort.set_default_logger_severity(2)
        root.removeFilter(flt)


def _make_reader(input_name: str, tensors: np.ndarray) -> Any:
    """CalibrationDataReader over ``(n, 3, H, W)`` tensors (one batch-1 input per call)."""
    from onnxruntime.quantization import CalibrationDataReader

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._i = 0

        def get_next(self) -> dict | None:
            if self._i >= len(tensors):
                return None
            x = np.ascontiguousarray(tensors[self._i: self._i + 1], dtype=np.float32)
            self._i += 1
            return {input_name: x}

        def rewind(self) -> None:
            self._i = 0

        def __len__(self) -> int:
            return len(tensors)

        def set_range(self, start_index: int, end_index: int) -> None:  # strided MinMax API
            self._i = int(start_index)

    return _Reader()


def _io_signature(path: Path | str) -> dict:
    """Graph inputs (without initializers) and outputs: ``{name: (elem_type, dims)}``."""
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    inits = {t.name for t in m.graph.initializer}

    def sig(vi: Any) -> tuple:
        tt = vi.type.tensor_type
        dims = tuple(int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or "?")
                     for d in tt.shape.dim)
        return int(tt.elem_type), dims

    return {"inputs": {vi.name: sig(vi) for vi in m.graph.input if vi.name not in inits},
            "outputs": {vi.name: sig(vi) for vi in m.graph.output}}


def _set_metadata(path: Path, props: dict[str, str]) -> None:
    import onnx

    m = onnx.load(str(path))
    existing = {p.key: p for p in m.metadata_props}
    for key, value in props.items():
        if key in existing:
            existing[key].value = value
        else:
            p = m.metadata_props.add()
            p.key, p.value = key, value
    onnx.save(m, str(path))


#: Constant subgraphs larger than this (elements per output) are left to ONNX Runtime.
_FOLD_MAX_ELEMENTS = 1 << 20


def fold_constants(model: Any) -> dict:
    """Turn ``Constant`` nodes into initializers and evaluate every default-domain node whose
    inputs are all initializers (``onnx.reference``), in place; drop initializers nobody uses.

    Why: the quantizer treats the output of a ``Constant`` node like an activation and puts
    Q/DQ on it. onnxruntime 1.30's ``quant_pre_process`` leaves RTMW's Resize ``scales`` as
    a Constant node (1.32 folds it), and the Q/DQ'd scales then break the HTP compile
    ("Failed to create tensor for node: 890_DequantizeLinear ... error code 7004",
    research section 4.3 bug 2). Folding here makes the result independent of the ORT
    version. Returns ``{"constants": n, "folded": m}``.
    """
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    g = model.graph
    inits: dict[str, Any] = {t.name: t for t in g.initializer}
    graph_inputs = {vi.name for vi in g.input}
    stats = {"constants": 0, "folded": 0}
    changed = True
    while changed:
        changed = False
        keep = []
        for node in g.node:
            ins = [i for i in node.input if i]
            foldable = (
                node.domain in ("", "ai.onnx")
                and not any(a.type == onnx.AttributeProto.GRAPH for a in node.attribute)
                and all(i in inits and i not in graph_inputs for i in ins)
                and len(node.output) >= 1)
            if not foldable:
                keep.append(node)
                continue
            try:
                feeds = {i: numpy_helper.to_array(inits[i]) for i in ins}
                outs = ReferenceEvaluator(node).run(None, feeds)
            except Exception:  # unsupported by the reference runtime: leave it to ORT
                keep.append(node)
                continue
            if any(np.asarray(o).size > _FOLD_MAX_ELEMENTS for o in outs):
                keep.append(node)
                continue
            for name, value in zip(node.output, outs):
                if name:
                    t = numpy_helper.from_array(np.asarray(value), name)
                    g.initializer.append(t)
                    inits[name] = t
            stats["constants" if node.op_type == "Constant" else "folded"] += 1
            changed = True
        if changed:
            del g.node[:]
            g.node.extend(keep)
    used = ({i for n in g.node for i in n.input} | {o.name for o in g.output}
            | graph_inputs)
    unused = [t for t in g.initializer if t.name not in used]
    for t in unused:
        g.initializer.remove(t)
    return stats


_WEIGHT_TYPES = ("uint8", "int8")
_QUANT_SUFFIX = "_quantized"  # onnxruntime.quantization.quant_utils.TENSOR_NAME_QUANT_SUFFIX
_BIAS_OPS = ("Conv", "ConvTranspose", "Gemm")


def _clipped_bias_weights(qdq_path: Path, float_path: Path) -> list[str]:
    """Weights whose int32-quantized bias was clipped by the quantizer.

    ORT quantizes a bias with ``scale = input_scale * weight_scale``. When a channel's weight
    scale is tiny (e.g. the 1x1 channel-attention convs of RTMW's CSPNeXt blocks, fed by a
    16-bit GlobalAveragePool output) the bias does not fit into int32 and is clipped, which
    shifts the whole channel. ORT widens the weight scale to prevent this only for symmetric
    signed weights; this finds the affected (asymmetric uint8) weights by looking for
    quantized biases that sit at the int32 limits. Returns the weight initializer names.
    """
    import onnx
    from onnx import numpy_helper

    qm = onnx.load(str(qdq_path), load_external_data=False)
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    clipped: set[str] = set()
    for t in qm.graph.initializer:
        if t.data_type != onnx.TensorProto.INT32 or not t.name.endswith(_QUANT_SUFFIX):
            continue
        a = numpy_helper.to_array(t)
        if a.size and (int(a.max()) >= hi or int(a.min()) <= lo):
            clipped.add(t.name[: -len(_QUANT_SUFFIX)])
    if not clipped:
        return []
    fm = onnx.load(str(float_path), load_external_data=False)
    inits = {t.name for t in fm.graph.initializer}
    weights = []
    for n in fm.graph.node:
        if (n.op_type in _BIAS_OPS and len(n.input) > 2 and n.input[2] in clipped
                and n.input[1] in inits):
            weights.append(n.input[1])
    return sorted(set(weights))


def _run_quantizer(model: Path, out: Path, cfg: Any, cache: Path | None) -> None:
    """``onnxruntime.quantization.quantize`` for a StaticQuantConfig, plus the calibration
    cache (``quantize_static(calibration_cache_path=...)``, onnxruntime >= 1.30) so that a
    second pass with different weight overrides does not recalibrate."""
    import inspect

    from onnxruntime.quantization import quantize_static

    kwargs: dict[str, Any] = dict(
        calibrate_method=cfg.calibrate_method, quant_format=cfg.quant_format,
        activation_type=cfg.activation_type, weight_type=cfg.weight_type,
        op_types_to_quantize=cfg.op_types_to_quantize, nodes_to_quantize=cfg.nodes_to_quantize,
        nodes_to_exclude=cfg.nodes_to_exclude, per_channel=cfg.per_channel,
        reduce_range=cfg.reduce_range, use_external_data_format=cfg.use_external_data_format,
        calibration_providers=cfg.calibration_providers, extra_options=cfg.extra_options)
    if cache is not None and "calibration_cache_path" in inspect.signature(quantize_static).parameters:
        kwargs["calibration_cache_path"] = str(cache)
    quantize_static(str(model), str(out), cfg.calibration_data_reader, **kwargs)


def quantize_onnx(src: Path | str, dst: Path | str, calib: np.ndarray, *,
                  weight_type: str = "uint8", per_channel: bool = True,
                  work_dir: Path | str | None = None) -> dict:
    """Quantize the fp32 model ``src`` to an a16w8 QDQ model ``dst`` for QNN HTP.

    ``calib`` is an ``(n, C, H, W)`` float32 array of normalised model inputs. Steps:
    :func:`fold_constants` -> ``quant_pre_process`` -> :func:`fold_constants` -> strip
    ``metadata_props`` -> ``qnn_preprocess_model`` ->
    ``get_qnn_qdq_config(QUInt16 activations, uint8 (asymmetric) or int8 (symmetric)
    weights, per_channel)`` -> ``quantize_static`` (MinMax calibration on CPU).

    With uint8 weights a second pass follows when the first one had to clip int32 biases
    (:func:`_clipped_bias_weights`): those few weights are overridden to symmetric int8, for
    which ORT enlarges the weight scale until the bias fits; the calibration ranges are
    reused from the cache of the first pass. Intermediate files go to ``work_dir`` (default:
    a temporary directory next to ``dst``) and are deleted. Returns a summary dict (steps,
    bias fixes, opset, node counts, initializer types).
    """
    _require_ort_quantization()
    import onnx
    from onnxruntime.quantization import QuantType
    from onnxruntime.quantization.execution_providers.qnn import (get_qnn_qdq_config,
                                                                  qnn_preprocess_model)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if weight_type not in _WEIGHT_TYPES:
        raise ValueError(f"weight_type must be one of {_WEIGHT_TYPES}, got {weight_type!r}")
    calib = np.asarray(calib, dtype=np.float32)
    if calib.ndim != 4 or len(calib) == 0:
        raise QuantizeError(f"calibration data must be (n, C, H, W) with n >= 1, got {calib.shape}")
    src, dst = Path(src), Path(dst)
    sig = _io_signature(src)
    if len(sig["inputs"]) != 1:
        raise QuantizeError(f"{src.name}: expected one graph input, found {len(sig['inputs'])}")
    input_name = next(iter(sig["inputs"]))
    wtype = QuantType.QUInt8 if weight_type == "uint8" else QuantType.QInt8

    own_tmp = work_dir is None
    wd = Path(tempfile.mkdtemp(prefix=".quant-", dir=dst.parent)) if own_tmp else Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    scratch = ("folded.onnx", "pre.onnx", "nometa.onnx", "qnnpre.onnx", "calib_cache.json")
    info: dict[str, Any] = {}
    try:
        with _quiet_ort():
            m = onnx.load(str(src))
            fold1 = fold_constants(m)
            folded = wd / "folded.onnx"
            onnx.save(m, str(folded))
            del m
            pre = wd / "pre.onnx"
            t0 = time.perf_counter()
            # Symbolic shape inference needs sympy and adds nothing for static models.
            quant_pre_process(str(folded), str(pre), skip_symbolic_shape=True)
            info["quant_pre_process_s"] = round(time.perf_counter() - t0, 2)

            m = onnx.load(str(pre))
            fold2 = fold_constants(m)
            info["folded_constants"] = {k: fold1[k] + fold2[k] for k in fold1}
            info["stripped_metadata_keys"] = sorted(p.key for p in m.metadata_props)
            del m.metadata_props[:]
            nometa = wd / "nometa.onnx"
            onnx.save(m, str(nometa))
            del m

            qnnpre = wd / "qnnpre.onnx"
            changed = bool(qnn_preprocess_model(str(nometa), str(qnnpre)))
            info["qnn_preprocess_changed"] = changed
            to_quant = qnnpre if changed else nometa
            cache = wd / "calib_cache.json"
            cache.unlink(missing_ok=True)

            def config(overrides: dict | None) -> Any:
                return get_qnn_qdq_config(
                    str(to_quant), _make_reader(input_name, calib),
                    activation_type=QuantType.QUInt16, weight_type=wtype,
                    per_channel=per_channel, init_overrides=overrides,
                    calibration_providers=["CPUExecutionProvider"])

            t0 = time.perf_counter()
            _run_quantizer(to_quant, dst, config(None), cache)
            fixed: list[str] = []
            clipped = _clipped_bias_weights(dst, to_quant)
            if clipped and weight_type == "uint8":
                fixed = clipped
                ov: dict[str, Any] = {"quant_type": QuantType.QInt8, "symmetric": True}
                overrides = {w: [{**ov, "axis": 0} if per_channel else dict(ov)] for w in fixed}
                _run_quantizer(to_quant, dst, config(overrides), cache)
                clipped = _clipped_bias_weights(dst, to_quant)
            info["quantize_s"] = round(time.perf_counter() - t0, 2)
            info["int8_weight_overrides_for_int32_bias"] = fixed
            info["clipped_bias_weights"] = clipped
    finally:
        if own_tmp:
            shutil.rmtree(wd, ignore_errors=True)
        else:
            for name in scratch:
                (wd / name).unlink(missing_ok=True)

    qm = onnx.load(str(dst), load_external_data=False)
    counts: dict[str, int] = {}
    q_domains: set[str] = set()
    for n in qm.graph.node:
        counts[n.op_type] = counts.get(n.op_type, 0) + 1
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            q_domains.add(n.domain or "ai.onnx")
    init_dtypes: dict[str, int] = {}
    for t in qm.graph.initializer:
        name = onnx.helper.tensor_dtype_to_np_dtype(t.data_type).name
        init_dtypes[name] = init_dtypes.get(name, 0) + 1
    info.update({
        "calibration_samples": int(len(calib)),
        "activation_type": "uint16",
        "weight_type": weight_type,
        "per_channel": bool(per_channel),
        "calibrate_method": "MinMax",
        "opset": {(o.domain or "ai.onnx"): int(o.version) for o in qm.opset_import},
        "qdq_domains": sorted(q_domains),
        "nodes": dict(sorted(counts.items())),
        "initializer_dtypes": dict(sorted(init_dtypes.items())),
    })
    if not counts.get("QuantizeLinear") or not counts.get("DequantizeLinear"):
        raise QuantizeError(f"{dst.name}: the quantizer produced no Q/DQ nodes")
    return info


# --------------------------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------------------------


def simcc_keypoint_errors(ref: Sequence[np.ndarray], test: Sequence[np.ndarray],
                          split_ratio: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode two SimCC output pairs like the phone and compare them.

    Returns ``(err_px (K,), conf_ref (K,), conf_test (K,))``: Euclidean distance in
    model-input pixels (``nan`` where either decode is invalid) and both confidences."""
    la, ca = pose2d.decode_simcc(ref[0], ref[1], split_ratio, refine=True)
    lb, cb = pose2d.decode_simcc(test[0], test[1], split_ratio, refine=True)
    err = np.linalg.norm(la - lb, axis=1)
    err[(ca <= 0) | (cb <= 0)] = np.nan
    return err, ca, cb


def _round(v: float, nd: int = 4) -> float:
    return float(round(float(v), nd))


def _summarize(errs: list[np.ndarray], confs_ref: list[np.ndarray],
               confs_test: list[np.ndarray], ref_out: list[Sequence[np.ndarray]],
               test_out: list[Sequence[np.ndarray]], conf_min: float) -> dict:
    e = np.concatenate(errs) if errs else np.zeros(0)
    ca = np.concatenate(confs_ref) if confs_ref else np.zeros(0)
    cb = np.concatenate(confs_test) if confs_test else np.zeros(0)
    valid = np.isfinite(e)
    conf = valid & (ca >= conf_min)
    ev, ec = e[valid], e[conf]
    sig = noise = 0.0
    for r, t in zip(ref_out, test_out):
        for a, b in zip(r, t):
            a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
            sig += float((a64 ** 2).sum())
            noise += float(((a64 - b64) ** 2).sum())
    out = {
        "crops": len(errs),
        "keypoints": int(valid.sum()),
        "invalid_mismatch": int((~valid & ((ca > 0) | (cb > 0))).sum()),
        "median_px": _round(np.median(ev)) if ev.size else None,
        "p95_px": _round(np.percentile(ev, 95)) if ev.size else None,
        "max_px": _round(ev.max()) if ev.size else None,
        "conf_threshold": conf_min,
        "keypoints_conf": int(conf.sum()),
        "median_px_conf": _round(np.median(ec)) if ec.size else None,
        "p95_px_conf": _round(np.percentile(ec, 95)) if ec.size else None,
        "within_1px_conf": _round(float((ec <= 1.0).mean())) if ec.size else None,
        "conf_abs_diff_median": _round(np.median(np.abs(ca - cb))) if ca.size else None,
        "conf_abs_diff_p95": _round(np.percentile(np.abs(ca - cb), 95)) if ca.size else None,
        "simcc_sqnr_db": _round(10.0 * math.log10(sig / noise), 2) if noise > 0 else None,
    }
    return out


def _cpu_session(path: Path | str) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _run_all(sess: Any, crops: np.ndarray) -> list[list[np.ndarray]]:
    name = sess.get_inputs()[0].name
    outs = [o.name for o in sess.get_outputs()]
    order = (["simcc_x", "simcc_y"] if {"simcc_x", "simcc_y"} <= set(outs) else outs[:2])
    return [sess.run(order, {name: c[None].astype(np.float32)}) for c in crops]


def evaluate(fp32_model: Path | str, q_model: Path | str, crops: np.ndarray, *,
             split_ratio: float = 2.0, conf_min: float = EVAL_CONF,
             fp32_outputs: list[list[np.ndarray]] | None = None) -> dict:
    """Run both models on ONNX Runtime CPU over ``crops`` (``(n, 3, H, W)``) and summarise
    the keypoint differences in model-input pixels (see :func:`simcc_keypoint_errors`):
    median / p95 / max over all keypoints valid in both, the same (and the fraction within
    1 px) over keypoints with fp32 confidence >= ``conf_min``, confidence differences and the
    SimCC signal-to-quantization-noise ratio."""
    import onnxruntime as ort

    ref = fp32_outputs if fp32_outputs is not None else _run_all(_cpu_session(fp32_model), crops)
    test = _run_all(_cpu_session(q_model), crops)
    errs, cas, cbs = [], [], []
    for r, t in zip(ref, test):
        e, ca, cb = simcc_keypoint_errors(r, t, split_ratio)
        errs.append(e)
        cas.append(ca)
        cbs.append(cb)
    out = {"runtime": f"onnxruntime {ort.__version__} CPUExecutionProvider",
           **_summarize(errs, cas, cbs, ref, test, conf_min)}
    return out


# --------------------------------------------------------------------------------------------
# Optional HTP checks (onnxruntime-qnn wheel)
# --------------------------------------------------------------------------------------------

_QNN_REGISTERED = False


def htp_available() -> bool:
    """True when the ``onnxruntime-qnn`` plugin wheel (QNN HTP backend for the host) can be
    imported and onnxruntime supports plugin execution providers."""
    try:
        import onnxruntime as ort
        import onnxruntime_qnn  # noqa: F401
    except ImportError:
        return False
    return hasattr(ort, "register_execution_provider_library") and hasattr(ort, "get_ep_devices")


def _qnn_devices() -> tuple[Any, Any, list]:
    global _QNN_REGISTERED
    import onnxruntime as ort
    import onnxruntime_qnn as qnn

    if not _QNN_REGISTERED:
        try:
            ort.register_execution_provider_library("QNNExecutionProvider",
                                                    qnn.get_library_path())
        except Exception as e:  # already registered by someone else in this process
            if "already" not in str(e).lower():
                raise
        _QNN_REGISTERED = True
    devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not devs:
        raise QuantizeError("onnxruntime-qnn is installed but exposes no QNN EP device")
    return ort, qnn, devs


def _qnn_session_options(soc_model: str, entries: dict[str, str]) -> Any:
    ort, qnn, devs = _qnn_devices()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    for k, v in entries.items():
        so.add_session_config_entry(k, v)
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_provider_for_devices(devs, {"backend_path": qnn.get_qnn_htp_path(),
                                       "soc_model": str(soc_model),
                                       "htp_graph_finalization_optimization_mode": "3"})
    return so


def compile_for_htp(model: Path | str, soc_model: str | int,
                    out_path: Path | str | None = None) -> dict:
    """Compile ``model`` ahead of time for the HTP of QNN ``soc_model`` (research 3.3).

    CPU fallback is disabled, so success means every node runs on the HTP. The EP context
    model (``*_ctx.onnx``, one ``EPContext`` node) is written to ``out_path`` or to a
    temporary file that is deleted. Returns ``{"ok", "soc_model", "htp_arch", "seconds",
    "context_bytes", "ep_context_nodes", "other_nodes", "qnn_ep_version", "error"}``;
    ``{"ok": False, "skipped": True, ...}`` when the onnxruntime-qnn wheel is missing.
    """
    soc = str(soc_model)
    res: dict[str, Any] = {"ok": False, "soc_model": soc,
                           "htp_arch": HTP_ARCH_BY_SOC.get(soc, "?")}
    if not htp_available():
        res.update(skipped=True, error="onnxruntime-qnn is not installed (pip install -e 'hub[qnn]')")
        return res
    import onnx

    tmp = None
    if out_path is None:
        tmp = Path(tempfile.mkdtemp(prefix=".htp-", dir=Path(model).parent))
        ctx = tmp / f"soc{soc}_ctx.onnx"
    else:
        ctx = Path(out_path)
        ctx.unlink(missing_ok=True)
    try:
        ort, qnn, _ = _qnn_devices()
        res["qnn_ep_version"] = getattr(qnn, "__version__", "?")
        so = _qnn_session_options(soc, {"ep.context_enable": "1",
                                        "ep.context_file_path": str(ctx),
                                        "ep.context_embed_mode": "1"})
        t0 = time.perf_counter()
        try:
            ort.InferenceSession(str(model), sess_options=so)
        except Exception as e:  # compile failures come back as ORT exceptions
            res["seconds"] = round(time.perf_counter() - t0, 2)
            res["error"] = " ".join(str(e).split())[:600]
            return res
        res["seconds"] = round(time.perf_counter() - t0, 2)
        if not ctx.is_file():
            res["error"] = "no EP context file was written"
            return res
        res["context_bytes"] = ctx.stat().st_size
        cm = onnx.load(str(ctx), load_external_data=False)
        ops = [n.op_type for n in cm.graph.node]
        res["ep_context_nodes"] = ops.count("EPContext")
        res["other_nodes"] = len(ops) - res["ep_context_nodes"]
        res["ok"] = res["ep_context_nodes"] >= 1 and res["other_nodes"] == 0
        if not res["ok"]:
            res["error"] = f"context model has non-EPContext nodes: {sorted(set(ops))}"
        return res
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def run_on_htp(model: Path | str, soc_model: str | int,
               crops: np.ndarray) -> list[list[np.ndarray]]:
    """Run ``model`` with the QNN HTP backend of the host (on x86_64 the backend emulates the
    HTP of ``soc_model``; about 4 s per RTMW-m inference) over ``(n, 3, H, W)`` crops.
    Returns ``[[simcc_x, simcc_y], ...]``."""
    if not htp_available():
        raise QuantizeError("onnxruntime-qnn is not installed (pip install -e 'hub[qnn]')")
    ort, _, _ = _qnn_devices()
    sess = ort.InferenceSession(str(model), sess_options=_qnn_session_options(str(soc_model), {}))
    return _run_all(sess, crops)


# --------------------------------------------------------------------------------------------
# quantize()
# --------------------------------------------------------------------------------------------


def _report(progress: ProgressFn | None, stage: str, done: int, total: int | None) -> None:
    if progress is not None:
        progress(stage, done, total)


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _swap_into_place(work: Path, final: Path) -> None:
    """Replace ``final`` by ``work`` so that readers never see a half-written model."""
    root = final.parent
    old: Path | None = None
    if final.exists():
        old = Path(tempfile.mkdtemp(prefix=f".old-{final.name}-", dir=root))
        os.replace(final, old / final.name)
    os.replace(work, final)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _base_dir(base_id: str, data_dir: Path, cache_dir: Path | str | None,
              progress: ProgressFn | None) -> Path:
    """Directory of the complete fp32 base model, fetching catalogue models if needed."""
    bdir = models.model_dir(data_dir, base_id)  # validates the id
    if models.model_file(data_dir, base_id, "meta.json") is None:
        if base_id not in models.CATALOG:
            raise KeyError(f"model {base_id!r} is not in {models.models_root(data_dir)} and not "
                           f"in the catalogue ({', '.join(models.CATALOG)})")
        _report(progress, f"fetch {base_id}", 0, 1)
        bdir = models.fetch(base_id, data_dir, cache_dir=cache_dir, progress=progress)
    return bdir


def _load_existing(data_dir: Path, vid: str) -> tuple[dict, dict] | None:
    """(meta, source) of a complete existing variant, else None."""
    if models.model_file(data_dir, vid, "meta.json") is None:
        return None
    final = models.model_dir(data_dir, vid)
    try:
        return (models.load_meta(final),
                json.loads((final / "source.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def _variant_meta(base_meta: dict, vid: str, pose_path: Path, det_path: Path,
                  base_id: str, quant_eval: dict) -> dict:
    """The variant's meta.json: the base's keys in order with new id/name/files, then the
    SPEC 5.2 optional keys ``precision`` and ``base_id``, then ``quant_eval``."""
    skip = {"precision", "base_id", "quant_eval"}
    meta: dict[str, Any] = {}
    for k, v in base_meta.items():
        if k in skip:
            continue
        if k == "id":
            meta[k] = vid
        elif k == "name":
            meta[k] = f"{v} [a16w8]"
        elif k in ("pose", "det") and isinstance(v, dict):
            f = pose_path if k == "pose" else det_path
            meta[k] = {**v, "sha256": models.sha256_file(f), "size": f.stat().st_size}
        else:
            meta[k] = v
    meta["precision"] = "a16w8"
    meta["base_id"] = base_id
    meta["quant_eval"] = quant_eval
    return meta


def _collect_people(pipe: pose2d.TopDownPose2D, items: list[ImageItem],
                    upright_deg: float | None, progress: ProgressFn | None,
                    label: str) -> tuple[list[Person], list[str]]:
    """People in all images (:func:`find_persons`) and the names of undecodable images."""
    persons: list[Person] = []
    unreadable: list[str] = []
    for i, item in enumerate(items):
        _report(progress, f"find people ({label})", i, len(items))
        try:
            img = item.load()
        except QuantizeError:
            unreadable.append(item.name)
            continue
        theta, found = find_persons(pipe, img, upright_deg)
        for det_box, track_box, q in found:
            persons.append(Person(i, theta, det_box, track_box, q))
    _report(progress, f"find people ({label})", len(items), len(items))
    return persons, unreadable


def _split(persons: list[Person], split_by_image: bool) -> tuple[list[int], list[int], str]:
    """Calibration / held-out person indices and the split label."""
    imgs = sorted({p.image for p in persons})
    if split_by_image and len(imgs) >= 2:
        n_hold = max(1, int(round(len(imgs) * EVAL_IMAGE_FRACTION)))
        pos = [int((k + 0.5) * len(imgs) / n_hold) for k in range(n_hold)]
        held = {imgs[min(p, len(imgs) - 1)] for p in pos}
        calib = [i for i, p in enumerate(persons) if p.image not in held]
        evals = [i for i, p in enumerate(persons) if p.image in held]
        return calib, evals, "held-out images"
    ids = list(range(len(persons)))
    return ids, ids, "held-out augmentations"


def quantize(base_id: str, data_dir: Path | str,
             images: Path | str | Sequence[Path | str] | None = None,
             num_samples: int = DEFAULT_NUM_SAMPLES, *,
             num_eval: int = DEFAULT_NUM_EVAL,
             weight_type: str = "uint8",
             per_channel: bool = True,
             upright_deg: float | None = None,
             seed: int = 0,
             augment: Augment | None = None,
             force: bool = False,
             cache_dir: Path | str | None = None,
             progress: ProgressFn | None = None,
             htp_socs: Sequence[str | int] | None = None,
             htp_eval_crops: int = 0) -> Path:
    """Make the a16w8 QDQ variant ``<base_id>-a16w8`` of a pose model and return its
    directory ``<data_dir>/models/<base_id>-a16w8`` (``pose.onnx``, ``det.onnx``,
    ``meta.json``, ``source.json``).

    * ``base_id``: an fp32 model in the local store; catalogue models are fetched first
      (zips from ``cache_dir`` / ``$KIFIVE_MODEL_CACHE``, see :func:`models.fetch`).
    * ``images``: a directory (searched recursively) or a list of image files showing people
      (calibration frames, phone snapshots, in raw sensor orientation or upright). People
      are found with the base model's detector and pose model (``upright_deg=None``: the
      rotation is detected per image). Without ``images``, or when they contain nobody,
      the demo images inside the cached model zips are used (recorded in source.json).
    * ``num_samples`` calibration crops and ``num_eval`` held-out crops (module docstring);
      ``augment`` / ``seed`` control the augmentations.
    * ``weight_type``: ``"uint8"`` (default, asymmetric) or ``"int8"`` (symmetric);
      ``per_channel`` (default True) quantizes Conv weights per output channel.
    * Without ``force`` an existing variant made from the same base file with the same
      recipe and calibration images is kept (only the HTP check runs, if requested).
    * ``htp_socs``: QNN ``soc_model`` ids to compile the result for (needs onnxruntime-qnn;
      recorded as skipped otherwise); ``htp_eval_crops``: also run that many held-out crops
      through the host's HTP emulation per SoC.

    Raises :class:`QuantizeError` (and ``KeyError`` for an unknown base id).
    """
    _require_ort_quantization()
    data_dir = Path(data_dir)
    if num_samples < 1 or num_eval < 1:
        raise ValueError("num_samples and num_eval must be >= 1")
    if weight_type not in _WEIGHT_TYPES:
        raise ValueError(f"weight_type must be one of {_WEIGHT_TYPES}, got {weight_type!r}")
    base, prec = models.split_variant_id(base_id)
    if prec != "fp32":
        raise QuantizeError(f"{base_id} is a quantized variant id; quantize {base} instead")
    vid = models.variant_id(base_id)
    aug = augment or Augment()
    htp_list = [str(s) for s in (htp_socs or [])]

    bdir = _base_dir(base_id, data_dir, cache_dir, progress)
    base_meta = models.load_meta(bdir)
    if base_meta.get("precision", "fp32") != "fp32" or base_meta.get("base_id"):
        raise QuantizeError(f"{base_id} is already a quantized model "
                            f"(precision {base_meta.get('precision')!r})")
    base_pose = bdir / base_meta["pose"]["file"]
    base_det = bdir / base_meta["det"]["file"]

    # ---- calibration image list + recipe fingerprint ---------------------------------
    user_items: list[ImageItem] = []
    images_label = None
    if images is not None:
        if isinstance(images, (str, Path)):
            user_items = image_items_from_dir(images)
            images_label = str(images)
        else:
            files = [Path(p) for p in images]
            user_items = [ImageItem(p.name, lambda p=p: load_image(p),
                                    f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}")
                          for p in files]
            images_label = f"{len(files)} files"
        if not user_items:
            raise QuantizeError(f"no images ({', '.join(IMAGE_EXTS)}) in {images_label}")
    recipe = {
        "version": _RECIPE_VERSION, "precision": "a16w8", "activation_type": "uint16",
        "weight_type": weight_type, "per_channel": bool(per_channel),
        "calibrate_method": "MinMax", "num_samples": int(num_samples),
        "num_eval": int(num_eval), "seed": int(seed),
        "upright_deg": None if upright_deg is None else float(upright_deg),
        "augment": aug.as_dict(),
        "images": hashlib.sha256("\n".join(i.fingerprint for i in user_items).encode()).hexdigest()
        if user_items else "demo",
        "base_pose_sha256": base_meta["pose"]["sha256"],
        "base_det_sha256": base_meta["det"]["sha256"],
    }
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()

    root = models.models_root(data_dir)
    final = root / vid
    existing = None if force else _load_existing(data_dir, vid)
    if existing is not None and existing[1].get("fingerprint") == fingerprint:
        _report(progress, f"{vid} is up to date (same base model, recipe and images; "
                          "force to redo)", 0, 1)
        if htp_list:
            _, source = existing
            source["htp"] = _htp_checks(final / "pose.onnx", htp_list, htp_eval_crops,
                                        base_pose, progress)
            _write_json_atomic(final / "source.json", source)
        _report(progress, "done", 1, 1)
        return final

    # ---- people and crops ------------------------------------------------------------
    pipe = pose2d.TopDownPose2D(bdir)
    if pipe.det_sess is None:
        raise QuantizeError(f"{bdir} has no detector (det.onnx); cannot find people")
    source_kind = "images" if user_items else "demo"
    fallback_reason = None
    items = user_items
    persons, unreadable = (_collect_people(pipe, items, upright_deg, progress, "images")
                           if items else ([], []))
    if not persons:
        if user_items:
            fallback_reason = (f"no person found in the {len(user_items)} image(s) of "
                               f"{images_label}; used the demo images from the model zips")
        cache = models.resolve_cache_dir(data_dir, cache_dir)
        items = demo_image_items(cache)
        source_kind = "demo"
        if not items:
            why = (f"no person found in the {len(user_items)} image(s) of {images_label}, and "
                   if user_items else "")
            raise QuantizeError(
                f"no calibration images: {why}no demo images either (pass images=/--images "
                "DIR with photos of people, or put the model zips into the cache "
                f"{cache})")
        persons, _ = _collect_people(pipe, items, None, progress, "demo images")
        if not persons:
            raise QuantizeError("no person found in the demo images of the model zips")

    calib_ids, eval_ids, split = _split(persons, split_by_image=source_kind == "images")
    rng_cal = np.random.default_rng([int(seed), 0])
    rng_eval = np.random.default_rng([int(seed), 1])
    cal_plans = plan_crops(calib_ids, persons, num_samples, rng_cal, aug, exact=True)
    eval_plans = plan_crops(eval_ids, persons, num_eval, rng_eval, aug,
                            exact=split == "held-out images")
    _report(progress, "render crops", 0, 1)
    calib = render_crops(cal_plans, persons, items, base_meta)
    held = render_crops(eval_plans, persons, items, base_meta)
    _report(progress, "render crops", 1, 1)

    # ---- quantize, verify, evaluate ------------------------------------------------------
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".tmp-{vid}-", dir=root))
    try:
        pose_out = work / "pose.onnx"
        _report(progress, f"quantize ({len(calib)} calibration crops)", 0, 1)
        qinfo = quantize_onnx(base_pose, pose_out, calib, weight_type=weight_type,
                              per_channel=per_channel, work_dir=work)
        _report(progress, f"quantize ({len(calib)} calibration crops)", 1, 1)
        meta_props = {"kifive.precision": "a16w8", "kifive.base_id": base_id,
                      "kifive.base_pose_sha256": base_meta["pose"]["sha256"],
                      "kifive.quantized_by": "kifive_hub.quantize"}
        _set_metadata(pose_out, meta_props)

        _report(progress, "verify", 0, 1)
        base_sig, q_sig = _io_signature(base_pose), _io_signature(pose_out)
        if base_sig != q_sig:
            raise QuantizeError(f"quantized model I/O {q_sig} differs from the base {base_sig}")
        (in_name, (_, in_dims)), = base_sig["inputs"].items()
        verify = models.verify_onnx(
            pose_out, expected_input=list(in_dims),
            expected_outputs={n: list(d) for n, (_, d) in base_sig["outputs"].items()})
        _report(progress, "verify", 1, 1)

        _report(progress, f"evaluate ({len(held)} held-out crops)", 0, 1)
        split_ratio = float(base_meta["pose"].get("simcc_split_ratio", 2.0))
        ref_out = _run_all(_cpu_session(base_pose), held)
        quant_eval = {"split": split, **evaluate(base_pose, pose_out, held,
                                                 split_ratio=split_ratio,
                                                 fp32_outputs=ref_out)}
        _report(progress, f"evaluate ({len(held)} held-out crops)", 1, 1)

        shutil.copyfile(base_det, work / "det.onnx")
        source: dict[str, Any] = {
            "quantized_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "kifive_hub.quantize",
            "fingerprint": fingerprint,
            "recipe": recipe,
            "base": {"id": base_id, "pose_sha256": base_meta["pose"]["sha256"],
                     "pose_size": base_meta["pose"]["size"],
                     "det_sha256": base_meta["det"]["sha256"]},
            "software": _software_versions(),
            "quantization": qinfo,
            "verify": {"io_signature_equal": True, "input": in_name,
                       "outputs": verify["outputs"]},
            "calibration": {
                "source": source_kind,
                "images": images_label if source_kind == "images" else "model zip demo images",
                "fallback_reason": fallback_reason,
                "num_images": len(items),
                "unreadable_images": unreadable[:200] if source_kind == "images" else [],
                "images_with_people": len({p.image for p in persons}),
                "num_people": len(persons),
                "upright_deg": {str(int(t)) if float(t).is_integer() else str(t):
                                sum(1 for p in persons if p.upright_deg == t)
                                for t in sorted({p.upright_deg for p in persons})},
                "calibration_crops": len(cal_plans),
                "calibration_exact_crops": sum(1 for p in cal_plans if p.params is None),
                "eval_crops": len(eval_plans),
                "eval_exact_crops": sum(1 for p in eval_plans if p.params is None),
                "split": split,
                "augment": aug.as_dict(),
                "image_names": [it.name for it in items][:200],
            },
            "eval": quant_eval,
        }
        if htp_list:
            source["htp"] = _htp_checks(pose_out, htp_list, htp_eval_crops, base_pose,
                                        progress, held=held, ref_out=ref_out,
                                        split_ratio=split_ratio)
        _write_json_atomic(work / "source.json", source)
        _write_json_atomic(work / "meta.json",
                           _variant_meta(base_meta, vid, pose_out, work / "det.onnx",
                                         base_id, quant_eval))
        _swap_into_place(work, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    _report(progress, "done", 1, 1)
    return final


def _htp_checks(model: Path, socs: Sequence[str], eval_crops: int, base_pose: Path,
                progress: ProgressFn | None, *,
                held: np.ndarray | None = None, ref_out: list | None = None,
                split_ratio: float = 2.0) -> dict:
    """Compile ``model`` for each SoC (and optionally run held-out crops on the host's HTP
    emulation). Returns ``{soc: result}`` for source.json."""
    results: dict[str, Any] = {}
    for soc in socs:
        _report(progress, f"HTP compile soc {soc} ({HTP_ARCH_BY_SOC.get(soc, '?')})", 0, 1)
        r = compile_for_htp(model, soc)
        # The emulation run needs the held-out crops, which only exist while quantizing (a
        # re-check of an existing variant only compiles).
        if r.get("ok") and eval_crops > 0 and held is not None and len(held):
            n = min(int(eval_crops), len(held))
            sub = held[:n]
            ref = ref_out[:n] if ref_out is not None else _run_all(_cpu_session(base_pose), sub)
            t0 = time.perf_counter()
            test = run_on_htp(model, soc, sub)
            errs, cas, cbs = [], [], []
            for a, b in zip(ref, test):
                e, ca, cb = simcc_keypoint_errors(a, b, split_ratio)
                errs.append(e)
                cas.append(ca)
                cbs.append(cb)
            r["sim_eval"] = {"runtime": "QNN HTP backend, host emulation (x86_64)",
                             "seconds_per_crop": round((time.perf_counter() - t0) / n, 2),
                             **_summarize(errs, cas, cbs, ref, test, EVAL_CONF)}
        results[soc] = r
        _report(progress, f"HTP compile soc {soc} ({HTP_ARCH_BY_SOC.get(soc, '?')})", 1, 1)
    return results


def _software_versions() -> dict:
    out: dict[str, str] = {}
    for mod in ("onnxruntime", "onnx", "numpy", "cv2", "onnxruntime_qnn"):
        try:
            m = __import__(mod)
            out[mod] = str(getattr(m, "__version__", "?"))
        except ImportError:
            continue
    return out
