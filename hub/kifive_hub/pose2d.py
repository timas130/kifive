"""Python reference of the phone's 2D keypoint pipeline (SPEC 4.7), on ONNX Runtime (CPU).

The Android app (``android/core``) implements the same steps in Kotlin; the golden fixtures in
``protocol/testvectors/pose2d/`` (written by ``hub/tools/make_pose2d_fixtures.py`` with this
module) pin every intermediate result so both implementations stay identical. The hub uses
this module for the ``virtual-phone`` command and for tests.

Conventions (all of them matter for bit-level agreement with the phone):

* **Pixel coordinates**: OpenCV convention, the centre of the top-left pixel is ``(0, 0)``,
  x right, y down, in the raw (sensor) orientation of the image.
* **Upright rotation** ``upright_deg`` (``theta``): the *clockwise* rotation (as seen on a
  screen, y down) that makes the person upright, i.e. the same sense as Android's
  ``SENSOR_ORIENTATION``: a back camera with ``SENSOR_ORIENTATION = 90`` on a phone held
  upright in portrait sees people with their head towards image -x, and ``theta = 90``.
  The crop is the image rotated clockwise by ``theta``. In the upright frame the unit axes
  expressed in image coordinates are ``e_x = (cos t, -sin t)`` (upright right) and
  ``e_y = (sin t, cos t)`` (upright down).
* **Warp matrix**: exactly mmpose's ``get_warp_matrix(center, scale, rot, output_size)``
  (:func:`warp_matrix`). mmpose's ``rot`` turns the crop content counter-clockwise, so the
  pipeline calls it with ``rot = -theta``.
* **Sampling** (:func:`sample_yuv_affine`, :func:`sample_bgr_affine`): output pixel
  ``(u, v)`` reads the source at ``inv_warp @ (u, v, 1)`` with bilinear interpolation over the
  4 neighbouring source pixels; neighbours outside the image take a constant ``border`` grey
  level (RGB 0 for pose crops, 114 for the detector letterbox), exactly like
  ``cv2.warpAffine(..., INTER_LINEAR, BORDER_CONSTANT)``. For YUV 4:2:0 input every luma pixel
  takes the chroma sample of its 2x2 block (nearest chroma) and the colour conversion is
  BT.601 full range (JFIF): ``R = Y + 1.402 (V-128)``, ``G = Y - 0.344136 (U-128) -
  0.714136 (V-128)``, ``B = Y + 1.772 (U-128)``, clamped to [0, 255] after interpolation.
  Because the conversion is affine, interpolating ``(Y, U-128, V-128)`` and converting once
  per output pixel is identical to converting every source pixel first.
* **SimCC decode** (:func:`decode_simcc`): arg-max per axis (first index on ties), 3-point
  parabola sub-bin refinement, ``(i + d) / split_ratio``, ``conf = (max_x + max_y) / 2``;
  computed in double precision.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import numpy as np

from .models import load_meta

__all__ = [
    "BT601_FULL",
    "PersonBox",
    "Pose2DResult",
    "TopDownPose2D",
    "apply_affine",
    "bgr_to_i420",
    "center_scale",
    "cos_sin_deg",
    "decode_detections",
    "decode_simcc",
    "i420_bytes",
    "i420_from_bytes",
    "iou",
    "letterbox_inverse",
    "nv21_bytes",
    "nv21_from_bytes",
    "quantize_upright",
    "sample_bgr_affine",
    "sample_yuv_affine",
    "select_detection",
    "upright_axes",
    "upright_origin",
    "warp_matrix",
    "yuv_to_bgr",
]

#: BT.601 full-range (JFIF) YUV -> RGB coefficients: R = Y + rv*V', G = Y - gu*U' - gv*V',
#: B = Y + bu*U' with U' = U-128, V' = V-128.
BT601_FULL = {"rv": 1.402, "gu": 0.344136, "gv": 0.714136, "bu": 1.772}

#: Body + feet keypoints used for the person-box tracker (SPEC 4.7 step 3: indices 0..22).
TRACK_KPT_COUNT = 23


# --------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------


def cos_sin_deg(deg: float) -> tuple[float, float]:
    """``(cos, sin)`` of an angle in degrees, exact (0/+-1) for multiples of 90 degrees so that
    quarter-turn matrices contain no 6e-17 residues."""
    d = float(deg) % 360.0
    exact = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}
    if d in exact:
        return exact[d]
    r = math.radians(d)
    return math.cos(r), math.sin(r)


def quantize_upright(upright_deg: float) -> int:
    """Nearest multiple of 90 degrees in {0, 90, 180, 270} (used for the detector)."""
    return int((math.floor(float(upright_deg) / 90.0 + 0.5) % 4) * 90)


def upright_axes(upright_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Image-space unit vectors of the upright frame's +x (right) and +y (down) axes."""
    c, s = cos_sin_deg(upright_deg)
    return np.array([c, -s]), np.array([s, c])


def warp_matrix(center: Sequence[float], scale: Sequence[float], rot_deg: float, out_w: int,
                out_h: int, inv: bool = False) -> np.ndarray:
    """mmpose ``get_warp_matrix(center, scale, rot, output_size=(out_w, out_h), inv=inv)``.

    mmpose builds the transform from three point pairs (the box centre, the point half a box
    width "above" it rotated by ``rot``, and a third point at 90 degrees) and solves it with
    ``cv2.getAffineTransform`` in float32. The result is the similarity

        dst - c_out = k * R(-rot) (src - center),   k = out_w / scale[0],
        c_out = (out_w / 2, out_h / 2),   R(a) = [[cos a, -sin a], [sin a, cos a]]

    which is computed here in closed form in float64 (identical up to mmpose's float32
    rounding). Only ``scale[0]`` matters: the caller has already fixed the aspect ratio of
    ``scale`` to ``out_w / out_h``. A positive ``rot`` turns the crop content
    counter-clockwise on screen. ``inv=False`` maps image -> crop, ``inv=True`` crop -> image.
    Returns a (2, 3) float64 matrix.
    """
    cx, cy = float(center[0]), float(center[1])
    k = float(out_w) / float(scale[0])
    c, s = cos_sin_deg(rot_deg)
    cxo, cyo = out_w * 0.5, out_h * 0.5
    if not inv:
        return np.array([
            [k * c, k * s, cxo - k * (c * cx + s * cy)],
            [-k * s, k * c, cyo - k * (-s * cx + c * cy)],
        ], dtype=np.float64)
    ik = 1.0 / k
    return np.array([
        [c * ik, -s * ik, cx - ik * (c * cxo - s * cyo)],
        [s * ik, c * ik, cy - ik * (s * cxo + c * cyo)],
    ], dtype=np.float64)


def apply_affine(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a (2, 3) affine to (N, 2) points (float64)."""
    p = np.asarray(pts, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    return p @ m[:, :2].T + m[:, 2]


def center_scale(center: Sequence[float], size: Sequence[float], padding: float,
                 input_w: int, input_h: int) -> tuple[np.ndarray, np.ndarray]:
    """mmpose TopDownGetBboxCenterScale + the aspect fix of TopDownAffine.

    ``size`` is the person box (width, height) in the upright frame. It is multiplied by
    ``padding`` (1.25), then the short side is grown so that ``w / h == input_w / input_h``.
    Returns ``(center (2,), scale (2,))`` in float64.
    """
    w = float(size[0]) * padding
    h = float(size[1]) * padding
    aspect = input_w / input_h
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return np.asarray(center, dtype=np.float64).copy(), np.array([w, h], dtype=np.float64)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two axis-aligned boxes (x1, y1, x2, y2), continuous areas."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, ix) * max(0.0, iy)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class PersonBox:
    """A person box: an upright-frame rectangle (rotated by ``upright_deg`` in the image).

    ``center`` is in image pixels; ``size`` = (width, height) measured along the upright
    axes (:func:`upright_axes`). For ``upright_deg`` in {0, 90, 180, 270} the rectangle is
    axis-aligned in the image too.
    """

    center: np.ndarray
    size: np.ndarray
    upright_deg: float = 0.0
    score: float = 0.0
    source: str = ""  # "detector" | "tracker" | "full"

    def corners(self) -> np.ndarray:
        """(4, 2) image coordinates: upright top-left, top-right, bottom-right, bottom-left."""
        ex, ey = upright_axes(self.upright_deg)
        hw, hh = 0.5 * float(self.size[0]), 0.5 * float(self.size[1])
        c = np.asarray(self.center, dtype=np.float64)
        return np.array([c - hw * ex - hh * ey, c + hw * ex - hh * ey,
                         c + hw * ex + hh * ey, c - hw * ex + hh * ey])

    def bounds(self) -> tuple[float, float, float, float]:
        """Axis-aligned image bounds (x1, y1, x2, y2) of the rectangle."""
        p = self.corners()
        return (float(p[:, 0].min()), float(p[:, 1].min()),
                float(p[:, 0].max()), float(p[:, 1].max()))

    @staticmethod
    def from_points(points: np.ndarray, upright_deg: float, expand: float = 0.0,
                    score: float = 0.0, source: str = "") -> "PersonBox":
        """Upright-frame bounding rectangle of image points, each side pushed out by
        ``expand`` x the extent (SPEC 4.7 step 3 uses 0.10 for the tracker)."""
        ex, ey = upright_axes(upright_deg)
        p = np.asarray(points, dtype=np.float64)
        a = p @ ex
        b = p @ ey
        a1, a2, b1, b2 = a.min(), a.max(), b.min(), b.max()
        w, h = a2 - a1, b2 - b1
        a1, a2 = a1 - expand * w, a2 + expand * w
        b1, b2 = b1 - expand * h, b2 + expand * h
        ca, cb = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
        return PersonBox(center=ca * ex + cb * ey, size=np.array([a2 - a1, b2 - b1]),
                         upright_deg=float(upright_deg), score=float(score), source=source)


# --------------------------------------------------------------------------------------------
# Detector letterbox and decoding (SPEC 4.7 step 4)
# --------------------------------------------------------------------------------------------


def upright_origin(theta_q: int, img_w: int, img_h: int) -> np.ndarray:
    """Image pixel that becomes the top-left pixel of the image rotated clockwise by
    ``theta_q`` (a multiple of 90; equals ``cv2.rotate`` for 90/180/270)."""
    t = int(theta_q) % 360
    table = {0: (0, 0), 90: (0, img_h - 1), 180: (img_w - 1, img_h - 1), 270: (img_w - 1, 0)}
    if t not in table:
        raise ValueError(f"theta_q must be a multiple of 90, got {theta_q}")
    return np.array(table[t], dtype=np.float64)


def letterbox_inverse(img_w: int, img_h: int, theta_q: int, det_w: int,
                      det_h: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Inverse map of the detector letterbox: detector-input pixel -> image pixel.

    The upright image (the image rotated clockwise by ``theta_q``) of size ``(w', h')`` is
    scaled by ``s = min(det_w / w', det_h / h')`` and placed top-left aligned; the rest is
    the pad value. Letterbox pixel ``(u, v)`` shows upright pixel ``(u / s, v / s)``, i.e.
    image pixel ``O + (u / s) e_x + (v / s) e_y`` (:func:`upright_origin`,
    :func:`upright_axes`). Detector boxes map back with the same matrix (``box / s``, then
    the rotation).

    Returns ``(inv (2, 3), s, (w', h'))``.
    """
    t = int(theta_q) % 360
    uw, uh = (img_w, img_h) if t in (0, 180) else (img_h, img_w)
    s = min(det_w / uw, det_h / uh)
    ex, ey = upright_axes(t)
    o = upright_origin(t, img_w, img_h)
    inv = np.array([[ex[0] / s, ey[0] / s, o[0]],
                    [ex[1] / s, ey[1] / s, o[1]]], dtype=np.float64)
    return inv, float(s), (uw, uh)


def decode_detections(dets: np.ndarray, labels: np.ndarray, lb_inv: np.ndarray,
                      upright_deg: float, score_threshold: float = 0.3,
                      person_label: int = 0) -> list[PersonBox]:
    """Keep person detections with ``score >= score_threshold`` and map them to the image.

    ``dets`` is ``(N, 5)`` or ``(1, N, 5)`` (x1, y1, x2, y2, score in letterbox pixels),
    ``labels`` ``(N,)`` or ``(1, N)``. Each box's four corners go through ``lb_inv``; the
    result is the upright-frame (``upright_deg``) bounding rectangle of the mapped corners
    (exact when ``upright_deg`` is the detector's quarter turn). Order is preserved.
    """
    d = np.asarray(dets, dtype=np.float32).reshape(-1, 5)
    lab = np.asarray(labels).reshape(-1)
    out: list[PersonBox] = []
    for i in range(d.shape[0]):
        score = float(d[i, 4])
        if int(lab[i]) != person_label or not score >= score_threshold:
            continue
        x1, y1, x2, y2 = (float(v) for v in d[i, :4])
        corners = apply_affine(lb_inv, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
        out.append(PersonBox.from_points(corners, upright_deg, 0.0, score, "detector"))
    return out


def select_detection(candidates: Sequence[PersonBox],
                     prev_bounds: Sequence[float] | None) -> int | None:
    """Index of the candidate with the highest ``score * (0.5 + 0.5 * IoU(prev))`` (just
    ``score`` without a previous box); the first one wins ties. ``None`` if empty."""
    best, best_val = None, -math.inf
    for i, c in enumerate(candidates):
        val = c.score if prev_bounds is None else c.score * (0.5 + 0.5 * iou(c.bounds(), prev_bounds))
        if val > best_val:
            best, best_val = i, val
    return best


# --------------------------------------------------------------------------------------------
# Affine samplers (SPEC 4.7 step 5)
# --------------------------------------------------------------------------------------------


def _taps(inv_warp: np.ndarray, out_w: int, out_h: int):
    """Integer top-left tap and fractional weights for every output pixel."""
    m = np.asarray(inv_warp, dtype=np.float64)
    u = np.arange(out_w, dtype=np.float64)[None, :]
    v = np.arange(out_h, dtype=np.float64)[:, None]
    xs = m[0, 0] * u + m[0, 1] * v + m[0, 2]
    ys = m[1, 0] * u + m[1, 1] * v + m[1, 2]
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    fx = xs - x0
    fy = ys - y0
    return x0.astype(np.int64), y0.astype(np.int64), fx, fy


def _bilinear(values_at, x0: np.ndarray, y0: np.ndarray, fx: np.ndarray, fy: np.ndarray):
    """Sum of the 4 taps; ``values_at(xi, yi)`` returns per-pixel arrays (or a tuple of them)."""
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    acc = None
    for dx, dy, w in ((0, 0, w00), (1, 0, w10), (0, 1, w01), (1, 1, w11)):
        vals = values_at(x0 + dx, y0 + dy)
        if not isinstance(vals, tuple):
            vals = (vals,)
        if acc is None:
            acc = [w * a for a in vals]
        else:
            for j, a in enumerate(vals):
                acc[j] += w * a
    return acc


def _normalise(r: np.ndarray, g: np.ndarray, b: np.ndarray, mean: Sequence[float],
               std: Sequence[float], to_rgb: bool) -> np.ndarray:
    chans = (r, g, b) if to_rgb else (b, g, r)
    out = np.empty((3,) + r.shape, dtype=np.float32)
    for i, c in enumerate(chans):
        out[i] = (np.clip(c, 0.0, 255.0) - float(mean[i])) / float(std[i])
    return out


def sample_yuv_affine(y: np.ndarray, u: np.ndarray, v: np.ndarray, inv_warp: np.ndarray,
                      out_w: int, out_h: int, mean: Sequence[float], std: Sequence[float],
                      to_rgb: bool = True, *, border: float = 0.0) -> np.ndarray:
    """Sample a YUV 4:2:0 image through ``inv_warp`` into a normalised (3, H, W) float32 tensor.

    ``y`` is ``(h, w)`` uint8; ``u``/``v`` are ``(ceil(h/2), ceil(w/2))`` (any strides, so
    I420 planes, NV21 / NV12 de-interleaved views and Camera2 planes all work). For each
    output pixel: bilinear interpolation of ``Y``, ``U-128``, ``V-128`` over the 4 source
    taps, where a tap ``(xi, yi)`` reads chroma ``(xi >> 1, yi >> 1)`` and a tap outside the
    image reads ``(border, 0, 0)`` (= RGB grey ``border``); then BT.601 full-range to RGB,
    clamp to [0, 255], ``(c - mean[i]) / std[i]`` with channel order RGB (``to_rgb``) or BGR.
    ``mean``/``std`` are given in output channel order.
    """
    y = np.asarray(y)
    u = np.asarray(u)
    v = np.asarray(v)
    h, w = y.shape
    ch, cw = (h + 1) // 2, (w + 1) // 2
    if u.shape != (ch, cw) or v.shape != (ch, cw):
        raise ValueError(f"chroma planes must be {(ch, cw)}, got {u.shape} / {v.shape}")
    yf = y.astype(np.float64)
    uf = u.astype(np.float64) - 128.0
    vf = v.astype(np.float64) - 128.0
    x0, y0, fx, fy = _taps(inv_warp, out_w, out_h)
    bval = float(border)

    def at(xi: np.ndarray, yi: np.ndarray):
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        xc = np.clip(xi, 0, w - 1)
        yc = np.clip(yi, 0, h - 1)
        yy = np.where(inside, yf[yc, xc], bval)
        uu = np.where(inside, uf[yc >> 1, xc >> 1], 0.0)
        vv = np.where(inside, vf[yc >> 1, xc >> 1], 0.0)
        return yy, uu, vv

    ys, us, vs = _bilinear(at, x0, y0, fx, fy)
    k = BT601_FULL
    r = ys + k["rv"] * vs
    g = ys - k["gu"] * us - k["gv"] * vs
    b = ys + k["bu"] * us
    return _normalise(r, g, b, mean, std, to_rgb)


def sample_bgr_affine(img_bgr: np.ndarray, inv_warp: np.ndarray, out_w: int, out_h: int,
                      mean: Sequence[float], std: Sequence[float], to_rgb: bool = True, *,
                      border: float = 0.0) -> np.ndarray:
    """Same as :func:`sample_yuv_affine` for an (h, w, 3) BGR image (uint8 or float)."""
    img = np.asarray(img_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an (h, w, 3) BGR image, got {img.shape}")
    h, w = img.shape[:2]
    f = img.astype(np.float64)
    x0, y0, fx, fy = _taps(inv_warp, out_w, out_h)
    bval = float(border)

    def at(xi: np.ndarray, yi: np.ndarray):
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        px = f[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        return tuple(np.where(inside, px[..., c], bval) for c in range(3))

    bb, gg, rr = _bilinear(at, x0, y0, fx, fy)
    return _normalise(rr, gg, bb, mean, std, to_rgb)


# --------------------------------------------------------------------------------------------
# YUV helpers
# --------------------------------------------------------------------------------------------


def _round_half_up(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5)


def bgr_to_i420(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BT.601 full-range BGR -> I420 planes (uint8). Chroma = mean of each 2x2 block of the
    full-resolution U/V (edge-replicated for odd sizes); all values rounded half up."""
    img = np.asarray(img_bgr, dtype=np.float64)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    yy = 0.299 * r + 0.587 * g + 0.114 * b
    uu = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    vv = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    h, w = yy.shape
    ph, pw = h + (h & 1), w + (w & 1)

    def sub(c: np.ndarray) -> np.ndarray:
        c = np.pad(c, ((0, ph - h), (0, pw - w)), mode="edge")
        c = (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2]) * 0.25
        return np.clip(_round_half_up(c), 0, 255).astype(np.uint8)

    y8 = np.clip(_round_half_up(yy), 0, 255).astype(np.uint8)
    return y8, sub(uu), sub(vv)


def yuv_to_bgr(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(h, w, 3) float64 BGR image of YUV 4:2:0 planes with nearest chroma, *not* clamped:
    the virtual full-resolution image that :func:`sample_yuv_affine` interpolates."""
    y = np.asarray(y, dtype=np.float64)
    h, w = y.shape
    uu = np.asarray(u, dtype=np.float64).repeat(2, 0).repeat(2, 1)[:h, :w] - 128.0
    vv = np.asarray(v, dtype=np.float64).repeat(2, 0).repeat(2, 1)[:h, :w] - 128.0
    k = BT601_FULL
    return np.stack([y + k["bu"] * uu, y - k["gu"] * uu - k["gv"] * vv, y + k["rv"] * vv], -1)


def i420_bytes(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    """Planar I420 buffer: Y plane, then U, then V (tightly packed)."""
    return (np.ascontiguousarray(y, np.uint8).tobytes() + np.ascontiguousarray(u, np.uint8).tobytes()
            + np.ascontiguousarray(v, np.uint8).tobytes())


def nv21_bytes(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    """NV21 buffer: Y plane, then interleaved V, U (V first)."""
    vu = np.stack([np.asarray(v, np.uint8), np.asarray(u, np.uint8)], -1)
    return np.ascontiguousarray(y, np.uint8).tobytes() + np.ascontiguousarray(vu).tobytes()


def i420_from_bytes(buf: bytes, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split an I420 buffer into (y, u, v) views."""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    a = np.frombuffer(buf, dtype=np.uint8)
    if a.size != w * h + 2 * cw * ch:
        raise ValueError("I420 buffer size mismatch")
    y = a[: w * h].reshape(h, w)
    u = a[w * h: w * h + cw * ch].reshape(ch, cw)
    v = a[w * h + cw * ch:].reshape(ch, cw)
    return y, u, v


def nv21_from_bytes(buf: bytes, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split an NV21 buffer into (y, u, v) strided views (no copy)."""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    a = np.frombuffer(buf, dtype=np.uint8)
    if a.size != w * h + 2 * cw * ch:
        raise ValueError("NV21 buffer size mismatch")
    y = a[: w * h].reshape(h, w)
    vu = a[w * h:].reshape(ch, cw, 2)
    return y, vu[..., 1], vu[..., 0]


# --------------------------------------------------------------------------------------------
# SimCC decode (SPEC 4.7 step 6)
# --------------------------------------------------------------------------------------------


def _simcc_axis(s: np.ndarray, refine: bool) -> tuple[np.ndarray, np.ndarray]:
    k, n = s.shape
    rows = np.arange(k)
    i = np.argmax(s, axis=1)
    c = s[rows, i].astype(np.float64)
    d = np.zeros(k, dtype=np.float64)
    if refine and n >= 3:
        inner = (i > 0) & (i < n - 1)
        left = s[rows, np.clip(i - 1, 0, n - 1)].astype(np.float64)
        right = s[rows, np.clip(i + 1, 0, n - 1)].astype(np.float64)
        den = left - 2.0 * c + right
        ok = inner & (den < 0.0)
        # Vertex of the parabola through (-1, l), (0, c), (1, r).
        d[ok] = np.clip(0.5 * (left[ok] - right[ok]) / den[ok], -0.5, 0.5)
    return i.astype(np.float64) + d, c


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, split_ratio: float = 2.0,
                 refine: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Decode SimCC outputs (``(K, Wx)``/``(K, Wy)`` or with a leading batch of 1).

    Per keypoint and axis: ``i = argmax`` (first on ties); if ``refine`` and ``0 < i < n-1``
    and ``den = l - 2c + r < 0``: ``d = clamp(0.5 (l - r) / den, -0.5, 0.5)`` else ``d = 0``;
    location in model-input pixels ``(i + d) / split_ratio``. ``conf = 0.5 (max_x + max_y)``;
    keypoints with ``conf <= 0`` are invalid: location (-1, -1), conf 0 (as mmpose).
    Returns ``(locs (K, 2) float64, conf (K,) float64)``.
    """
    sx = np.asarray(simcc_x, dtype=np.float32)
    sy = np.asarray(simcc_y, dtype=np.float32)
    if sx.ndim == 3:
        sx = sx.reshape(-1, sx.shape[-1])
    if sy.ndim == 3:
        sy = sy.reshape(-1, sy.shape[-1])
    if sx.shape[0] != sy.shape[0]:
        raise ValueError(f"keypoint count mismatch: {sx.shape} vs {sy.shape}")
    px, mx = _simcc_axis(sx, refine)
    py, my = _simcc_axis(sy, refine)
    conf = 0.5 * (mx + my)
    locs = np.stack([px, py], axis=1) / float(split_ratio)
    invalid = ~(conf > 0.0)
    locs[invalid] = -1.0
    conf = np.where(invalid, 0.0, conf)
    return locs, conf


# --------------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------------


class _BgrSource:
    def __init__(self, img: np.ndarray) -> None:
        self.img = np.asarray(img)
        self.h, self.w = self.img.shape[:2]

    def sample(self, inv, out_w, out_h, mean, std, to_rgb, border) -> np.ndarray:
        return sample_bgr_affine(self.img, inv, out_w, out_h, mean, std, to_rgb, border=border)


class _YuvSource:
    def __init__(self, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        self.y, self.u, self.v = np.asarray(y), np.asarray(u), np.asarray(v)
        self.h, self.w = self.y.shape

    def sample(self, inv, out_w, out_h, mean, std, to_rgb, border) -> np.ndarray:
        return sample_yuv_affine(self.y, self.u, self.v, inv, out_w, out_h, mean, std, to_rgb,
                                 border=border)


@dataclass
class Pose2DResult:
    """Everything the phone puts into a FRAME packet, plus intermediates for debugging."""

    keypoints: np.ndarray  # (K, 3) float32: x, y (image px), conf; all 0 when no person
    bbox: tuple[float, float, float, float]  # image bounds of the person box (0s: none)
    score: float  # detector score, or mean tracker keypoint confidence
    person: bool
    box_source: str = ""  # "detector" | "tracker" | "full" | ""
    upright_deg: float = 0.0
    box: PersonBox | None = None
    center: np.ndarray | None = None  # crop centre (image px)
    scale: np.ndarray | None = None  # crop size (upright px) after padding + aspect fix
    warp: np.ndarray | None = None  # (2, 3) image -> model input
    inv_warp: np.ndarray | None = None  # (2, 3) model input -> image
    det_ran: bool = False
    det_ms: float = 0.0
    infer_ms: float = 0.0  # detector + pose, wall time
    extra: dict = field(default_factory=dict)


class TopDownPose2D:
    """Detector + tracker + top-down SimCC pose model, exactly as the phone runs it.

    ``model_dir`` is a directory written by :func:`kifive_hub.models.fetch` (``meta.json``,
    ``pose.onnx`` and optionally ``det.onnx``; without a detector the whole upright image is
    used as the person box). The object keeps tracker state between calls; use one instance
    per camera and :meth:`reset` when the stream restarts.
    """

    def __init__(self, model_dir: Path | str, providers: list[str] | None = None, *,
                 detector_interval: int = 30, track_conf: float = 0.3,
                 track_min_kpts: int = 6, track_expand: float = 0.10,
                 replace_iou: float = 0.5, refine: bool = True,
                 intra_op_num_threads: int | None = None) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        self.meta = load_meta(self.model_dir)
        pose = self.meta["pose"]
        self.input_w = int(pose["input_w"])
        self.input_h = int(pose["input_h"])
        self.split_ratio = float(pose.get("simcc_split_ratio", 2.0))
        self.mean = tuple(float(x) for x in pose["mean"])
        self.std = tuple(float(x) for x in pose["std"])
        self.pose_rgb = str(pose.get("color", "RGB")).upper() == "RGB"
        self.padding = float(pose.get("bbox_padding", 1.25))
        self.num_kpts = int(self.meta["num_kpts"])
        self.detector_interval = max(1, int(detector_interval))
        self.track_conf = float(track_conf)
        self.track_min_kpts = int(track_min_kpts)
        self.track_expand = float(track_expand)
        self.replace_iou = float(replace_iou)
        self.refine = bool(refine)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        if intra_op_num_threads is not None:
            so.intra_op_num_threads = int(intra_op_num_threads)
        prov = providers or ["CPUExecutionProvider"]
        self.pose_sess = ort.InferenceSession(str(self.model_dir / pose["file"]), so, providers=prov)
        self._pose_in = self.pose_sess.get_inputs()[0].name
        names = [o.name for o in self.pose_sess.get_outputs()]
        self._pose_out = (["simcc_x", "simcc_y"] if {"simcc_x", "simcc_y"} <= set(names)
                          else names[:2])

        det = self.meta.get("det")
        self.det_sess = None
        if det and (self.model_dir / det["file"]).is_file():
            self.det_w = int(det["input_w"])
            self.det_h = int(det["input_h"])
            self.det_rgb = str(det.get("color", "BGR")).upper() == "RGB"
            self.det_pad = float(det.get("pad_value", 114))
            self.det_thr = float(det.get("score_threshold", 0.3))
            self.det_label = int(det.get("person_label", 0))
            self.det_sess = ort.InferenceSession(str(self.model_dir / det["file"]), so,
                                                 providers=prov)
            self._det_in = self.det_sess.get_inputs()[0].name
            dnames = [o.name for o in self.det_sess.get_outputs()]
            self._det_out = (["dets", "labels"] if {"dets", "labels"} <= set(dnames)
                             else dnames[:2])
        self.reset()

    # ---- state -------------------------------------------------------------------------

    def reset(self) -> None:
        """Forget the tracked person (the next frame runs the detector)."""
        self._prev_kpts: np.ndarray | None = None
        self._last_box: PersonBox | None = None
        self._since_det = self.detector_interval

    # ---- model calls -------------------------------------------------------------------

    def run_pose_tensor(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the pose model on a (3, H, W) or (1, 3, H, W) tensor -> (simcc_x, simcc_y)
        without the batch dim."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        sx, sy = self.pose_sess.run(self._pose_out, {self._pose_in: x})
        return sx[0], sy[0]

    def run_detector_tensor(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the detector on a (3, 416, 416) tensor -> (dets (N, 5), labels (N,))."""
        if self.det_sess is None:
            raise RuntimeError("no detector model in " + str(self.model_dir))
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        dets, labels = self.det_sess.run(self._det_out, {self._det_in: x})
        return dets.reshape(-1, 5), labels.reshape(-1)

    # ---- pipeline steps ----------------------------------------------------------------

    def detector_input(self, src: Any, upright_deg: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Letterboxed detector tensor (3, det_h, det_w) of the quarter-turn upright image,
        plus the letterbox inverse matrix and scale."""
        tq = quantize_upright(upright_deg)
        inv, s, _ = letterbox_inverse(src.w, src.h, tq, self.det_w, self.det_h)
        x = src.sample(inv, self.det_w, self.det_h, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
                       self.det_rgb, self.det_pad)
        return x, inv, s

    def detect(self, src: Any, upright_deg: float) -> list[PersonBox]:
        """Run the detector and return the person candidates in image coordinates."""
        x, inv, _ = self.detector_input(src, upright_deg)
        dets, labels = self.run_detector_tensor(x)
        return decode_detections(dets, labels, inv, upright_deg, self.det_thr, self.det_label)

    def tracked_box(self, kpts: np.ndarray | None, upright_deg: float) -> PersonBox | None:
        """Box for the next frame from this frame's keypoints (SPEC 4.7 step 3), or None."""
        if kpts is None:
            return None
        body = np.asarray(kpts, dtype=np.float64)[: min(TRACK_KPT_COUNT, len(kpts))]
        ok = body[:, 2] >= self.track_conf
        if int(ok.sum()) < self.track_min_kpts:
            return None
        box = PersonBox.from_points(body[ok, :2], upright_deg, self.track_expand,
                                    float(body[ok, 2].mean()), "tracker")
        if not np.all(np.isfinite(box.size)) or float(box.size.max()) < 1.0:
            return None
        return box

    def crop(self, src: Any, box: PersonBox, upright_deg: float):
        """Model input tensor for a person box: returns (x, center, scale, warp, inv)."""
        center, scale = center_scale(box.center, box.size, self.padding, self.input_w,
                                     self.input_h)
        rot = -float(upright_deg)  # mmpose's rot turns content counter-clockwise
        warp = warp_matrix(center, scale, rot, self.input_w, self.input_h)
        inv = warp_matrix(center, scale, rot, self.input_w, self.input_h, inv=True)
        x = src.sample(inv, self.input_w, self.input_h, self.mean, self.std, self.pose_rgb, 0.0)
        return x, center, scale, warp, inv

    def estimate(self, src: Any, box: PersonBox, upright_deg: float):
        """Crop + pose model + decode -> (keypoints (K, 3) float32, crop info)."""
        x, center, scale, warp, inv = self.crop(src, box, upright_deg)
        sx, sy = self.run_pose_tensor(x)
        locs, conf = decode_simcc(sx, sy, self.split_ratio, self.refine)
        pts = apply_affine(inv, locs)
        kpts = np.zeros((locs.shape[0], 3), dtype=np.float32)
        valid = conf > 0.0
        kpts[valid, 0:2] = pts[valid]
        kpts[valid, 2] = conf[valid]
        return kpts, (center, scale, warp, inv)

    def _process(self, src: Any, upright_deg: float) -> Pose2DResult:
        t0 = time.perf_counter()
        theta = float(upright_deg) % 360.0
        prev_bounds = self._last_box.bounds() if self._last_box is not None else None
        tracked = self.tracked_box(self._prev_kpts, theta)
        self._since_det += 1
        det_ran, det_ms = False, 0.0
        box: PersonBox | None = tracked
        if tracked is None or self._since_det >= self.detector_interval:
            if self.det_sess is not None:
                td = time.perf_counter()
                cands = self.detect(src, theta)
                det_ms = (time.perf_counter() - td) * 1e3
                det_ran = True
                self._since_det = 0
                i = select_detection(cands, prev_bounds)
                best = cands[i] if i is not None else None
                if tracked is None:
                    box = best
                elif best is not None and iou(best.bounds(), tracked.bounds()) < self.replace_iou:
                    box = best
            elif tracked is None:
                # No detector: the whole (upright) image is the person box.
                corners = np.array([[0, 0], [src.w - 1, 0], [src.w - 1, src.h - 1],
                                    [0, src.h - 1]], dtype=np.float64)
                box = PersonBox.from_points(corners, theta, 0.0, 0.0, "full")
                self._since_det = 0

        if box is None:
            self._prev_kpts = None
            self._last_box = None
            return Pose2DResult(
                keypoints=np.zeros((self.num_kpts, 3), dtype=np.float32),
                bbox=(0.0, 0.0, 0.0, 0.0), score=0.0, person=False, upright_deg=theta,
                det_ran=det_ran, det_ms=det_ms, infer_ms=(time.perf_counter() - t0) * 1e3)

        kpts, (center, scale, warp, inv) = self.estimate(src, box, theta)
        score = box.score
        if box.source == "full":
            body = kpts[: min(TRACK_KPT_COUNT, len(kpts))]
            ok = body[:, 2] >= self.track_conf
            score = float(body[ok, 2].mean()) if ok.any() else 0.0
        self._prev_kpts = kpts
        self._last_box = box
        return Pose2DResult(
            keypoints=kpts, bbox=box.bounds(), score=float(score), person=True,
            box_source=box.source, upright_deg=theta, box=box, center=center, scale=scale,
            warp=warp, inv_warp=inv, det_ran=det_ran, det_ms=det_ms,
            infer_ms=(time.perf_counter() - t0) * 1e3)

    # ---- public entry points -------------------------------------------------------------

    def process_bgr(self, image_bgr: np.ndarray, upright_deg: float = 0.0) -> Pose2DResult:
        """Run one frame given as an (h, w, 3) BGR image."""
        return self._process(_BgrSource(image_bgr), upright_deg)

    def process_yuv(self, y: np.ndarray, u: np.ndarray, v: np.ndarray,
                    upright_deg: float = 0.0) -> Pose2DResult:
        """Run one frame given as YUV 4:2:0 planes (see :func:`sample_yuv_affine`)."""
        return self._process(_YuvSource(y, u, v), upright_deg)

    def __call__(self, image_bgr: np.ndarray,
                 upright_deg: float = 0.0) -> tuple[np.ndarray, tuple, float]:
        """``(keypoints (K, 3), bbox (x1, y1, x2, y2), score)`` for one BGR frame."""
        r = self.process_bgr(image_bgr, upright_deg)
        return r.keypoints, r.bbox, r.score
