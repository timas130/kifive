"""ARKit-style face curves from 2D face keypoints (SPEC 7.7).

Per camera, size-normalised 2D ratios ("raw signals") are computed from the 68 iBUG points of
COCO-WholeBody (face index ``f`` = keypoint ``23 + f``), in a face-aligned 2D frame (up = nasion
minus subnasale, i.e. the rigid nose line). Ratios divide a vertical distance by a vertical
reference (nose length) or a horizontal one by a horizontal reference (outer eye corner distance),
so head pitch / roll and image scale cancel to first order.

=========  ====================================================  ===========================
raw        definition                                            curves
=========  ====================================================  ===========================
jaw        |subnasale - chin| / nose                             JawOpen
lipgap     |inner upper lip - inner lower lip| / nose            (lips open; MouthClose,
                                                                 MouthFunnel / Pucker split)
mouth_w    |right corner - left corner| / eye corners            MouthPucker, MouthFunnel
smile_X    corner elevation above the mouth centre / nose        MouthSmileX (up), MouthFrownX (down)
stretch_X  corner lateral distance from the mouth centre         MouthStretchX
           / eye corners
ear_X      eye aspect ratio (mean lid opening / eye width)       EyeBlinkX (down), EyeWideX (up)
brow_in    inner brow height above the inner eye corners / nose  BrowInnerUp
brow_X     outer brow height above the outer eye corner / nose   BrowOuterUpX (up), BrowDownX (down)
=========  ====================================================  ===========================

Fusion: raw signals of all cameras are averaged with weights ``conf x frontality`` where
``frontality = max(0, cos(angle(head forward, direction head -> camera)))^2`` (from the solved head
rotation; a 2D symmetry proxy when no head rotation is known). Each raw signal is mapped through a
range learned online: extremes are the robust 5th / 95th percentiles of the recent history
(never closer to neutral than a per-signal prior span). Neutral is the mode of the history (the
most common, i.e. resting, value; for the one-sided jaw / lip-gap signals the mode of the lower
half), which unlike a bare percentile is not biased by measurement noise, or the median captured
by the "neutral face" action (``reset_neutral``) when that was used. Activations below a small
dead zone (default 0.08) are zeroed and the rest rescaled, so landmark noise at rest does not
twitch the avatar. Curves are clamped to [0, 1] and smoothed with a One Euro filter. "Left"/"Right" are the subject's sides (ARKit convention).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .filters import OneEuroFilter
from .skeleton import FACE_CURVE_NAMES, FACE_ORIGIN_W, FACE_REST_W

__all__ = [
    "FaceConfig",
    "FaceView",
    "FaceSolver",
    "RAW_NAMES",
    "face_raw_signals",
    "deform_face",
    "FACE_REST_W",
]

# iBUG 0-based indices
_CHIN, _NASION, _SUBNASALE, _NOSE_TIP = 8, 27, 33, 30
_R_EYE = (36, 37, 38, 39, 40, 41)   # outer, upper outer, upper inner, inner, lower inner, lower outer
_L_EYE = (42, 43, 44, 45, 46, 47)   # inner, upper inner, upper outer, outer, lower outer, lower inner
_R_CORNER, _L_CORNER = 48, 54
_UPPER_LIP_TOP, _LOWER_LIP_BOTTOM = 51, 57
_IN_UP, _IN_LO = 62, 66
_R_BROW_OUT, _R_BROW_IN, _L_BROW_IN, _L_BROW_OUT = 17, 21, 22, 26

RAW_NAMES: tuple[str, ...] = (
    "jaw", "lipgap", "mouth_w", "smile_l", "smile_r", "stretch_l", "stretch_r",
    "ear_l", "ear_r", "brow_in", "brow_l", "brow_r",
)
_R = {n: i for i, n in enumerate(RAW_NAMES)}

#: iBUG points each raw signal depends on (for its confidence).
_RAW_POINTS: dict[str, tuple[int, ...]] = {
    "jaw": (_CHIN, _NASION, _SUBNASALE),
    "lipgap": (_IN_UP, _IN_LO, _NASION, _SUBNASALE),
    "mouth_w": (_R_CORNER, _L_CORNER, 36, 45),
    "smile_l": (_L_CORNER, _UPPER_LIP_TOP, _LOWER_LIP_BOTTOM, _NASION, _SUBNASALE),
    "smile_r": (_R_CORNER, _UPPER_LIP_TOP, _LOWER_LIP_BOTTOM, _NASION, _SUBNASALE),
    "stretch_l": (_L_CORNER, _UPPER_LIP_TOP, _LOWER_LIP_BOTTOM, 36, 45, _NASION, _SUBNASALE),
    "stretch_r": (_R_CORNER, _UPPER_LIP_TOP, _LOWER_LIP_BOTTOM, 36, 45, _NASION, _SUBNASALE),
    "ear_l": _L_EYE,
    "ear_r": _R_EYE,
    "brow_in": (_R_BROW_IN, _L_BROW_IN, 39, 42, _NASION, _SUBNASALE),
    "brow_l": (_L_BROW_OUT, 45, _NASION, _SUBNASALE),
    "brow_r": (_R_BROW_OUT, 36, _NASION, _SUBNASALE),
}

#: Signals whose rest state is their minimum (neutral = mode of the lower half of the history);
#: the others are bidirectional around a resting value (neutral = mode of the history).
_ONE_SIDED = frozenset({"jaw", "lipgap"})

#: Minimum distance between neutral and each extreme (raw units): (down, up). Rough adult
#: ranges, used until the percentiles have seen a wider range.
_PRIOR_SPAN: dict[str, tuple[float, float]] = {
    "jaw": (0.10, 0.40),
    "lipgap": (0.05, 0.40),
    "mouth_w": (0.12, 0.10),
    "smile_l": (0.10, 0.12), "smile_r": (0.10, 0.12),
    "stretch_l": (0.05, 0.06), "stretch_r": (0.05, 0.06),
    "ear_l": (0.22, 0.10), "ear_r": (0.22, 0.10),
    "brow_in": (0.08, 0.12),
    "brow_l": (0.08, 0.12), "brow_r": (0.08, 0.12),
}


@dataclass
class FaceConfig:
    enabled: bool = True
    min_conf: float = 0.3
    min_weight: float = 0.05            # minimum total fusion weight to update the curves
    min_face_px: float = 12.0           # minimum outer-eye-corner distance in pixels
    history: int = 1800                 # raw samples kept for the percentiles
    percentile_lo: float = 5.0
    percentile_hi: float = 95.0
    min_history: int = 30               # samples before percentiles are used
    refresh_every: int = 30             # ticks between percentile refreshes
    neutral_capture_s: float = 1.0
    mirror: bool = False                # swap Left/Right curve names (mirrored avatars)
    deadzone: float = 0.08              # activations below this are 0 (rescaled above), hides noise
    filter_min_cutoff: float = 2.0
    filter_beta: float = 1.0
    filter_d_cutoff: float = 1.0


@dataclass
class FaceView:
    """One camera's face observation for a tick."""

    device_id: str
    face_px: np.ndarray                      # (68, 3) x, y, conf (iBUG order)
    camera_center_w: np.ndarray | None = None


def _rot90(v: np.ndarray) -> np.ndarray:
    """Rotate 2D vectors by +90 degrees in image coordinates (x right, y down)."""
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def face_raw_signals(face: np.ndarray, min_conf: float = 0.3, min_face_px: float = 12.0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Raw ratio signals for ``C`` cameras.

    ``face`` ``(C, 68, 3)`` (x, y, conf). Returns ``(raw (C, R), conf (C, R))`` where ``conf`` is
    the minimum confidence of the points a signal uses (0 when below ``min_conf`` or degenerate).
    """
    face = np.asarray(face, dtype=np.float64)
    p = face[..., :2]
    c = np.nan_to_num(face[..., 2])
    C = face.shape[0]

    def pt(i):
        return p[:, i]

    up = pt(_NASION) - pt(_SUBNASALE)
    nose = np.linalg.norm(up, axis=-1)
    u = up / np.maximum(nose, 1e-9)[:, None]                 # face up (image coords)
    eye_r_out, eye_l_out = pt(36), pt(45)
    eyes = eye_l_out - eye_r_out
    iod = np.linalg.norm(eyes, axis=-1)
    # lateral axis toward the subject's left, perpendicular to up
    lat = _rot90(u)
    flip = np.sum(lat * eyes, axis=-1) < 0
    lat[flip] *= -1.0

    def dist(a, b):
        d = p[:, a] - p[:, b]
        return np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1])

    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.zeros((C, len(RAW_NAMES)))
        raw[:, _R["jaw"]] = dist(_SUBNASALE, _CHIN) / nose
        raw[:, _R["lipgap"]] = dist(_IN_UP, _IN_LO) / nose
        raw[:, _R["mouth_w"]] = dist(_R_CORNER, _L_CORNER) / iod
        # mouth centre between the outer upper / lower lip centres: when the jaw opens the
        # corners drop about half as far as the lower lip, so their elevation stays ~constant
        top = 0.5 * (pt(_UPPER_LIP_TOP) + pt(_LOWER_LIP_BOTTOM))
        for side, corner in (("l", _L_CORNER), ("r", _R_CORNER)):
            v = pt(corner) - top
            raw[:, _R[f"smile_{side}"]] = np.sum(v * u, axis=-1) / nose
            raw[:, _R[f"stretch_{side}"]] = np.abs(np.sum(v * lat, axis=-1)) / iod

        # eye aspect ratio: mean lid opening / eye width
        raw_ear_r = (dist(37, 41) + dist(38, 40)) / (2.0 * dist(36, 39))
        raw_ear_l = (dist(44, 46) + dist(43, 47)) / (2.0 * dist(45, 42))
        raw[:, _R["ear_l"]] = raw_ear_l
        raw[:, _R["ear_r"]] = raw_ear_r
        brow_in = 0.5 * (np.sum((pt(_R_BROW_IN) - pt(39)) * u, axis=-1)
                         + np.sum((pt(_L_BROW_IN) - pt(42)) * u, axis=-1))
        raw[:, _R["brow_in"]] = brow_in / nose
        raw[:, _R["brow_l"]] = np.sum((pt(_L_BROW_OUT) - pt(45)) * u, axis=-1) / nose
        raw[:, _R["brow_r"]] = np.sum((pt(_R_BROW_OUT) - pt(36)) * u, axis=-1) / nose

    conf = np.zeros_like(raw)
    for n, idx in _RAW_POINTS.items():
        conf[:, _R[n]] = c[:, list(idx)].min(axis=1)
    good = (conf >= min_conf) & np.isfinite(raw)
    good &= ((nose > 1e-6) & (iod >= min_face_px))[:, None]
    conf = np.where(good, conf, 0.0)
    raw = np.where(good, raw, 0.0)
    return raw, conf


def _frontality_2d(face: np.ndarray) -> np.ndarray:
    """Frontality proxy from left/right symmetry of the nose tip between the outer eye corners."""
    p = face[..., :2]
    dl = np.linalg.norm(p[:, _NOSE_TIP] - p[:, 45], axis=-1)
    dr = np.linalg.norm(p[:, _NOSE_TIP] - p[:, 36], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        asym = np.abs(dl - dr) / np.maximum(dl + dr, 1e-9)
    return np.clip(1.0 - 2.0 * asym, 0.0, 1.0) ** 2


class _Ranges:
    """Online neutral / extreme estimation for all raw signals (vectorised)."""

    def __init__(self, cfg: FaceConfig) -> None:
        self.cfg = cfg
        R = len(RAW_NAMES)
        self.span_down = np.array([_PRIOR_SPAN[n][0] for n in RAW_NAMES])
        self.span_up = np.array([_PRIOR_SPAN[n][1] for n in RAW_NAMES])
        self.hist = np.full((cfg.history, R), np.nan)
        self.count = np.zeros(R, dtype=np.int64)
        self.pos = 0
        self.ticks = 0
        self.neutral = np.full(R, np.nan)
        self.lo = np.full(R, np.nan)
        self.hi = np.full(R, np.nan)
        self.captured: np.ndarray | None = None
        self._capture_until: int | None = None
        self._capture_samples: list[np.ndarray] = []

    def reset_neutral(self, now_ns: int | None = None) -> None:
        self.hist[:] = np.nan
        self.count[:] = 0
        self.pos = 0
        self.captured = None
        self._capture_samples = []
        self._capture_until = -1 if now_ns is None else int(now_ns + self.cfg.neutral_capture_s * 1e9)
        self.neutral[:] = np.nan
        self.lo[:] = np.nan
        self.hi[:] = np.nan

    def add(self, now_ns: int, raw: np.ndarray, ok: np.ndarray) -> None:
        row = np.where(ok, raw, np.nan)
        self.hist[self.pos] = row
        self.pos = (self.pos + 1) % self.hist.shape[0]
        self.count += ok
        if self._capture_until is not None:
            if self._capture_until == -1:
                self._capture_until = int(now_ns + self.cfg.neutral_capture_s * 1e9)
            self._capture_samples.append(row)
            if now_ns >= self._capture_until:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    self.captured = np.nanmedian(np.array(self._capture_samples), axis=0)
                self._capture_until = None
                self._capture_samples = []
        self.ticks += 1
        first = np.isnan(self.neutral) & ok
        if np.any(first):
            # bootstrap so the curves are usable immediately
            self.neutral[first] = raw[first]
        if self.ticks % self.cfg.refresh_every == 0 or np.any(first):
            self._refresh()

    @staticmethod
    def _mode(v: np.ndarray, lo: float, hi: float, bins: int = 40) -> float:
        """Peak of a lightly smoothed histogram (the most common = resting value)."""
        if not hi > lo:
            return float(np.median(v))
        h, edges = np.histogram(v, bins=bins, range=(lo, hi))
        h = np.convolve(h.astype(np.float64), [1.0, 2.0, 3.0, 2.0, 1.0], mode="same")
        k = int(np.argmax(h))
        return 0.5 * float(edges[k] + edges[k + 1])

    def _refresh(self) -> None:
        enough = self.count >= self.cfg.min_history
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(self.hist, axis=0)
            if np.any(enough):
                lo = np.nanpercentile(self.hist[:, enough], self.cfg.percentile_lo, axis=0)
                hi = np.nanpercentile(self.hist[:, enough], self.cfg.percentile_hi, axis=0)
                self.lo[enough] = lo
                self.hi[enough] = hi
        neutral = med.copy()
        for r, name in enumerate(RAW_NAMES):
            if not enough[r]:
                continue
            col = self.hist[:, r]
            col = col[np.isfinite(col)]
            p1, p50, p99 = np.percentile(col, [1.0, 50.0, 99.0])
            if name in _ONE_SIDED:
                # rest = most common value among the lower half (robust to long open periods
                # and, unlike the bare 5th percentile, unbiased by measurement noise)
                col = col[col <= p50]
                neutral[r] = self._mode(col, float(p1), float(p50), bins=20)
            else:
                neutral[r] = self._mode(col, float(p1), float(p99))
        upd = np.isfinite(neutral) & (self.count >= 1)
        self.neutral[upd] = neutral[upd]
        if self.captured is not None:
            cap = np.isfinite(self.captured)
            self.neutral[cap] = self.captured[cap]

    def map(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(down, up) activations in [0, 1] for every raw signal."""
        n = self.neutral
        ext_up = np.fmax(self.hi, n + self.span_up)
        ext_dn = np.fmin(self.lo, n - self.span_down)
        ext_up = np.where(np.isfinite(ext_up), ext_up, n + self.span_up)
        ext_dn = np.where(np.isfinite(ext_dn), ext_dn, n - self.span_down)
        with np.errstate(invalid="ignore", divide="ignore"):
            up = (raw - n) / (ext_up - n)
            dn = (n - raw) / (n - ext_dn)
        dz = float(np.clip(self.cfg.deadzone, 0.0, 0.9))
        up = np.clip((np.nan_to_num(up) - dz) / (1.0 - dz), 0.0, 1.0)
        dn = np.clip((np.nan_to_num(dn) - dz) / (1.0 - dz), 0.0, 1.0)
        return dn, up


def _mirror_name(n: str) -> str:
    if n.endswith("Left"):
        return n[:-4] + "Right"
    if n.endswith("Right"):
        return n[:-5] + "Left"
    return n


class FaceSolver:
    """Fuses per-camera 2D face observations into ARKit curves."""

    def __init__(self, cfg: FaceConfig | None = None) -> None:
        self.cfg = cfg or FaceConfig()
        self.names = FACE_CURVE_NAMES
        self._ranges = _Ranges(self.cfg)
        self._filter = OneEuroFilter(len(self.names), 1, min_cutoff=self.cfg.filter_min_cutoff,
                                     beta=self.cfg.filter_beta, d_cutoff=self.cfg.filter_d_cutoff,
                                     hold_ns=500_000_000)
        self._values = np.zeros(len(self.names))
        self.last_weight = 0.0
        self.last_raw = np.zeros(len(RAW_NAMES))
        self.per_camera_weight: dict[str, float] = {}
        if self.cfg.mirror:
            self.out_names = tuple(_mirror_name(n) for n in self.names)
        else:
            self.out_names = self.names

    def reset(self) -> None:
        self._ranges = _Ranges(self.cfg)
        self._filter.reset()
        self._values[:] = 0.0

    def reset_neutral(self, now_ns: int | None = None) -> None:
        """The "neutral face" action: relearn the ranges, capturing neutral over the next second."""
        self._ranges.reset_neutral(now_ns)
        self._filter.reset()

    @property
    def neutral(self) -> dict[str, float]:
        return {n: float(v) for n, v in zip(RAW_NAMES, self._ranges.neutral)}

    def update(self, t_ns: int, views: list[FaceView], head_rot: np.ndarray | None = None,
               head_pos: np.ndarray | None = None) -> dict[str, float]:
        """One tick. ``head_rot`` (3, 3) global head rotation (rest faces -Y), ``head_pos`` (3,)."""
        if not self.cfg.enabled or not views:
            return self._output(t_ns, None)
        face = np.stack([v.face_px for v in views]).astype(np.float64)
        raw, conf = face_raw_signals(face, self.cfg.min_conf, self.cfg.min_face_px)
        # frontality per camera
        fr = None
        if head_rot is not None and head_pos is not None and np.all(np.isfinite(head_pos)) \
                and all(v.camera_center_w is not None for v in views):
            fwd = np.asarray(head_rot) @ np.array([0.0, -1.0, 0.0])
            cams = np.stack([np.asarray(v.camera_center_w, dtype=np.float64) for v in views])
            to_cam = cams - np.asarray(head_pos)[None, :]
            to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-9)
            fr = np.clip(to_cam @ fwd, 0.0, 1.0) ** 2
        if fr is None:
            fr = _frontality_2d(face)
        w = conf * fr[:, None]
        wsum = w.sum(axis=0)
        ok = wsum >= self.cfg.min_weight
        fused = np.where(ok, (w * raw).sum(axis=0) / np.maximum(wsum, 1e-12), np.nan)
        self.per_camera_weight = {v.device_id: float(fr[i] * conf[i].mean()) for i, v in enumerate(views)}
        self.last_weight = float(wsum.mean())
        if not np.any(ok):
            return self._output(t_ns, None)
        self.last_raw = fused
        self._ranges.add(t_ns, np.nan_to_num(fused), ok)
        dn, up = self._ranges.map(np.nan_to_num(fused))
        dn = np.where(ok, dn, np.nan)
        up = np.where(ok, up, np.nan)
        r = _R
        lips_open = up[r["lipgap"]]
        jaw = up[r["jaw"]]
        narrow = dn[r["mouth_w"]]
        vals = {
            "JawOpen": jaw,
            "MouthClose": np.clip(jaw - lips_open, 0.0, 1.0),
            "MouthFunnel": narrow * lips_open,
            "MouthPucker": narrow * (1.0 - lips_open),
            "MouthSmileLeft": up[r["smile_l"]],
            "MouthSmileRight": up[r["smile_r"]],
            "MouthFrownLeft": dn[r["smile_l"]],
            "MouthFrownRight": dn[r["smile_r"]],
            "MouthStretchLeft": up[r["stretch_l"]],
            "MouthStretchRight": up[r["stretch_r"]],
            "EyeBlinkLeft": dn[r["ear_l"]],
            "EyeBlinkRight": dn[r["ear_r"]],
            "EyeWideLeft": up[r["ear_l"]],
            "EyeWideRight": up[r["ear_r"]],
            "BrowInnerUp": up[r["brow_in"]],
            "BrowDownLeft": dn[r["brow_l"]],
            "BrowDownRight": dn[r["brow_r"]],
            "BrowOuterUpLeft": up[r["brow_l"]],
            "BrowOuterUpRight": up[r["brow_r"]],
        }
        x = np.array([vals[n] for n in self.names], dtype=np.float64)
        return self._output(t_ns, x)

    def _output(self, t_ns: int, x: np.ndarray | None) -> dict[str, float]:
        if x is None:
            x = np.full(len(self.names), np.nan)
        y, valid, _ = self._filter(t_ns, x[:, None], np.isfinite(x))
        y = y[:, 0]
        # held values decay to 0 once the filter drops them
        self._values = np.where(valid, np.clip(y, 0.0, 1.0), 0.0)
        return {n: float(v) for n, v in zip(self.out_names, self._values)}


# --------------------------------------------------------------------------------------------
# Synthetic expressions (tests, simulation)
# --------------------------------------------------------------------------------------------


def deform_face(points: np.ndarray | None = None, jaw_open: float = 0.0, blink_l: float = 0.0,
                blink_r: float = 0.0, smile_l: float = 0.0, smile_r: float = 0.0,
                pucker: float = 0.0, brow_up: float = 0.0) -> np.ndarray:
    """Deform the 68 iBUG points of a rest face (world rest frame, face toward -Y).

    ``points`` defaults to ``skeleton.FACE_REST_W``. Amounts are in [0, 1]:
    ``jaw_open`` rotates the jaw / lower lip about an axis near the ears (up to 22 deg);
    ``blink_*`` lowers the upper lids onto the lower lids; ``smile_*`` raises and widens the
    mouth corners; ``pucker`` narrows the mouth; ``brow_up`` raises the brows.
    """
    p = np.array(FACE_REST_W if points is None else points, dtype=np.float64, copy=True)
    o = FACE_ORIGIN_W
    # jaw: weights per point (lower face)
    if jaw_open:
        w = np.zeros(68)
        jaw_w = np.array([0.0, 0.05, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0, 1.0, 1.0, 0.9, 0.75, 0.55, 0.35, 0.15, 0.05, 0.0])
        w[0:17] = jaw_w
        w[[55, 56, 57, 58, 59]] = 1.0      # outer lower lip
        w[[65, 66, 67]] = 1.0              # inner lower lip
        w[[48, 54, 60, 64]] = 0.5          # corners
        ang = np.radians(22.0) * float(jaw_open)
        pivot = o + np.array([0.0, 0.07, 0.0])
        rel = p - pivot
        # rotation about +X (the subject's left): the chin moves down and slightly back
        c, s = np.cos(ang * w), np.sin(ang * w)
        y = rel[:, 1] * c - rel[:, 2] * s
        z = rel[:, 1] * s + rel[:, 2] * c
        p[:, 1] = pivot[1] + y
        p[:, 2] = pivot[2] + z
    for amt, upper, lower in ((blink_r, (37, 38), (41, 40)), (blink_l, (43, 44), (47, 46))):
        if amt:
            for u_i, l_i in zip(upper, lower):
                p[u_i, 2] = p[u_i, 2] + 0.95 * float(amt) * (p[l_i, 2] - p[u_i, 2])
    for amt, corners, sign in ((smile_r, (48, 60), -1.0), (smile_l, (54, 64), 1.0)):
        if amt:
            for ci in corners:
                p[ci, 2] += 0.010 * float(amt)
                p[ci, 0] += sign * 0.006 * float(amt)
    if pucker:
        for ci, sign in ((48, -1.0), (60, -1.0), (54, 1.0), (64, 1.0)):
            p[ci, 0] -= sign * 0.012 * float(pucker)
        p[48:68, 1] -= 0.008 * float(pucker)
    if brow_up:
        p[17:27, 2] += 0.010 * float(brow_up)
    return p
