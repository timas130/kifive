"""The KiFive skeleton (SPEC section 8), forward kinematics, keypoint marker model, body
proportions (SPEC 7.5) and the curve names (SPEC 7.7).

Skeleton facts:

* 64 bones named like the UE5 Mannequin; ``BONES`` is the wire order (parents precede children,
  ``root`` is index 0).
* Rest pose = T-pose, palms down, thumbs forward; every bone frame is world-aligned at rest
  (rest local rotation = rest global rotation = identity). The character faces ``-Y_W``, its left
  is ``+X_W``, up is ``+Z_W``. Rest local translation = parent-relative offset in world axes.
* ``REST_POS_W`` holds the rest global joint positions in hub-world metres.

Keypoint marker model: every keypoint of a layout is rigidly attached to one bone at a fixed
rest position (``keypoint_model``). The solver takes its rest direction pairs from these rest
positions, and synthetic actors (tests, ``sim.py``) generate keypoints from a posed skeleton
with :func:`keypoints_from_pose`, so both use one consistent definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import quat as Q
from .layouts import Layout

__all__ = [
    "BONES",
    "PARENTS",
    "BONE_INDEX",
    "NUM_BONES",
    "REST_POS_W",
    "REST_OFFSETS",
    "REST_TIPS_W",
    "FINGERS",
    "SIDES",
    "bone",
    "children_of",
    "rest_local_offsets",
    "fk",
    "fk_matrices",
    "local_from_global",
    "FACE_CURVE_NAMES",
    "CURVE_NAMES",
    "CONTACT_CURVES",
    "FACE_REST_W",
    "FACE_ORIGIN_W",
    "HEAD_TOP_REST_W",
    "KeypointModel",
    "keypoint_model",
    "keypoints_from_pose",
    "SEGMENTS",
    "REST_SEGMENTS",
    "STANDARD_LEG_LENGTH",
    "measure_segments",
    "leg_length",
    "ProportionsEstimator",
]

SIDES = ("l", "r")
FINGERS = ("index", "middle", "ring", "pinky")

# --------------------------------------------------------------------------------------------
# Bones and rest pose (SPEC 8). Left side values; right side mirrors x -> -x.
# --------------------------------------------------------------------------------------------

_CENTER: list[tuple[str, str | None, tuple[float, float, float]]] = [
    ("root", None, (0.0, 0.0, 0.0)),
    ("pelvis", "root", (0.0, 0.0, 0.95)),
    ("spine_01", "pelvis", (0.0, 0.0, 1.00)),
    ("spine_02", "spine_01", (0.0, 0.0, 1.08)),
    ("spine_03", "spine_02", (0.0, 0.0, 1.17)),
    ("spine_04", "spine_03", (0.0, 0.0, 1.27)),
    ("spine_05", "spine_04", (0.0, 0.0, 1.37)),
    ("neck_01", "spine_05", (0.0, 0.0, 1.47)),
    ("neck_02", "neck_01", (0.0, 0.0, 1.53)),
    ("head", "neck_02", (0.0, 0.0, 1.60)),
]

_ARM_L: list[tuple[str, str, tuple[float, float, float]]] = [
    ("clavicle_l", "spine_05", (0.03, 0.0, 1.42)),
    ("upperarm_l", "clavicle_l", (0.18, 0.0, 1.42)),
    ("lowerarm_l", "upperarm_l", (0.46, 0.0, 1.42)),
    ("hand_l", "lowerarm_l", (0.72, 0.0, 1.42)),
    ("thumb_01_l", "hand_l", (0.735, -0.025, 1.41)),
    ("thumb_02_l", "thumb_01_l", (0.765, -0.055, 1.405)),
    ("thumb_03_l", "thumb_02_l", (0.79, -0.075, 1.40)),
    ("index_metacarpal_l", "hand_l", (0.73, -0.02, 1.42)),
    ("index_01_l", "index_metacarpal_l", (0.81, -0.025, 1.42)),
    ("index_02_l", "index_01_l", (0.85, -0.025, 1.42)),
    ("index_03_l", "index_02_l", (0.875, -0.025, 1.42)),
    ("middle_metacarpal_l", "hand_l", (0.73, -0.005, 1.42)),
    ("middle_01_l", "middle_metacarpal_l", (0.815, -0.005, 1.42)),
    ("middle_02_l", "middle_01_l", (0.86, -0.005, 1.42)),
    ("middle_03_l", "middle_02_l", (0.888, -0.005, 1.42)),
    ("ring_metacarpal_l", "hand_l", (0.73, 0.01, 1.42)),
    ("ring_01_l", "ring_metacarpal_l", (0.81, 0.012, 1.42)),
    ("ring_02_l", "ring_01_l", (0.85, 0.012, 1.42)),
    ("ring_03_l", "ring_02_l", (0.877, 0.012, 1.42)),
    ("pinky_metacarpal_l", "hand_l", (0.73, 0.022, 1.42)),
    ("pinky_01_l", "pinky_metacarpal_l", (0.80, 0.028, 1.42)),
    ("pinky_02_l", "pinky_01_l", (0.83, 0.028, 1.42)),
    ("pinky_03_l", "pinky_02_l", (0.85, 0.028, 1.42)),
]

_LEG_L: list[tuple[str, str, tuple[float, float, float]]] = [
    ("thigh_l", "pelvis", (0.09, 0.0, 0.95)),
    ("calf_l", "thigh_l", (0.09, 0.0, 0.52)),
    ("foot_l", "calf_l", (0.09, 0.0, 0.09)),
    ("ball_l", "foot_l", (0.09, -0.13, 0.02)),
]

#: Rest positions of the end points that have no bone (finger tips), left side.
_TIPS_L: dict[str, tuple[float, float, float]] = {
    "thumb_tip_l": (0.81, -0.09, 1.40),
    "index_tip_l": (0.895, -0.025, 1.42),
    "middle_tip_l": (0.91, -0.005, 1.42),
    "ring_tip_l": (0.897, 0.012, 1.42),
    "pinky_tip_l": (0.867, 0.028, 1.42),
}


def _mirror(rows):
    out = []
    for name, par, (x, y, z) in rows:
        pr = par[:-2] + "_r" if par.endswith("_l") else par
        out.append((name[:-2] + "_r", pr, (-x, y, z)))
    return out


_ROWS = _CENTER + _ARM_L + _mirror(_ARM_L) + _LEG_L + _mirror(_LEG_L)

BONES: tuple[str, ...] = tuple(r[0] for r in _ROWS)
NUM_BONES = len(BONES)
BONE_INDEX: dict[str, int] = {n: i for i, n in enumerate(BONES)}
PARENTS: tuple[int, ...] = tuple(-1 if r[1] is None else BONE_INDEX[r[1]] for r in _ROWS)
REST_POS_W: np.ndarray = np.array([r[2] for r in _ROWS], dtype=np.float64)
REST_POS_W.setflags(write=False)
REST_TIPS_W: dict[str, np.ndarray] = {}
for _n, _p in _TIPS_L.items():
    REST_TIPS_W[_n] = np.array(_p)
    REST_TIPS_W[_n[:-2] + "_r"] = np.array((-_p[0], _p[1], _p[2]))

assert NUM_BONES == 64
assert all(p < i for i, p in enumerate(PARENTS))


def _offsets(pos: np.ndarray) -> np.ndarray:
    off = pos.copy()
    for i, p in enumerate(PARENTS):
        if p >= 0:
            off[i] = pos[i] - pos[p]
    return off


#: Standard rest local translations (parent-relative, metres, world axes).
REST_OFFSETS: np.ndarray = _offsets(np.asarray(REST_POS_W))
REST_OFFSETS.setflags(write=False)


def bone(name: str) -> int:
    """Index of a bone name."""
    return BONE_INDEX[name]


def children_of(i: int) -> tuple[int, ...]:
    return tuple(j for j, p in enumerate(PARENTS) if p == i)


def _levels() -> list[tuple[np.ndarray, np.ndarray]]:
    depth = [0] * NUM_BONES
    for i, p in enumerate(PARENTS):
        depth[i] = 0 if p < 0 else depth[p] + 1
    out = []
    for d in range(max(depth) + 1):
        idx = np.array([i for i in range(NUM_BONES) if depth[i] == d], dtype=np.intp)
        par = np.array([PARENTS[i] for i in idx], dtype=np.intp)
        out.append((idx, par))
    return out


_LEVELS = _levels()


# --------------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------------


def fk(local_rot: np.ndarray, local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global rotations ``(..., 64, 4)`` (wxyz) and positions ``(..., 64, 3)`` from locals.

    ``child_global = parent_global * (local_rot, local_pos)``: the local translation is expressed
    in the parent's frame. Vectorised over the depth levels of the tree and any leading axes.
    """
    local_rot = np.asarray(local_rot, dtype=np.float64)
    local_pos = np.asarray(local_pos, dtype=np.float64)
    lead = np.broadcast_shapes(local_rot.shape[:-2], local_pos.shape[:-2])
    local_rot = np.broadcast_to(local_rot, lead + (NUM_BONES, 4))
    local_pos = np.broadcast_to(local_pos, lead + (NUM_BONES, 3))
    g_rot = np.empty(lead + (NUM_BONES, 4))
    g_pos = np.empty(lead + (NUM_BONES, 3))
    idx, _ = _LEVELS[0]
    g_rot[..., idx, :] = local_rot[..., idx, :]
    g_pos[..., idx, :] = local_pos[..., idx, :]
    for idx, par in _LEVELS[1:]:
        pr = g_rot[..., par, :]
        g_rot[..., idx, :] = Q.mul(pr, local_rot[..., idx, :])
        g_pos[..., idx, :] = g_pos[..., par, :] + Q.rotate(pr, local_pos[..., idx, :])
    return Q.normalize(g_rot), g_pos


def fk_matrices(local_R: np.ndarray, local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`fk` with rotation matrices ``(64, 3, 3)`` (single pose, fast path)."""
    g_R = np.empty((NUM_BONES, 3, 3))
    g_pos = np.empty((NUM_BONES, 3))
    idx, _ = _LEVELS[0]
    g_R[idx] = local_R[idx]
    g_pos[idx] = local_pos[idx]
    for idx, par in _LEVELS[1:]:
        pr = g_R[par]
        g_R[idx] = pr @ local_R[idx]
        g_pos[idx] = g_pos[par] + np.einsum("nij,nj->ni", pr, local_pos[idx])
    return g_R, g_pos


def local_from_global(global_rot: np.ndarray) -> np.ndarray:
    """Local rotations ``L_i = G_parent^-1 * G_i`` from global quaternions ``(..., 64, 4)``."""
    global_rot = np.asarray(global_rot, dtype=np.float64)
    par = np.array([max(p, 0) for p in PARENTS])
    pq = global_rot[..., par, :]
    loc = Q.mul(Q.conj(pq), global_rot)
    loc[..., 0, :] = global_rot[..., 0, :]
    return loc


# --------------------------------------------------------------------------------------------
# Curves (SPEC 7.7)
# --------------------------------------------------------------------------------------------

#: ARKit curves in SPEC 7.7 order (PascalCase, subject's left/right).
FACE_CURVE_NAMES: tuple[str, ...] = (
    "JawOpen", "MouthClose", "MouthFunnel", "MouthPucker",
    "MouthSmileLeft", "MouthSmileRight", "MouthFrownLeft", "MouthFrownRight",
    "MouthStretchLeft", "MouthStretchRight",
    "EyeBlinkLeft", "EyeBlinkRight", "EyeWideLeft", "EyeWideRight",
    "BrowInnerUp", "BrowDownLeft", "BrowDownRight", "BrowOuterUpLeft", "BrowOuterUpRight",
)
CONTACT_CURVES: tuple[str, str] = ("kf_contact_l", "kf_contact_r")
#: All curves of the ``KiFive`` subject: ARKit curves, then the kf_* curves.
CURVE_NAMES: tuple[str, ...] = FACE_CURVE_NAMES + CONTACT_CURVES + ("kf_confidence",)


# --------------------------------------------------------------------------------------------
# Keypoint marker model
# --------------------------------------------------------------------------------------------

#: Face origin (between the eyes / nose root) in rest world coordinates.
FACE_ORIGIN_W = np.array([0.0, -0.09, 1.66])
FACE_ORIGIN_W.setflags(write=False)
_FACE_O = FACE_ORIGIN_W


def _face_rest() -> np.ndarray:
    """68 iBUG points (subject's sides) of a neutral adult face, rest world metres.

    A hand-built average face: width ~14 cm at the temples, chin 8 cm below the eyes, nose tip
    4 cm in front of the eye corners. Accuracy is irrelevant for the solver (it only needs a
    consistent rest definition); it matters for synthetic tests and simulation.
    """
    p = np.zeros((68, 3))
    # jaw contour 0..16: 0 = subject's right temple -> 8 chin -> 16 left temple
    th = (np.arange(17) - 8) / 8.0 * (np.pi / 2)
    p[0:17, 0] = 0.068 * np.sin(th)
    p[0:17, 1] = 0.07 - 0.08 * np.cos(th)
    p[0:17, 2] = 0.02 - 0.10 * np.cos(th)
    # right brow 17..21 (outer -> inner), left brow 22..26 (inner -> outer)
    bx = np.array([-0.058, -0.047, -0.035, -0.024, -0.014])
    bz = np.array([0.030, 0.038, 0.041, 0.040, 0.036])
    by = np.array([0.010, -0.002, -0.010, -0.015, -0.018])
    p[17:22] = np.stack((bx, by, bz), axis=1)
    p[22:27] = np.stack((-bx[::-1], by[::-1], bz[::-1]), axis=1)
    # nose bridge 27..30 (nasion -> tip)
    p[27:31] = np.stack((np.zeros(4), [-0.017, -0.024, -0.031, -0.040], [0.020, 0.003, -0.014, -0.030]), axis=1)
    # lower nose 31..35 (right ala -> subnasale -> left ala)
    p[31:36] = np.stack(([-0.016, -0.008, 0.0, 0.008, 0.016],
                         [-0.016, -0.022, -0.026, -0.022, -0.016],
                         [-0.036, -0.039, -0.041, -0.039, -0.036]), axis=1)
    # right eye 36..41: outer corner, upper outer, upper inner, inner corner, lower inner, lower outer
    ex = np.array([-0.045, -0.037, -0.025, -0.017, -0.025, -0.037])
    ez = np.array([0.012, 0.0165, 0.0165, 0.012, 0.0075, 0.0075])
    ey = np.array([-0.002, -0.009, -0.011, -0.008, -0.011, -0.009])
    p[36:42] = np.stack((ex, ey, ez), axis=1)
    # left eye 42..47: inner corner, upper inner, upper outer, outer corner, lower outer, lower inner
    order = [3, 2, 1, 0, 5, 4]
    p[42:48] = np.stack((-ex[order], ey[order], ez[order]), axis=1)
    # outer lips 48..59: right corner, upper right x2, top centre, upper left x2, left corner,
    # lower left x2, bottom centre, lower right x2
    ox = [-0.025, -0.016, -0.007, 0.0, 0.007, 0.016, 0.025, 0.017, 0.008, 0.0, -0.008, -0.017]
    oz = [-0.060, -0.054, -0.051, -0.052, -0.051, -0.054, -0.060, -0.067, -0.071, -0.072, -0.071, -0.067]
    oy = [-0.020, -0.030, -0.035, -0.036, -0.035, -0.030, -0.020, -0.030, -0.034, -0.035, -0.034, -0.030]
    p[48:60] = np.stack((ox, oy, oz), axis=1)
    # inner lips 60..67: right inner corner, upper right, upper centre, upper left, left inner
    # corner, lower left, lower centre, lower right
    ix = [-0.020, -0.008, 0.0, 0.008, 0.020, 0.008, 0.0, -0.008]
    iz = [-0.060, -0.058, -0.0575, -0.058, -0.060, -0.062, -0.0625, -0.062]
    iy = [-0.024, -0.031, -0.033, -0.031, -0.024, -0.031, -0.033, -0.031]
    p[60:68] = np.stack((ix, iy, iz), axis=1)
    return p + _FACE_O


#: Rest positions of the 68 iBUG face points (world metres).
FACE_REST_W: np.ndarray = _face_rest()
FACE_REST_W.setflags(write=False)
#: Halpe "head" keypoint (top of the head).
HEAD_TOP_REST_W = np.array([0.0, -0.03, 1.80])


def _named_rest_points() -> dict[str, tuple[str, np.ndarray]]:
    """Semantic keypoint name -> (bone, rest world position)."""
    P = {n: REST_POS_W[i] for i, n in enumerate(BONES)}
    pts: dict[str, tuple[str, np.ndarray]] = {}
    face_c = FACE_REST_W
    leye = face_c[42:48].mean(axis=0)
    reye = face_c[36:42].mean(axis=0)
    pts["nose"] = ("head", face_c[30])
    pts["left_eye"] = ("head", leye)
    pts["right_eye"] = ("head", reye)
    pts["left_ear"] = ("head", np.array([0.075, 0.0, 1.655]))
    pts["right_ear"] = ("head", np.array([-0.075, 0.0, 1.655]))
    for s, side in (("l", "left"), ("r", "right")):
        sx = 1.0 if s == "l" else -1.0
        pts[f"{side}_shoulder"] = (f"upperarm_{s}", P[f"upperarm_{s}"])
        pts[f"{side}_elbow"] = (f"lowerarm_{s}", P[f"lowerarm_{s}"])
        pts[f"{side}_wrist"] = (f"hand_{s}", P[f"hand_{s}"])
        pts[f"{side}_hip"] = (f"thigh_{s}", P[f"thigh_{s}"])
        pts[f"{side}_knee"] = (f"calf_{s}", P[f"calf_{s}"])
        pts[f"{side}_ankle"] = (f"foot_{s}", P[f"foot_{s}"])
        pts[f"{side}_big_toe"] = (f"foot_{s}", np.array([0.075 * sx, -0.19, 0.02]))
        pts[f"{side}_small_toe"] = (f"foot_{s}", np.array([0.125 * sx, -0.16, 0.02]))
        pts[f"{side}_heel"] = (f"foot_{s}", np.array([0.09 * sx, 0.05, 0.02]))
        # hand: k -> (bone, position)
        pts[f"{side}_hand_0"] = (f"hand_{s}", P[f"hand_{s}"])
        th = [f"thumb_01_{s}", f"thumb_02_{s}", f"thumb_03_{s}"]
        pts[f"{side}_hand_1"] = (th[0], P[th[0]])
        pts[f"{side}_hand_2"] = (th[1], P[th[1]])
        pts[f"{side}_hand_3"] = (th[2], P[th[2]])
        pts[f"{side}_hand_4"] = (th[2], REST_TIPS_W[f"thumb_tip_{s}"])
        for fi, finger in enumerate(FINGERS):
            base = 5 + 4 * fi
            b = [f"{finger}_01_{s}", f"{finger}_02_{s}", f"{finger}_03_{s}"]
            pts[f"{side}_hand_{base}"] = (b[0], P[b[0]])
            pts[f"{side}_hand_{base + 1}"] = (b[1], P[b[1]])
            pts[f"{side}_hand_{base + 2}"] = (b[2], P[b[2]])
            pts[f"{side}_hand_{base + 3}"] = (b[2], REST_TIPS_W[f"{finger}_tip_{s}"])
    for i in range(68):
        pts[f"face_{i}"] = ("head", face_c[i])
    pts["head"] = ("head", HEAD_TOP_REST_W)
    pts["neck"] = ("neck_01", P["neck_01"])
    pts["hip"] = ("pelvis", P["pelvis"])
    return pts


_NAMED_REST = _named_rest_points()


@dataclass(frozen=True)
class KeypointModel:
    """Rigid attachment of a layout's keypoints to skeleton bones."""

    layout_id: int
    bone: np.ndarray        # (K,) bone index of each keypoint
    rest_w: np.ndarray      # (K, 3) rest world position of each keypoint
    offset: np.ndarray      # (K, 3) rest offset from the bone's joint (= rest_w - REST_POS_W[bone])


@lru_cache(maxsize=8)
def _keypoint_model(layout_id: int, names: tuple[str, ...]) -> KeypointModel:
    bones = np.zeros(len(names), dtype=np.intp)
    rest = np.zeros((len(names), 3))
    for k, n in enumerate(names):
        if n not in _NAMED_REST:
            raise KeyError(f"no rest position for keypoint {n!r}")
        b, p = _NAMED_REST[n]
        bones[k] = BONE_INDEX[b]
        rest[k] = p
    off = rest - REST_POS_W[bones]
    for a in (bones, rest, off):
        a.setflags(write=False)
    return KeypointModel(layout_id=layout_id, bone=bones, rest_w=rest, offset=off)


def keypoint_model(layout: Layout) -> KeypointModel:
    """Marker model (bone + rest position of every keypoint) for a layout."""
    return _keypoint_model(layout.id, tuple(layout.names))


def keypoints_from_pose(global_rot: np.ndarray, global_pos: np.ndarray, layout: Layout,
                        marker_scale: float = 1.0) -> np.ndarray:
    """World keypoint positions ``(..., K, 3)`` of a posed skeleton (synthetic actors).

    ``global_rot`` ``(..., 64, 4)`` wxyz, ``global_pos`` ``(..., 64, 3)``. Each keypoint is
    ``pos[bone] + rot[bone] * (marker_scale * rest_offset)``.
    """
    km = keypoint_model(layout)
    gr = np.asarray(global_rot)[..., km.bone, :]
    gp = np.asarray(global_pos)[..., km.bone, :]
    return gp + Q.rotate(gr, km.offset * float(marker_scale))


# --------------------------------------------------------------------------------------------
# Proportions (SPEC 7.5)
# --------------------------------------------------------------------------------------------

# Segment -> list of (point A, point B) alternatives per side (averaged). A point is a semantic
# keypoint name or "mid(a,b)". Chains (several consecutive pairs) are summed.
SEGMENTS: dict[str, list[list[tuple[str, str]]]] = {
    "hip_width": [[("left_hip", "right_hip")]],
    "shoulder_width": [[("left_shoulder", "right_shoulder")]],
    "torso": [[("mid(left_hip,right_hip)", "mid(left_shoulder,right_shoulder)")]],
    "neck": [[("mid(left_shoulder,right_shoulder)", "mid(left_ear,right_ear)")]],
    "upperarm": [[("left_shoulder", "left_elbow")], [("right_shoulder", "right_elbow")]],
    "lowerarm": [[("left_elbow", "left_wrist")], [("right_elbow", "right_wrist")]],
    "hand": [[("left_hand_0", "left_hand_9")], [("right_hand_0", "right_hand_9")]],
    "thumb": [[(f"{s}_hand_1", f"{s}_hand_2"), (f"{s}_hand_2", f"{s}_hand_3"), (f"{s}_hand_3", f"{s}_hand_4")]
              for s in ("left", "right")],
    **{
        finger: [[(f"{s}_hand_{b}", f"{s}_hand_{b + 1}"), (f"{s}_hand_{b + 1}", f"{s}_hand_{b + 2}"),
                  (f"{s}_hand_{b + 2}", f"{s}_hand_{b + 3}")] for s in ("left", "right")]
        for finger, b in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17))
    },
    "thigh": [[("left_hip", "left_knee")], [("right_hip", "right_knee")]],
    "calf": [[("left_knee", "left_ankle")], [("right_knee", "right_ankle")]],
    "foot": [[("left_ankle", "mid(left_big_toe,left_small_toe)")],
             [("right_ankle", "mid(right_big_toe,right_small_toe)")]],
}


def _rest_point(name: str) -> np.ndarray:
    if name.startswith("mid("):
        a, b = name[4:-1].split(",")
        return 0.5 * (_rest_point(a) + _rest_point(b))
    return _NAMED_REST[name][1]


def _rest_segments() -> dict[str, float]:
    out = {}
    for seg, alts in SEGMENTS.items():
        vals = [sum(float(np.linalg.norm(_rest_point(b) - _rest_point(a))) for a, b in chain) for chain in alts]
        out[seg] = float(np.mean(vals))
    return out


#: Segment lengths of the standard KiFive skeleton (metres).
REST_SEGMENTS: dict[str, float] = _rest_segments()
#: Hip -> knee -> ankle of the standard skeleton (0.86 m).
STANDARD_LEG_LENGTH: float = REST_SEGMENTS["thigh"] + REST_SEGMENTS["calf"]

# Which bone offsets each segment scales: segment -> list of (bone name, axis mask or None=all).
_SEG_SCALE: dict[str, list[tuple[str, tuple[int, ...]]]] = {
    "hip_width": [("thigh_l", (0, 1, 2)), ("thigh_r", (0, 1, 2))],
    "shoulder_width": [("clavicle_l", (0,)), ("clavicle_r", (0,)), ("upperarm_l", (0, 1, 2)),
                       ("upperarm_r", (0, 1, 2))],
    "torso": [("spine_01", (0, 1, 2)), ("spine_02", (0, 1, 2)), ("spine_03", (0, 1, 2)),
              ("spine_04", (0, 1, 2)), ("spine_05", (0, 1, 2)), ("clavicle_l", (1, 2)), ("clavicle_r", (1, 2))],
    "neck": [("neck_01", (0, 1, 2)), ("neck_02", (0, 1, 2)), ("head", (0, 1, 2))],
    "upperarm": [("lowerarm_l", (0, 1, 2)), ("lowerarm_r", (0, 1, 2))],
    "lowerarm": [("hand_l", (0, 1, 2)), ("hand_r", (0, 1, 2))],
    "hand": [(f"{f}_{x}_{s}", (0, 1, 2)) for s in SIDES for f in FINGERS for x in ("metacarpal", "01")]
            + [(f"thumb_01_{s}", (0, 1, 2)) for s in SIDES],
    "thumb": [(f"thumb_0{k}_{s}", (0, 1, 2)) for s in SIDES for k in (2, 3)],
    **{f: [(f"{f}_0{k}_{s}", (0, 1, 2)) for s in SIDES for k in (2, 3)] for f in FINGERS},
    "thigh": [("calf_l", (0, 1, 2)), ("calf_r", (0, 1, 2))],
    "calf": [("foot_l", (0, 1, 2)), ("foot_r", (0, 1, 2))],
    "foot": [("ball_l", (0, 1, 2)), ("ball_r", (0, 1, 2))],
}


def rest_local_offsets(proportions: dict | None = None) -> np.ndarray:
    """Rest local translations ``(64, 3)``; scaled per segment by ``proportions``.

    ``proportions`` maps segment names (``SEGMENTS``) to measured lengths in metres. Missing or
    non-positive entries keep the standard length. ``None`` gives the standard skeleton.
    """
    off = np.array(REST_OFFSETS, dtype=np.float64)
    if not proportions:
        return off
    for seg, targets in _SEG_SCALE.items():
        v = proportions.get(seg)
        if v is None or not np.isfinite(v) or v <= 0:
            continue
        r = float(v) / REST_SEGMENTS[seg]
        r = float(np.clip(r, 0.5, 2.0))
        for name, axes in targets:
            off[BONE_INDEX[name], list(axes)] *= r
    return off


def leg_length(proportions: dict | None) -> float:
    """Thigh + calf length of an actor (standard when unknown)."""
    if not proportions:
        return STANDARD_LEG_LENGTH
    t = proportions.get("thigh") or REST_SEGMENTS["thigh"]
    c = proportions.get("calf") or REST_SEGMENTS["calf"]
    return float(t) + float(c)


_Pt = tuple[int, int]                       # keypoint pair (a, a) or (a, b) for a midpoint
_Chain = tuple[tuple[_Pt, _Pt], ...]


@lru_cache(maxsize=8)
def _segment_plans(layout_id: int, names: tuple[str, ...]) -> tuple[tuple[str, tuple[_Chain, ...]], ...]:
    index = {n: i for i, n in enumerate(names)}

    def pt(n: str) -> tuple[int, int] | None:
        if n.startswith("mid("):
            a, b = n[4:-1].split(",")
            ia, ib = index.get(a), index.get(b)
            return None if ia is None or ib is None else (ia, ib)
        i = index.get(n)
        return None if i is None else (i, i)

    plans = []
    for seg, alts in SEGMENTS.items():
        chains = []
        for chain in alts:
            pairs = []
            ok = True
            for a, b in chain:
                pa, pb = pt(a), pt(b)
                if pa is None or pb is None:
                    ok = False
                    break
                pairs.append((pa, pb))
            if ok:
                chains.append(tuple(pairs))
        if chains:
            plans.append((seg, tuple(chains)))
    return tuple(plans)


@lru_cache(maxsize=8)
def _segment_arrays(layout_id: int, names: tuple[str, ...]):
    """Flattened segment plan: per pair the 4 keypoint indices, its chain id and segment id."""
    plans = _segment_plans(layout_id, names)
    seg_names = [p[0] for p in plans]
    idx, chain_of, seg_of_chain = [], [], []
    for si, (_, chains) in enumerate(plans):
        for chain in chains:
            ci = len(seg_of_chain)
            seg_of_chain.append(si)
            for (a0, a1), (b0, b1) in chain:
                idx.append((a0, a1, b0, b1))
                chain_of.append(ci)
    return (tuple(seg_names), np.array(idx, dtype=np.intp).reshape(-1, 4),
            np.array(chain_of, dtype=np.intp), np.array(seg_of_chain, dtype=np.intp))


def measure_segments(joints_w: np.ndarray, valid: np.ndarray, layout: Layout) -> dict[str, float]:
    """Segment lengths of one frame (left/right averaged); only fully observed segments."""
    seg_names, idx, chain_of, seg_of_chain = _segment_arrays(layout.id, tuple(layout.names))
    if idx.size == 0:
        return {}
    J = np.asarray(joints_w, dtype=np.float64)
    pa = 0.5 * (J[idx[:, 0]] + J[idx[:, 1]])
    pb = 0.5 * (J[idx[:, 2]] + J[idx[:, 3]])
    d = np.sqrt(np.sum((pb - pa) ** 2, axis=1))
    ok = np.asarray(valid, dtype=bool)[idx].all(axis=1) & np.isfinite(d)
    nch = len(seg_of_chain)
    length = np.bincount(chain_of, weights=np.where(ok, d, 0.0), minlength=nch)
    bad = np.bincount(chain_of, weights=(~ok).astype(np.float64), minlength=nch) > 0
    nseg = len(seg_names)
    cnt = np.bincount(seg_of_chain, weights=(~bad).astype(np.float64), minlength=nseg)
    tot = np.bincount(seg_of_chain, weights=np.where(bad, 0.0, length), minlength=nseg)
    return {seg_names[i]: float(tot[i] / cnt[i]) for i in range(nseg) if cnt[i] > 0}


class ProportionsEstimator:
    """Running medians of segment lengths (SPEC 7.5).

    A frame is "good" when both legs and the torso are measurable and plausible. Medians freeze
    after ``max_frames`` good frames, or after a ``capture()`` (actor in A/T-pose for
    ``capture_s`` seconds: the history is cleared, samples are collected for that long and the
    result is frozen).
    """

    _REQUIRED = ("thigh", "calf", "torso", "hip_width")

    def __init__(self, layout: Layout, max_frames: int = 300, capture_s: float = 3.0) -> None:
        self.layout = layout
        self.max_frames = int(max_frames)
        self.capture_s = float(capture_s)
        self._samples: dict[str, list[float]] = {}
        self._good = 0
        self.frozen = False
        self._capture_until: int | None = None
        self._cache: dict[str, float] = {}
        self._cache_good = 0
        self.refresh_every = 15
        self._dirty = False

    def reset(self) -> None:
        self._samples.clear()
        self._good = 0
        self.frozen = False
        self._capture_until = None
        self._cache = {}
        self._cache_good = 0
        self._dirty = False

    def capture(self, now_ns: int | None = None) -> None:
        """Start a proportions capture (clears history; freezes ``capture_s`` later)."""
        self.reset()
        self._capture_until = -1 if now_ns is None else int(now_ns + self.capture_s * 1e9)

    @property
    def capturing(self) -> bool:
        return self._capture_until is not None

    @property
    def good_frames(self) -> int:
        return self._good

    def update(self, now_ns: int, joints_w: np.ndarray, valid: np.ndarray) -> None:
        if self.frozen:
            return
        if self._capture_until == -1:
            self._capture_until = int(now_ns + self.capture_s * 1e9)
        seg = measure_segments(joints_w, valid, self.layout)
        if all(k in seg for k in self._REQUIRED):
            plausible = all(0.4 < seg[k] / REST_SEGMENTS[k] < 2.0 for k in self._REQUIRED)
            if plausible:
                for k, v in seg.items():
                    if 0.4 < v / REST_SEGMENTS[k] < 2.5:
                        self._samples.setdefault(k, []).append(v)
                self._good += 1
                self._dirty = True
        if self._capture_until is not None:
            if now_ns >= self._capture_until and self._good > 0:
                self.frozen = True
                self._capture_until = None
                self._dirty = True
        elif self._good >= self.max_frames:
            self.frozen = True
            self._dirty = True

    @property
    def proportions(self) -> dict[str, float]:
        """Current median segment lengths (empty until the first good frame). Medians are
        refreshed every ``refresh_every`` good frames while learning (and when frozen)."""
        if self._dirty and (self.frozen or not self._cache or self._good - self._cache_good >= self.refresh_every):
            self._cache = {k: float(np.median(v)) for k, v in self._samples.items() if v}
            self._cache_good = self._good
            self._dirty = False
        return dict(self._cache)

    def stats(self) -> dict:
        return {"good_frames": self._good, "frozen": self.frozen, "capturing": self.capturing,
                "proportions": self.proportions}
