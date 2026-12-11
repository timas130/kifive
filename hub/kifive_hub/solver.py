"""Bone rotation solve from triangulated keypoints (SPEC 7.6), incl. foot contact and two-bone IK.

Frames. For every solved bone an observed frame is built from a primary direction ``d`` (joint
-> child joint) and a secondary hint ``h`` (orthogonalised against ``d``), and the same pair at rest
``(d0, h0)``. With ``F(a, b) = [a, b, a x b]`` (columns) the bone's global rotation from the rest
pose (T-pose, world-aligned frames) is ``G = F(d, h) F(d0, h0)^T``; the local rotation is
``L = G_parent^T G``. Rest pairs come from the keypoint marker model (``skeleton.keypoint_model``)
evaluated with the same formulas, so the observed and rest definitions always match.

Bone table (authoritative; hint lists are tried in order, a hint is skipped when its inputs are
missing or when it is ill-conditioned, ``|d x h| < 0.15`` for unit vectors; the last resort is the
previous frame's secondary ``G_prev h0`` so twist holds instead of flipping):

========================  =========================  ==============================================
bone                      d (from -> to)             h (secondary hints, in order)
========================  =========================  ==============================================
pelvis                    hip_mid -> shoulder_mid    left_hip - right_hip
spine_05 (chest)          hip_mid -> shoulder_mid    left_shoulder - right_shoulder
head                      nose base -> eye_mid       left_ear - right_ear; left_eye - right_eye
                          (nose base = mean of face_31..35, rigid with the skull: the lips move
                          with the jaw and expressions; alts: nose -> eye_mid, Halpe neck -> head top)
clavicle_X                chest-frame direction to the shoulder, limited to 25 deg from rest;
                          swing only (twist follows the chest: the chest lateral axis is parallel
                          to the clavicle and cannot define its twist)
upperarm_X                shoulder -> elbow          bend (wrist - elbow), rest -Y
lowerarm_X                elbow -> wrist             G_hand (-Y) (hand across, rest -Y);
                                                     elbow hinge axis G_upperarm (d0 x h0)
hand_X                    wrist -> middle_MCP        index_MCP - pinky_MCP
finger 01/02/03           MCP->PIP, PIP->DIP, DIP->tip   palm normal G_hand (0, 0, -1)
thumb 01/02/03            CMC->MCP, MCP->IP, IP->tip     palm normal G_hand (0, 0, -1)
thigh_X                   hip -> knee                bend (ankle - knee), rest +Y; -foot_forward
                                                     G_foot (+Y)
calf_X                    knee -> ankle              -foot_forward G_foot (+Y); knee hinge axis
                                                     G_thigh (+X)
foot_X                    ankle -> toe_mid           small_toe - big_toe (left), big - small (right)
spine_01..05              slerp(pelvis, chest, k/5)
neck_01, neck_02          slerp(chest, head, 1/3), slerp(chest, head, 2/3)
ball_X, metacarpals, root local identity
========================  =========================  ==============================================

Using the solved hand / foot frames (``G_hand (-Y)``, ``G_foot (+Y)``) instead of the raw keypoint
vectors for the forearm / shank twist makes the twist independent of wrist flexion and ankle
plantar-flexion (those rotate about axes that leave these vectors' perpendicular part unchanged).

Clamps (on locals, parents first): finger 02/03 become hinge rotations about the parent's flexion
axis with angle in [-10, 110] deg; finger 01 is decomposed into flexion (about ``d0 x n``) then
abduction (about the palm normal ``n``), clamped to [-30, 100] / +-25 deg; thumbs +-45 deg on both.
A bone whose inputs are missing keeps its previous local rotation, decaying to rest over 0.5 s.

Root motion: ``root`` is the identity at the origin; the pelvis translation is the observed mid-hip
point above the floor, scaled by ``standard_leg_length / actor_leg_length`` in "standard"
proportions mode ("actor" mode streams the actor's bone lengths instead).

Foot contact: a foot is in contact when its ankle is below ``contact_height`` (+ the difference
between the actor's and the skeleton's standing ankle height) and slower than ``contact_speed``,
with hysteresis. The ankle speed is the displacement over the last ``contact_speed_window_s``
divided by that time, so keypoint jitter and the output rate barely affect it. While in contact the
ankle target is locked at its touchdown position; contact is released when the ankle rises above the
threshold + ``contact_release_margin``, moves faster than ``contact_release_speed``, or slides more
than ``contact_release_dist`` horizontally from the lock. After a release the IK correction at that
moment (lock - observed ankle) fades out over ``contact_blend_s``, so the target follows the moving
foot instead of lagging behind it; contact does not re-engage before that blend has finished. The
thigh and calf are re-solved with analytic two-bone IK in the plane of hip, knee and target, and the
pelvis is lowered if needed so the leg can reach.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import quat as Q
from . import skeleton as S
from .layouts import Layout

__all__ = ["SolverConfig", "SolveResult", "PoseSolver", "rot_between", "frame_from"]

_EPS = 1e-9
_I3 = np.eye(3)


@dataclass
class SolverConfig:
    ill_conditioned: float = 0.15
    decay_s: float = 0.5
    clavicle_limit_deg: float = 25.0
    finger01_flex_deg: tuple[float, float] = (-30.0, 100.0)
    finger01_abd_deg: float = 25.0
    finger_hinge_deg: tuple[float, float] = (-10.0, 110.0)
    thumb_limit_deg: float = 45.0
    proportions_mode: str = "standard"      # "standard" | "actor"
    # foot contact / IK
    foot_ik: bool = True
    contact_height: float = 0.12            # ankle height above the floor (m)
    contact_speed: float = 0.25             # m/s
    contact_release_margin: float = 0.03    # m above contact_height to release
    contact_release_speed: float = 0.5      # m/s to release
    contact_release_dist: float = 0.05      # m of horizontal slide from the lock to release
    contact_blend_s: float = 0.15
    actor_ankle_height: float | None = None # standing ankle height of the actor (None = skeleton's)
    max_pelvis_drop: float = 0.15           # m
    contact_speed_window_s: float = 0.12    # ankle speed = displacement over this time


@dataclass
class SolveResult:
    local_rot: np.ndarray      # (64, 4) wxyz
    local_pos: np.ndarray      # (64, 3) m
    global_rot: np.ndarray     # (64, 4)
    global_pos: np.ndarray     # (64, 3)
    global_mat: np.ndarray     # (64, 3, 3)
    observed: np.ndarray       # (64,) bool, bone driven by observations this tick
    contacts: tuple[bool, bool]
    root_scale: float
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# small vector helpers (batched)
# --------------------------------------------------------------------------------------------


_cross = Q.cross3


def _norm(v: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def _unit(v: np.ndarray) -> np.ndarray:
    n = _norm(v)[..., None]
    return v / np.maximum(n, _EPS)


def frame_from(d: np.ndarray, h: np.ndarray) -> np.ndarray:
    """``F(d, h) = [d, h_perp, d x h_perp]`` as columns (batched ``(..., 3, 3)``)."""
    du = _unit(d)
    hp = h - np.sum(h * du, axis=-1, keepdims=True) * du
    hu = _unit(hp)
    c = _cross(du, hu)
    return np.stack((du, hu, c), axis=-1)


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation matrices taking directions ``a`` to ``b`` (batched).

    Rodrigues in matrix form ``R = I + [v]x + [v]x^2 / (1 + c)`` with ``v = a x b``, ``c = a . b``
    for unit vectors; (near-)antiparallel pairs use a 180 degree turn about a perpendicular axis.
    """
    a = _unit(np.asarray(a, dtype=np.float64))
    b = _unit(np.asarray(b, dtype=np.float64))
    v = _cross(a, b)
    c = np.sum(a * b, axis=-1)
    shape = v.shape[:-1]
    vx = np.zeros(shape + (3, 3))
    vx[..., 0, 1] = -v[..., 2]
    vx[..., 0, 2] = v[..., 1]
    vx[..., 1, 0] = v[..., 2]
    vx[..., 1, 2] = -v[..., 0]
    vx[..., 2, 0] = -v[..., 1]
    vx[..., 2, 1] = v[..., 0]
    k = 1.0 / np.maximum(1.0 + c, 1e-12)
    R = np.eye(3) + vx + (vx @ vx) * k[..., None, None]
    anti = c < -1.0 + 1e-9
    if np.any(anti):
        R = np.array(R)
        R[anti] = Q.to_matrix(Q.from_two_vectors(a[anti], b[anti]))
    return R


def _axis_angle_mat(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotation matrices about unit ``axis (..., 3)`` by ``ang (...)`` (Rodrigues)."""
    ang = np.asarray(ang, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    shape = np.broadcast_shapes(axis.shape[:-1], ang.shape)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(ang), np.sin(ang)
    C = 1.0 - c
    xs, ys, zs = x * s, y * s, z * s
    xC, yC, zC = x * C, y * C, z * C
    xyC, yzC, zxC = x * yC, y * zC, z * xC
    m = np.stack((c + x * xC, xyC - zs, zxC + ys,
                  xyC + zs, c + y * yC, yzC - xs,
                  zxC - ys, yzC + xs, c + z * zC), axis=-1)
    return np.broadcast_to(m, shape + (9,)).reshape(shape + (3, 3))


# --------------------------------------------------------------------------------------------
# bone definitions
# --------------------------------------------------------------------------------------------

_HINT_NONE, _HINT_PTS, _HINT_BONE = 0, 1, 2
_CLAMP_NONE, _CLAMP_F01, _CLAMP_HINGE, _CLAMP_THUMB = 0, 1, 2, 3


@dataclass
class _Alt:
    bone: int
    d_from: int
    d_to: int
    hints: list[tuple]          # ("pts", a, b, h0) | ("bone", bone, v, h0)


class _Points:
    """Keypoints plus virtual points (midpoints) in one indexable array."""

    def __init__(self, layout: Layout, rest_kpts: np.ndarray) -> None:
        self.layout = layout
        self.K = layout.num_kpts
        self.names: dict[str, int] = {}
        self.members: list[tuple[np.ndarray, str]] = []   # (indices, mode)
        self._rest = [r for r in rest_kpts]

    def kp(self, name: str) -> int | None:
        return self.layout.idx(name)

    def virtual(self, key: str, names: list[str], mode: str = "all") -> int | None:
        """Register a virtual point (mean of ``names``); ``mode`` "all" needs every member valid,
        "any" averages the valid ones. Returns its index or None if a member is missing."""
        if key in self.names:
            return self.names[key]
        idx = [self.layout.idx(n) for n in names]
        if mode == "all" and any(i is None for i in idx):
            return None
        idx = [i for i in idx if i is not None]
        if not idx:
            return None
        if len(idx) == 1 and mode == "any":
            self.names[key] = idx[0]
            return idx[0]
        vi = self.K + len(self.members)
        self.members.append((np.array(idx, dtype=np.intp), mode))
        self._rest.append(np.mean([self._rest[i] for i in idx], axis=0))
        self.names[key] = vi
        return vi

    @property
    def rest(self) -> np.ndarray:
        return np.array(self._rest)

    def compute(self, joints: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        V = len(self.members)
        P = np.empty((self.K + V, 3))
        ok = np.empty(self.K + V, dtype=bool)
        P[: self.K] = joints
        ok[: self.K] = valid
        for j, (idx, mode) in enumerate(self.members):
            v = valid[idx]
            if mode == "all":
                ok[self.K + j] = bool(v.all())
                P[self.K + j] = joints[idx].mean(axis=0) if ok[self.K + j] else np.nan
            else:
                ok[self.K + j] = bool(v.any())
                P[self.K + j] = joints[idx[v]].mean(axis=0) if v.any() else np.nan
        return P, ok


class _Stage:
    """Vectorised solve of a group of bones whose hints only use earlier stages."""

    def __init__(self, alts: list[_Alt], rest_pts: np.ndarray) -> None:
        self.alts = alts
        bones = []
        for a in alts:
            if a.bone not in bones:
                bones.append(a.bone)
        self.bones = np.array(bones, dtype=np.intp)
        n = len(alts)
        H = max(len(a.hints) for a in alts)
        self.H = H
        self.d_from = np.array([a.d_from for a in alts], dtype=np.intp)
        self.d_to = np.array([a.d_to for a in alts], dtype=np.intp)
        self.d0 = _unit(np.array([rest_pts[a.d_to] - rest_pts[a.d_from] for a in alts]))
        self.alt_bone = np.array([a.bone for a in alts], dtype=np.intp)
        self.h_kind = np.zeros((n, H), dtype=np.int8)
        self.h_a = np.zeros((n, H), dtype=np.intp)
        self.h_b = np.zeros((n, H), dtype=np.intp)
        self.h_bone = np.zeros((n, H), dtype=np.intp)
        self.h_v = np.zeros((n, H, 3))
        self.h_h0 = np.zeros((n, H, 3))
        for i, a in enumerate(alts):
            for k, h in enumerate(a.hints):
                if h[0] == "pts":
                    _, pa, pb, h0 = h
                    self.h_kind[i, k] = _HINT_PTS
                    self.h_a[i, k] = pa
                    self.h_b[i, k] = pb
                    self.h_h0[i, k] = rest_pts[pb] - rest_pts[pa] if h0 is None else h0
                else:
                    _, b, v, h0 = h
                    self.h_kind[i, k] = _HINT_BONE
                    self.h_bone[i, k] = b
                    self.h_v[i, k] = v
                    self.h_h0[i, k] = v if h0 is None else h0
        # first hint's rest vector is the bone's "rest secondary" for the G_prev fallback
        self.h0_prev = self.h_h0[:, 0].copy()
        # per hint slot: which alternatives use a keypoint / bone hint there (static)
        self.slot_pts = []
        self.slot_bone = []
        for k in range(H):
            ai = np.nonzero(self.h_kind[:, k] == _HINT_PTS)[0]
            self.slot_pts.append((ai, self.h_a[ai, k], self.h_b[ai, k]))
            bi = np.nonzero(self.h_kind[:, k] == _HINT_BONE)[0]
            self.slot_bone.append((bi, self.h_bone[bi, k], self.h_v[bi, k]))
        # rest frames F0^T per alternative and hint slot (slot H = previous-frame fallback)
        F0T = np.empty((n, H + 1, 3, 3))
        for k in range(H):
            hk = np.where(self.h_kind[:, k:k + 1] > 0, self.h_h0[:, k], self.h0_prev)
            F0T[:, k] = np.swapaxes(frame_from(self.d0, hk), -1, -2)
        F0T[:, H] = np.swapaxes(frame_from(self.d0, self.h0_prev), -1, -2)
        self.F0T = F0T
        # alternative table per bone (padded with -1)
        A = max(sum(1 for a in alts if a.bone == b) for b in bones)
        self.table = -np.ones((len(bones), A), dtype=np.intp)
        for bi, b in enumerate(bones):
            ids = [i for i, a in enumerate(alts) if a.bone == b]
            self.table[bi, : len(ids)] = ids

    def solve(self, P: np.ndarray, ok: np.ndarray, G_obs: np.ndarray, observed: np.ndarray,
              G_prev: np.ndarray, thr: float) -> None:
        d = P[self.d_to] - P[self.d_from]
        dn = _norm(d)
        dvalid = ok[self.d_to] & ok[self.d_from] & (dn > 1e-6)
        du = d / np.maximum(dn, _EPS)[:, None]
        n = len(self.alts)
        H = self.H
        h = np.empty((n, 3))
        choice = np.full(n, H, dtype=np.intp)
        remaining = np.ones(n, dtype=bool)
        for k in range(H):
            hk = np.zeros((n, 3))
            vk = np.zeros(n, dtype=bool)
            ai, a, b = self.slot_pts[k]
            if ai.size:
                hk[ai] = P[b] - P[a]
                vk[ai] = ok[a] & ok[b]
            bi, bb, v = self.slot_bone[k]
            if bi.size:
                hk[bi] = np.einsum("nij,nj->ni", G_obs[bb], v)
                vk[bi] = observed[bb]
            hn = _norm(hk)
            # |d x h| >= thr for unit vectors  <=>  |du x hk| >= thr * |hk|
            good = vk & remaining & (hn > 1e-9) & (_norm(_cross(du, hk)) >= thr * hn)
            h[good] = hk[good]
            choice[good] = k
            remaining &= ~good
        # fallback: previous frame's secondary
        minimal = np.zeros(n, dtype=bool)
        if remaining.any():
            hp = np.einsum("nij,nj->ni", G_prev[self.alt_bone[remaining]], self.h0_prev[remaining])
            h[remaining] = hp
            minimal[remaining] = _norm(_cross(du[remaining], _unit(hp))) < 0.02
        # choose the first valid alternative per bone
        tab = self.table
        tv = np.where(tab >= 0, dvalid[np.maximum(tab, 0)], False)
        has = tv.any(axis=1)
        first = np.argmax(tv, axis=1)
        sel = tab[np.arange(len(tab)), first][has]
        bones = self.bones[has]
        if sel.size == 0:
            return
        G = frame_from(d[sel], h[sel]) @ self.F0T[sel, choice[sel]]
        mm = minimal[sel]
        if mm.any():
            gp = G_prev[bones[mm]]
            a = np.einsum("nij,nj->ni", gp, self.d0[sel][mm])
            G[mm] = rot_between(a, d[sel][mm]) @ gp
        G_obs[bones] = G
        observed[bones] = True


# --------------------------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------------------------


class PoseSolver:
    """Stateful per-actor rotation solver (keeps previous frame, decay and contact state)."""

    def __init__(self, layout: Layout, cfg: SolverConfig | None = None) -> None:
        self.cfg = cfg or SolverConfig()
        self.layout = layout
        km = S.keypoint_model(layout)
        self.pts = _Points(layout, km.rest_w)
        B = S.BONE_INDEX
        self.B = B
        self._build(km)
        self.reset()

    # ------------------------------------------------------------------ construction
    def _build(self, km: S.KeypointModel) -> None:
        pts = self.pts
        B = self.B
        kp = pts.kp
        hip_mid = pts.virtual("hip_mid", ["left_hip", "right_hip"])
        sh_mid = pts.virtual("shoulder_mid", ["left_shoulder", "right_shoulder"])
        eye_mid = pts.virtual("eye_mid", ["left_eye", "right_eye"])
        nose_base = pts.virtual("nose_base", ["face_31", "face_32", "face_33", "face_34", "face_35"])
        self.i_hip_mid, self.i_sh_mid = hip_mid, sh_mid
        wrist = {s: pts.virtual(f"wrist_{s}", [f"{side}_wrist", f"{side}_hand_0"], mode="any")
                 for s, side in (("l", "left"), ("r", "right"))}
        toe = {s: pts.virtual(f"toe_{s}", [f"{side}_big_toe", f"{side}_small_toe"])
               for s, side in (("l", "left"), ("r", "right"))}

        def P(name):  # keypoint index or None
            return kp(name)

        stage1: list[_Alt] = []
        stage2: list[_Alt] = []
        stage3: list[_Alt] = []

        def add(stage, bone, d_from, d_to, hints):
            hs = [h for h in hints if h is not None]
            if d_from is None or d_to is None or not hs:
                return
            stage.append(_Alt(B[bone], d_from, d_to, hs))

        def pts_hint(a, b, h0=None):
            if a is None or b is None:
                return None
            return ("pts", a, b, None if h0 is None else np.asarray(h0, dtype=np.float64))

        def bone_hint(bone, v, h0=None):
            return ("bone", B[bone], np.asarray(v, dtype=np.float64), None if h0 is None else np.asarray(h0, dtype=np.float64))

        # torso
        add(stage1, "pelvis", hip_mid, sh_mid, [pts_hint(P("right_hip"), P("left_hip"))])
        if P("neck") is not None:
            add(stage1, "pelvis", hip_mid, P("neck"), [pts_hint(P("right_hip"), P("left_hip"))])
        add(stage1, "spine_05", hip_mid, sh_mid, [pts_hint(P("right_shoulder"), P("left_shoulder"))])
        if P("neck") is not None:
            add(stage1, "spine_05", P("hip"), P("neck"), [pts_hint(P("right_shoulder"), P("left_shoulder"))])
        # head
        ears = pts_hint(P("right_ear"), P("left_ear"))
        eyes = pts_hint(P("right_eye"), P("left_eye"))
        add(stage1, "head", nose_base, eye_mid, [ears, eyes])
        add(stage1, "head", P("nose"), eye_mid, [ears, eyes])
        add(stage1, "head", P("neck"), P("head"), [ears, eyes])

        for s, side in (("l", "left"), ("r", "right")):
            sx = 1.0 if s == "l" else -1.0
            # arm
            add(stage1, f"upperarm_{s}", P(f"{side}_shoulder"), P(f"{side}_elbow"),
                [pts_hint(P(f"{side}_elbow"), P(f"{side}_wrist"), h0=(0.0, -1.0, 0.0))])
            mcp_i, mcp_m, mcp_p = P(f"{side}_hand_5"), P(f"{side}_hand_9"), P(f"{side}_hand_17")
            add(stage1, f"hand_{s}", wrist[s], mcp_m, [pts_hint(mcp_p, mcp_i)])
            hinge_elbow = _cross((sx, 0.0, 0.0), (0.0, -1.0, 0.0))     # upperarm d0 x h0
            add(stage2, f"lowerarm_{s}", P(f"{side}_elbow"), wrist[s],
                [bone_hint(f"hand_{s}", (0.0, -1.0, 0.0)),
                 bone_hint(f"upperarm_{s}", hinge_elbow)])
            # fingers and thumb: palm normal carried by the hand
            palm = bone_hint(f"hand_{s}", (0.0, 0.0, -1.0))
            for fi, finger in enumerate(S.FINGERS):
                base = 5 + 4 * fi
                for k in range(3):
                    add(stage2, f"{finger}_0{k + 1}_{s}", P(f"{side}_hand_{base + k}"),
                        P(f"{side}_hand_{base + k + 1}"), [palm])
            for k in range(3):
                add(stage2, f"thumb_0{k + 1}_{s}", P(f"{side}_hand_{1 + k}"), P(f"{side}_hand_{2 + k}"), [palm])
            # leg
            big, small = P(f"{side}_big_toe"), P(f"{side}_small_toe")
            foot_h = pts_hint(big, small) if s == "l" else pts_hint(small, big)
            add(stage1, f"foot_{s}", P(f"{side}_ankle"), toe[s], [foot_h])
            add(stage2, f"thigh_{s}", P(f"{side}_hip"), P(f"{side}_knee"),
                [pts_hint(P(f"{side}_knee"), P(f"{side}_ankle"), h0=(0.0, 1.0, 0.0)),
                 bone_hint(f"foot_{s}", (0.0, 1.0, 0.0))])
            hinge_knee = _cross((0.0, 0.0, -1.0), (0.0, 1.0, 0.0))     # thigh d0 x h0 = +X
            add(stage3, f"calf_{s}", P(f"{side}_knee"), P(f"{side}_ankle"),
                [bone_hint(f"foot_{s}", (0.0, 1.0, 0.0)), bone_hint(f"thigh_{s}", hinge_knee)])

        rest = pts.rest
        self.stages = [_Stage(st, rest) for st in (stage1, stage2, stage3) if st]
        solved = set()
        for st in self.stages:
            solved.update(int(b) for b in st.bones)

        # clavicles (special)
        self.clav = []
        for s, side in (("l", "left"), ("r", "right")):
            sh = P(f"{side}_shoulder")
            if sh is not None and sh_mid is not None:
                c_off = S.REST_POS_W[B[f"clavicle_{s}"]] - rest[sh_mid]
                d0 = _unit(S.REST_POS_W[B[f"upperarm_{s}"]] - S.REST_POS_W[B[f"clavicle_{s}"]])
                self.clav.append((B[f"clavicle_{s}"], sh, c_off, d0))

        # which bones are driven at all (others: identity; driven but unobserved: decay)
        self.spine = [B[f"spine_0{k}"] for k in range(1, 6)]
        self.neck = [B["neck_01"], B["neck_02"], B["head"]]
        drivable = set(solved) | set(self.spine) | {B["neck_01"], B["neck_02"]} | {c[0] for c in self.clav}
        self.drivable = np.zeros(S.NUM_BONES, dtype=bool)
        self.drivable[list(drivable)] = True
        self.chest_obs_bone = B["spine_05"]
        self.head_bone = B["head"]

        # clamp tables
        n0 = np.array([0.0, 0.0, -1.0])
        self.clamp_kind = np.zeros(S.NUM_BONES, dtype=np.int8)
        self.clamp_d0 = np.zeros((S.NUM_BONES, 3))
        self.clamp_e3 = np.zeros((S.NUM_BONES, 3))
        self.clamp_a = np.zeros((S.NUM_BONES, 3))
        for s in S.SIDES:
            for finger in S.FINGERS + ("thumb",):
                for k in (1, 2, 3):
                    b = B[f"{finger}_0{k}_{s}"]
                    child = S.REST_POS_W[B[f"{finger}_0{k + 1}_{s}"]] if k < 3 else S.REST_TIPS_W[f"{finger}_tip_{s}"]
                    d0 = _unit(child - S.REST_POS_W[b])
                    e3 = _unit(n0 - np.dot(n0, d0) * d0)
                    self.clamp_d0[b] = d0
                    self.clamp_e3[b] = e3
                    self.clamp_a[b] = _unit(_cross(d0, e3))
                    if finger == "thumb":
                        self.clamp_kind[b] = _CLAMP_THUMB
                    elif k == 1:
                        self.clamp_kind[b] = _CLAMP_F01
                    else:
                        self.clamp_kind[b] = _CLAMP_HINGE

        # leg chains for contact / IK
        self.legs = []
        for s, side in (("l", "left"), ("r", "right")):
            ank = P(f"{side}_ankle")
            self.legs.append((B[f"thigh_{s}"], B[f"calf_{s}"], B[f"foot_{s}"], B[f"ball_{s}"], ank))
        self.levels = S._LEVELS
        # per-level metadata for the local / FK pass
        self._par0 = np.array([max(p, 0) for p in S.PARENTS], dtype=np.intp)
        anc = np.zeros((S.NUM_BONES, S.NUM_BONES))
        for b in range(S.NUM_BONES):
            a = b
            while a >= 0:
                anc[b, a] = 1.0
                a = S.PARENTS[a]
        self._anc = anc                     # ancestor-or-self matrix for FK positions
        self._spine_idx = np.array(self.spine, dtype=np.intp)
        self._neck_idx = np.array(self.neck[:2], dtype=np.intp)
        self._spine_t = np.arange(1, 6) / 5.0
        self._neck_t = np.array([1.0, 2.0]) / 3.0
        self._level_meta = []
        for idx, par in self.levels[1:]:
            cmask, cmeta = self._clamp_meta(idx)
            self._level_meta.append((
                idx, par,
                bool(np.any(idx == B["pelvis"])),
                bool(np.any(idx == B["spine_05"])),
                self.drivable[idx].copy(),
                cmask,
                cmeta,
            ))

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        n = S.NUM_BONES
        self.G_prev = np.tile(_I3, (n, 1, 1))
        self.L_prev_q = Q.identity(n)
        self.lost_t = np.full(n, -1, dtype=np.int64)
        self.lost_q = Q.identity(n)
        self.translation = np.array(S.REST_POS_W[S.BONE_INDEX["pelvis"]], dtype=np.float64)
        self.have_translation = False
        self.contact = [False, False]
        self.lock_target = [None, None]
        self.release_t = [None, None]
        self.release_offset = [None, None]                   # lock - foot at release, fading out
        self.ankle_hist: list[deque] = [deque(), deque()]    # (t_ns, ankle) over the speed window
        self.ankle_speed = [0.0, 0.0]

    # ------------------------------------------------------------------ helpers
    def _clamp_meta(self, idx: np.ndarray) -> tuple[np.ndarray, dict | None]:
        """Per-level clamp data (mask over ``idx`` and the constant arrays of the clamped bones)."""
        kinds = self.clamp_kind[idx]
        mask = kinds != _CLAMP_NONE
        if not mask.any():
            return mask, None
        b = idx[mask]
        k = kinds[mask]
        hinge = k == _CLAMP_HINGE
        thumb = k == _CLAMP_THUMB
        tl = math.radians(self.cfg.thumb_limit_deg)
        flo, fhi = np.radians(self.cfg.finger01_flex_deg)
        hlo, hhi = np.radians(self.cfg.finger_hinge_deg)
        al = math.radians(self.cfg.finger01_abd_deg)
        lo = np.where(hinge, hlo, np.where(thumb, -tl, flo))
        hi = np.where(hinge, hhi, np.where(thumb, tl, fhi))
        alim = np.where(hinge, 0.0, np.where(thumb, tl, al))
        return mask, {"d0": self.clamp_d0[b], "e3": self.clamp_e3[b], "a": self.clamp_a[b],
                      "lo": lo, "hi": hi, "alim": alim, "hinge": hinge}

    def _clamp_level(self, L: np.ndarray, m: dict) -> np.ndarray:
        """Clamped locals for finger / thumb bones (see module docstring).

        With ``v = L d0`` expressed in the rest basis ``(d0, e3 = palm normal, a = d0 x e3)``:
        hinge bones get ``R(a, phi)`` with ``phi = atan2(v.e3, v.d0)``; other bones are written as
        ``R(e3, alpha) R(a, phi)`` (flexion, then abduction about the palm normal), for which
        ``v.e3 = sin(phi)``, ``v.d0 = cos(phi) cos(alpha)``, ``v.a = -cos(phi) sin(alpha)``.
        """
        d0, e3, a = m["d0"], m["e3"], m["a"]
        v = np.einsum("nij,nj->ni", L, d0)
        vd = np.sum(v * d0, axis=1)
        ve = np.sum(v * e3, axis=1)
        va = np.sum(v * a, axis=1)
        sgn = np.where(vd >= 0.0, 1.0, -1.0)
        rho = np.hypot(vd, va)
        hinge = m["hinge"]
        phi = np.where(hinge, np.arctan2(ve, vd), np.arctan2(ve, sgn * rho))
        alpha = np.where(hinge | (rho <= 1e-6), 0.0, np.arctan2(-va * sgn, vd * sgn))
        phi = np.clip(phi, m["lo"], m["hi"])
        alpha = np.clip(alpha, -m["alim"], m["alim"])
        return _axis_angle_mat(e3, alpha) @ _axis_angle_mat(a, phi)

    def _decay(self, t_ns: int, bones: np.ndarray) -> np.ndarray:
        """Locals for driven bones without observations: hold, decaying to rest."""
        new = self.lost_t[bones] < 0
        if np.any(new):
            nb = bones[new]
            self.lost_t[nb] = t_ns
            self.lost_q[nb] = self.L_prev_q[nb]
        s = np.clip((t_ns - self.lost_t[bones]) / (self.cfg.decay_s * 1e9), 0.0, 1.0)
        q = Q.slerp(self.lost_q[bones], Q.identity(len(bones)), s[:, None])
        return Q.to_matrix(q)

    # ------------------------------------------------------------------ solve
    def solve(self, t_ns: int, joints: np.ndarray, valid: np.ndarray, proportions: dict | None = None,
              floor_z: float = 0.0) -> SolveResult:
        """Solve one frame. ``joints`` ``(K, 3)`` filtered world positions (NaN = invalid)."""
        cfg = self.cfg
        t_ns = int(t_ns)
        joints = np.asarray(joints, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool) & np.all(np.isfinite(joints), axis=1)
        P, ok = self.pts.compute(joints, valid)

        n = S.NUM_BONES
        G_obs = np.tile(_I3, (n, 1, 1))
        observed = np.zeros(n, dtype=bool)
        for st in self.stages:
            st.solve(P, ok, G_obs, observed, self.G_prev, cfg.ill_conditioned)

        # chest observation lives in G_obs[spine_05]; spine_01..04 and neck come from slerps
        chest_obs = bool(observed[self.chest_obs_bone])
        head_obs = bool(observed[self.head_bone])
        G_chest = G_obs[self.chest_obs_bone].copy()
        G_head = G_obs[self.head_bone].copy()

        # bone offsets in use
        actor_mode = cfg.proportions_mode == "actor" and bool(proportions)
        offsets = S.rest_local_offsets(proportions if actor_mode else None)
        scale = 1.0
        if cfg.proportions_mode == "standard" and proportions:
            scale = S.STANDARD_LEG_LENGTH / max(S.leg_length(proportions), 0.2)

        # root translation
        if self.i_hip_mid is not None and ok[self.i_hip_mid]:
            tr = P[self.i_hip_mid].copy()
            tr[2] -= floor_z
            self.translation = tr * scale
            self.have_translation = True
        offsets[S.BONE_INDEX["pelvis"]] = self.translation

        # Final globals. An observed bone without a clamp ends up exactly at its observed global
        # whatever its parent does (L = Gp^T G_obs, Gf = Gp L), so only identity, decaying and
        # clamped bones need the parent-first sequential pass (plus the spine / neck / clavicle
        # observations, which are derived from their final parents).
        Gf = G_obs.copy()
        Gf[0] = _I3
        pelvis_i = S.BONE_INDEX["pelvis"]
        spine05_i = S.BONE_INDEX["spine_05"]
        spine = self._spine_idx
        neck = self._neck_idx
        for idx, par, after_pelvis, after_chest, drv, cmask, cmeta in self._level_meta:
            obs = observed[idx]
            seq = ~obs | cmask
            if seq.any():
                si = idx[seq]
                Gp = Gf[par[seq]]
                o = obs[seq]
                L = np.empty((len(si), 3, 3))
                L[:] = _I3
                if o.any():
                    L[o] = np.swapaxes(Gp[o], -1, -2) @ G_obs[si[o]]
                miss = drv[seq] & ~o
                if miss.any():
                    L[miss] = self._decay(t_ns, si[miss])
                if cmeta is not None:
                    cm = cmask[seq]
                    L[cm] = self._clamp_level(L[cm], cmeta)
                Gf[si] = Gp @ L
            if after_pelvis:
                # spine_01..05 = slerp(pelvis, chest, k/5) using the final pelvis
                observed[spine] = chest_obs
                if chest_obs:
                    G_obs[spine] = self._slerp_chain(Gf[pelvis_i], G_chest, self._spine_t)
                    Gf[spine] = G_obs[spine]
            if after_chest:
                observed[neck] = head_obs
                if head_obs:
                    G_obs[neck] = self._slerp_chain(Gf[spine05_i], G_head, self._neck_t)
                    Gf[neck] = G_obs[neck]
                self._solve_clavicles(Gf[spine05_i], P, ok, G_obs, observed)
                for b, *_ in self.clav:
                    if observed[b]:
                        Gf[b] = G_obs[b]
        self.lost_t[observed] = -1
        # FK positions: P_b = sum over b's ancestors-or-self a of G_parent(a) offset_a
        Pf = self._anc @ np.einsum("nij,nj->ni", Gf[self._par0], offsets)

        contacts = self._contacts_and_ik(t_ns, joints, valid, floor_z, Gf, Pf, offsets)

        # convert (from_matrix also re-orthonormalises accumulated float error); locals from the
        # globals by quaternion algebra, which is cheaper than a second matrix conversion
        q_global = Q.from_matrix(Gf)
        q_local = Q.canonical(Q.mul(Q.conj(q_global[self._par0]), q_global))
        q_local[0] = q_global[0]
        self.G_prev = Q.to_matrix(q_global)
        self.L_prev_q = q_local
        offsets_out = offsets.copy()
        offsets_out[pelvis_i] = Pf[pelvis_i]
        return SolveResult(local_rot=q_local, local_pos=offsets_out, global_rot=q_global,
                           global_pos=Pf, global_mat=Gf, observed=observed.copy(),
                           contacts=contacts, root_scale=scale,
                           stats={"observed_bones": int(observed.sum())})

    @staticmethod
    def _slerp_chain(Ga: np.ndarray, Gb: np.ndarray, ts: np.ndarray) -> np.ndarray:
        """``slerp(Ga, Gb, t)`` for several ``t`` at once: ``Ga * exp(t * log(Ga^T Gb))``."""
        D = Ga.T @ Gb
        c = 0.5 * (D[0, 0] + D[1, 1] + D[2, 2] - 1.0)
        if c > 1.0 - 1e-12:
            return np.broadcast_to(Ga, (len(ts), 3, 3)).copy()
        if c < -0.99:
            # near 180 degrees the skew part vanishes: use the quaternion route
            rv = Q.to_rotvec(Q.from_matrix(D))
            ang = float(np.sqrt(rv @ rv))
            axis = rv / ang
        else:
            ang = math.acos(c)
            axis = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            axis /= math.sqrt(float(axis @ axis))
        return Ga @ _axis_angle_mat(np.broadcast_to(axis, (len(ts), 3)), ts * ang)

    def _solve_clavicles(self, G_chest: np.ndarray, P: np.ndarray, ok: np.ndarray, G_obs: np.ndarray,
                         observed: np.ndarray) -> None:
        lim = math.radians(self.cfg.clavicle_limit_deg)
        chest_ok = bool(observed[self.chest_obs_bone])
        for b, sh, c_off, d0 in self.clav:
            if not (chest_ok and ok[sh] and ok[self.i_sh_mid]):
                observed[b] = False
                continue
            v = G_chest.T @ (P[sh] - P[self.i_sh_mid]) - c_off
            nv = np.linalg.norm(v)
            if nv < 1e-6:
                observed[b] = False
                continue
            v = v / nv
            ang = math.acos(float(np.clip(np.dot(v, d0), -1.0, 1.0)))
            if ang > lim:
                axis = _cross(d0, v)
                na = np.linalg.norm(axis)
                if na < 1e-9:
                    v = d0
                else:
                    v = _axis_angle_mat(axis / na, np.array(lim)) @ d0
            L = rot_between(d0, v)
            G_obs[b] = G_chest @ L
            observed[b] = True

    # ------------------------------------------------------------------ contact + IK
    def _ankle_speed(self, li: int, t_ns: int, p: np.ndarray) -> float:
        """Ankle speed (m/s) from the displacement over the last ``contact_speed_window_s``; kept
        unchanged until the history spans half the window."""
        win_ns = int(self.cfg.contact_speed_window_s * 1e9)
        hist = self.ankle_hist[li]
        if hist and t_ns <= hist[-1][0]:
            hist.clear()
        hist.append((t_ns, p.copy()))
        while len(hist) > 2 and t_ns - hist[1][0] >= win_ns:
            hist.popleft()
        t_old, p_old = hist[0]
        span = t_ns - t_old
        if span > 0 and 2 * span >= win_ns:
            self.ankle_speed[li] = float(np.linalg.norm(p - p_old) / (span / 1e9))
        return self.ankle_speed[li]

    def _contacts_and_ik(self, t_ns: int, joints: np.ndarray, valid: np.ndarray, floor_z: float,
                         Gf: np.ndarray, Pf: np.ndarray, offsets: np.ndarray) -> tuple[bool, bool]:
        """Foot contact state machine and, for constrained legs, pelvis drop + two-bone IK.
        Updates ``Gf`` / ``Pf`` / ``offsets`` (pelvis) in place; returns the contact flags."""
        cfg = self.cfg
        ankle_rest = float(S.REST_POS_W[S.BONE_INDEX["foot_l"], 2])
        actor_ankle = cfg.actor_ankle_height if cfg.actor_ankle_height is not None else ankle_rest
        thr = cfg.contact_height + (actor_ankle - ankle_rest)
        targets: list[np.ndarray | None] = [None, None]
        for li, (_thigh, _calf, foot, _ball, ank) in enumerate(self.legs):
            if ank is None or not valid[ank]:
                self.ankle_hist[li].clear()
                self.contact[li] = False
                self.lock_target[li] = None
                self.release_t[li] = None
                self.release_offset[li] = None
                continue
            p = joints[ank]
            sp = self._ankle_speed(li, t_ns, p)
            h = float(p[2] - floor_z)
            if self.contact[li]:
                slide = float(np.linalg.norm((Pf[foot] - self.lock_target[li])[:2]))
                if (h > thr + cfg.contact_release_margin or sp > cfg.contact_release_speed
                        or slide > cfg.contact_release_dist):
                    self.contact[li] = False
                    self.release_t[li] = t_ns
                    self.release_offset[li] = self.lock_target[li] - Pf[foot]
                    self.lock_target[li] = None
            elif h < thr and sp < cfg.contact_speed and self.release_t[li] is None:
                self.contact[li] = True
                self.lock_target[li] = Pf[foot].copy()
            if self.contact[li]:
                targets[li] = self.lock_target[li]
            elif self.release_t[li] is not None:
                w = 1.0 - (t_ns - self.release_t[li]) / (cfg.contact_blend_s * 1e9)
                if w > 0:
                    targets[li] = Pf[foot] + w * self.release_offset[li]
                else:
                    self.release_t[li] = None
                    self.release_offset[li] = None
        contacts = (bool(self.contact[0]), bool(self.contact[1]))
        if not cfg.foot_ik or not any(t is not None for t in targets):
            return contacts

        # pelvis drop so that every constrained leg can reach its target
        drop = 0.0
        for li, (thigh, calf, foot, _ball, _) in enumerate(self.legs):
            T = targets[li]
            if T is None:
                continue
            a = float(np.linalg.norm(offsets[calf]))
            b = float(np.linalg.norm(offsets[foot]))
            r = a + b
            D = T - Pf[thigh]
            dxy2 = float(D[0] ** 2 + D[1] ** 2)
            if float(np.dot(D, D)) > (r + 1e-4) ** 2:
                if dxy2 < r * r:
                    need = -math.sqrt(r * r - dxy2) - float(D[2])
                else:
                    need = -float(D[2])
                drop = max(drop, need)
        drop = float(np.clip(drop, 0.0, cfg.max_pelvis_drop))
        if drop > 0:
            Pf[1:, 2] -= drop
            pelvis_i = S.BONE_INDEX["pelvis"]
            offsets[pelvis_i, 2] -= drop
        for li, (thigh, calf, foot, ball, _) in enumerate(self.legs):
            T = targets[li]
            if T is None:
                continue
            self._two_bone_ik(thigh, calf, foot, ball, T, Gf, Pf, offsets)
        return contacts

    def _two_bone_ik(self, thigh: int, calf: int, foot: int, ball: int, T: np.ndarray,
                     Gf: np.ndarray, Pf: np.ndarray, offsets: np.ndarray) -> None:
        """Analytic two-bone IK: put the ankle on ``T`` keeping the plane of hip, knee and target.

        The knee is placed at ``H + a (cos A D + sin A p)`` (law of cosines, ``D`` hip -> target,
        ``p`` the current knee direction orthogonalised against ``D``); thigh and calf are turned by
        minimal rotations (preserving their twist), the foot keeps its global orientation."""
        H, K, A = Pf[thigh], Pf[calf], Pf[foot]
        a = float(np.linalg.norm(K - H))
        b = float(np.linalg.norm(A - K))
        if a < 1e-6 or b < 1e-6:
            return
        D = T - H
        dist = float(np.linalg.norm(D))
        if dist < 1e-6:
            return
        Du = D / dist
        dist = float(np.clip(dist, abs(a - b) + 1e-4, a + b))
        p = (K - H) - np.dot(K - H, Du) * Du
        if np.linalg.norm(p) < 1e-6:
            p = Gf[thigh] @ np.array([0.0, -1.0, 0.0])        # knee forward
            p = p - np.dot(p, Du) * Du
        p = _unit(p)
        cos_a = float(np.clip((a * a + dist * dist - b * b) / (2.0 * a * dist), -1.0, 1.0))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        K2 = H + a * (cos_a * Du + sin_a * p)
        R1 = rot_between(K - H, K2 - H)
        G_thigh = R1 @ Gf[thigh]
        v = R1 @ (A - K)
        R2 = rot_between(v, (H + Du * dist) - K2)
        G_calf = R2 @ R1 @ Gf[calf]
        G_foot = Gf[foot]
        Gf[thigh] = G_thigh
        Gf[calf] = G_calf
        Pf[calf] = H + G_thigh @ offsets[calf]
        Pf[foot] = Pf[calf] + G_calf @ offsets[foot]
        Pf[ball] = Pf[foot] + G_foot @ offsets[ball]
