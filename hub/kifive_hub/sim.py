"""Synthetic actor + synthetic phones that speak the real protocol to a hub (no hardware needed).

* :class:`SimActor`: a forward-kinematics KiFive skeleton walking in a circle with a planted-foot
  gait (feet stay still during stance; the legs are solved with analytic two-bone IK; the swing
  foot follows a smooth arc), arm swing, a periodic right-hand wave, finger curls, and a talking /
  blinking / smiling face (:func:`kifive_hub.face.deform_face`). Spine and neck rotations are
  distributed evenly over their bones, which is exactly the solver's slerp model, so the solved
  skeleton can match the ground truth closely.
* :func:`make_sim_rig`: phone cameras on a circle (default 3 m radius, 120 deg apart for 3 phones,
  2.3 m high looking down at the actor), mounted in portrait (raw sensor image 1280x720 rolled by
  90 deg, ``SENSOR_ORIENTATION`` 90), focal length ~950 px with per-phone variation and realistic
  lens distortion.
* :class:`SimPhone` (a :class:`~kifive_hub.net.phone.PhoneClient`): its own clock (offset, drift),
  frame phase, exposure / rolling shutter (keypoints of each image row are taken at that row's
  time), inference time, Wi-Fi delay + jitter + spikes + loss (:class:`~kifive_hub.net.phone.NetSim`).
  It sends HELLO / STATUS, answers pings, honours CONFIG (mode, fps, model -> layout, upload
  intervals, JPEG quality) and COMMANDs, sends 60 fps FRAMEs in ``track`` / ``preview`` mode with
  keypoints = projected joints + noise (+ self-occlusion and rare outliers), uploads preview JPEGs
  (a rendered stick figure) and, in ``calibrate`` mode, full-size JPEGs of a rendered ChArUco board
  (:func:`kifive_hub.calibration.synth.render_board_view`), one per hub-time slot (``X-KF-Slot``,
  SPEC 9 step 2) once it has a hub-time estimate. Phones listed in ``SimConfig.ts_unknown`` report
  the camera timestamp source ``UNKNOWN`` (sensor timestamps in the uptime base, which lags
  elapsedRealtime by the time the phone slept): they convert them like the kifive app
  (``FLAG_TS_CONVERTED``), or with ``ts_convert=False`` send them unconverted (SPEC 2.2).
* :class:`BoardOperator`: what a person does during the calibration wizard. It follows the hub's
  wizard step (polled from ``/api/calibration``): ``intrinsics`` - a board close to each phone at
  varied positions / tilts (each phone gets its own virtual board so all phones collect views in
  parallel); ``extrinsics`` - one board held still at poses through the capture volume (hold
  ``board_hold_s``, then turned away while carried to the next pose for ``board_move_s``);
  ``floor`` - the board lying on the floor at the world origin.
* :class:`Simulator` ties it together and provides the ground truth (calibration, poses).

All simulated times use the hub clock (:func:`kifive_hub.clock.now_ns`) as "true time", so tests
running hub and simulator in one process can compare the hub's output with the ground truth at the
same instant.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import protocol as P
from . import quat as Q
from . import skeleton as S
from .calibration import synth as CS
from .clock import now_ns, now_s
from .calibration.geometry import make_T
from .calibration.store import BoardConfig, Calibration, CameraCalib
from .face import deform_face
from .layouts import FACE0, Layout, get_layout
from .models import CATALOG
from .net.phone import NetSim, PhoneClient

__all__ = [
    "ActorConfig",
    "BoardOperator",
    "SimActor",
    "SimConfig",
    "SimPhone",
    "Simulator",
    "layout_for_model",
    "make_sim_rig",
]

log = logging.getLogger(__name__)

B = S.BONE_INDEX


# ============================================================================================
# small rotation helpers (3x3 matrices)
# ============================================================================================


def _rot(axis: Any, deg: float) -> np.ndarray:
    """Rotation matrix about ``axis`` (any length) by ``deg`` degrees (Rodrigues)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    x, y, z = a
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _rz(deg: float) -> np.ndarray:
    return _rot((0.0, 0.0, 1.0), deg)


def _frame(d: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Orthonormal frame with columns ``[d, h_perp, d x h_perp]``."""
    d = d / np.linalg.norm(d)
    h = h - np.dot(h, d) * d
    h = h / np.linalg.norm(h)
    return np.column_stack((d, h, np.cross(d, h)))


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _slerp_mat(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    if w <= 0.0:
        return a
    if w >= 1.0:
        return b
    return Q.to_matrix(Q.slerp(Q.from_matrix(a), Q.from_matrix(b), w))


# ============================================================================================
# actor
# ============================================================================================


@dataclass
class ActorConfig:
    """Motion of the synthetic actor."""

    walk_radius_m: float = 0.7          # circle walked around the world origin (counter-clockwise)
    walk_speed_mps: float = 0.5
    stride_period_s: float = 1.1        # one full gait cycle (two steps)
    stance_fraction: float = 0.6        # fraction of the cycle a foot is on the ground
    pelvis_height_m: float = 0.90
    step_height_m: float = 0.07
    arm_lower_deg: float = 75.0         # arms down from the T-pose
    arm_swing_deg: float = 18.0
    wave_period_s: float = 10.0         # the right hand waves every wave_period_s ...
    wave_duration_s: float = 3.5        # ... for this long
    wave_start_s: float = 3.0
    finger_period_s: float = 4.0        # finger curl cycle
    start_angle_deg: float = -90.0      # position on the circle at t = 0 (in front of camera 0)
    face: bool = True                   # animate the face (talking, blinking, smiling)


class SimActor:
    """Deterministic KiFive skeleton animation, a function of time in seconds."""

    def __init__(self, cfg: ActorConfig | None = None) -> None:
        self.cfg = cfg or ActorConfig()
        self.offsets = S.rest_local_offsets().copy()
        self.l_thigh = float(np.linalg.norm(S.REST_POS_W[B["calf_l"]] - S.REST_POS_W[B["thigh_l"]]))
        self.l_calf = float(np.linalg.norm(S.REST_POS_W[B["foot_l"]] - S.REST_POS_W[B["calf_l"]]))
        self.hip_offset = {s: S.REST_POS_W[B[f"thigh_{s}"]] - S.REST_POS_W[B["pelvis"]] for s in "lr"}
        self.ankle_h = float(S.REST_POS_W[B["foot_l"]][2])
        self._finger_axes = {}
        for s in "lr":
            for f in ("thumb", "index", "middle", "ring", "pinky"):
                for k in (1, 2, 3):
                    self._finger_axes[f"{f}_0{k}_{s}"] = self._axes(f"{f}_0{k}_{s}")
        self._cache: OrderedDict = OrderedDict()
        self._kcache: OrderedDict = OrderedDict()

    @staticmethod
    def _axes(bone: str) -> tuple[np.ndarray, np.ndarray]:
        """(flexion axis, abduction axis) of a finger bone in its rest frame (palm down)."""
        side = bone[-1]
        finger, k = bone[:-2].rsplit("_", 1)
        k = int(k)
        child = (S.REST_POS_W[B[f"{finger}_0{k + 1}_{side}"]] if k < 3 else S.REST_TIPS_W[f"{finger}_tip_{side}"])
        d0 = child - S.REST_POS_W[B[bone]]
        d0 /= np.linalg.norm(d0)
        n0 = np.array([0.0, 0.0, -1.0])                   # palm normal
        e3 = n0 - np.dot(n0, d0) * d0
        e3 /= np.linalg.norm(e3)
        a = np.cross(d0, e3)                              # rotating d0 about +a moves it toward the palm
        return a / np.linalg.norm(a), e3

    # ------------------------------------------------------------------ gait
    def _pelvis_xy(self, t: float) -> tuple[np.ndarray, float]:
        c = self.cfg
        om = c.walk_speed_mps / c.walk_radius_m
        phi = math.radians(c.start_angle_deg) + om * t
        heading = phi + math.pi          # rest forward is -Y; Rz(phi + pi) maps it onto the CCW tangent
        return np.array([c.walk_radius_m * math.cos(phi), c.walk_radius_m * math.sin(phi)]), heading

    def _plant(self, t_stance_start: float, sgn: float) -> tuple[np.ndarray, float]:
        c = self.cfg
        t_mid = t_stance_start + 0.5 * c.stance_fraction * c.stride_period_s
        p, yaw = self._pelvis_xy(t_mid)
        lat = _rz(math.degrees(yaw))[:2, :2] @ np.array([sgn * abs(self.hip_offset["l"][0]), 0.0])
        return p + lat, yaw

    def _foot(self, t: float, side: str) -> tuple[np.ndarray, float]:
        """Ankle position (world) and foot yaw of one foot at time ``t``."""
        c = self.cfg
        T, s = c.stride_period_s, c.stance_fraction
        off, sgn = (0.0, 1.0) if side == "l" else (0.5, -1.0)
        u = t / T - off
        k = math.floor(u)
        f = u - k
        t_k = (k + off) * T
        p0, y0 = self._plant(t_k, sgn)
        if f < s:
            return np.array([p0[0], p0[1], self.ankle_h]), y0
        tau = (f - s) / (1.0 - s)
        w = _smoothstep(tau)
        p1, y1 = self._plant(t_k + T, sgn)
        p = p0 + (p1 - p0) * w
        return np.array([p[0], p[1], self.ankle_h + c.step_height_m * math.sin(math.pi * tau)]), y0 + _wrap_pi(y1 - y0) * w

    def _leg(self, hip: np.ndarray, ankle: np.ndarray, fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Two-bone IK: global rotations of thigh and calf placing the ankle at ``ankle`` with the
        knee bending toward ``fwd``."""
        l1, l2 = self.l_thigh, self.l_calf
        d = ankle - hip
        dist = float(np.linalg.norm(d))
        u = d / dist
        dist = min(max(dist, abs(l1 - l2) + 1e-3), (l1 + l2) * 0.9995)
        cos_a = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        fp = fwd - np.dot(fwd, u) * u
        fp /= np.linalg.norm(fp)
        knee = hip + l1 * (cos_a * u + sin_a * fp)
        foot = knee + l2 * ((hip + dist * u) - knee) / np.linalg.norm((hip + dist * u) - knee)
        rest = _frame(np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]))
        G_thigh = _frame(knee - hip, fwd) @ rest.T
        G_calf = _frame(foot - knee, fwd) @ rest.T
        return G_thigh, G_calf

    # ------------------------------------------------------------------ pose
    def _wave_weight(self, t: float) -> float:
        c = self.cfg
        if c.wave_period_s <= 0 or c.wave_duration_s <= 0:
            return 0.0
        u = (t - c.wave_start_s) % c.wave_period_s
        if t < c.wave_start_s or u > c.wave_duration_s:
            return 0.0
        ramp = 0.5
        return _smoothstep(u / ramp) * _smoothstep((c.wave_duration_s - u) / ramp)

    def _compute(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        T = c.stride_period_s
        g = 2.0 * math.pi * t / T                       # gait phase (left foot plants at g = 0)
        L = np.repeat(np.eye(3)[None], S.NUM_BONES, axis=0)
        pos = self.offsets.copy()

        # pelvis: on the circle, facing the walking direction, gait rotation / bob / slight lean
        pxy, heading = self._pelvis_xy(t)
        h = c.pelvis_height_m + 0.01 * math.cos(2.0 * g - math.pi * c.stance_fraction)
        Gp = _rz(math.degrees(heading) + 4.0 * math.sin(g)) @ _rot((0, 1, 0), 2.5 * math.cos(g)) @ _rot((1, 0, 0), 3.0)
        L[B["pelvis"]] = Gp
        pos[B["pelvis"]] = (pxy[0], pxy[1], h)
        # spine: chest counter-rotates against the pelvis, spread evenly (= the solver's slerp model)
        M = _rz(-7.0 / 5.0 * math.sin(g)) @ _rot((1, 0, 0), 2.0 / 5.0)
        for k in range(1, 6):
            L[B[f"spine_0{k}"]] = M
        # neck / head: looking around, spread over neck_01, neck_02, head (1/3 each)
        yaw = 22.0 * math.sin(2.0 * math.pi * t / 7.3)
        pitch = 6.0 + 8.0 * math.sin(2.0 * math.pi * t / 5.1)
        Mh = _rz(yaw / 3.0) @ _rot((1, 0, 0), pitch / 3.0)
        for b in ("neck_01", "neck_02", "head"):
            L[B[b]] = Mh

        # arms: lowered, swinging opposite to the legs; the right arm waves now and then
        ww = self._wave_weight(t)
        for s, sx in (("l", 1.0), ("r", -1.0)):
            fwd = c.arm_swing_deg * (-math.cos(g) if s == "l" else math.cos(g))
            Lu = _rot((1, 0, 0), -fwd) @ _rot((0, 1, 0), sx * c.arm_lower_deg)
            hinge = np.cross([sx, 0.0, 0.0], [0.0, -1.0, 0.0])
            Ll = _rot(hinge, 20.0 + 0.4 * max(0.0, fwd))
            if s == "r" and ww > 0:
                Lu_w = _rot((0, 1, 0), 15.0) @ _rot((1, 0, 0), -90.0)
                Ll_w = _rot(hinge, 90.0 + 25.0 * math.sin(2.0 * math.pi * 1.6 * t))
                Lu, Ll = _slerp_mat(Lu, Lu_w, ww), _slerp_mat(Ll, Ll_w, ww)
            L[B[f"upperarm_{s}"]] = Lu
            L[B[f"lowerarm_{s}"]] = Ll
            flex_axis = np.cross([sx, 0.0, 0.0], [0.0, 0.0, -1.0])
            L[B[f"hand_{s}"]] = _rot(flex_axis, 12.0 * math.sin(2.0 * math.pi * t / 3.1 + (0 if s == "l" else 1.0)))
            # fingers curl and open; the waving hand is open
            curl = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / c.finger_period_s + (0.0 if s == "l" else 2.0))
            if s == "r":
                curl *= 1.0 - ww
            for fi, f in enumerate(("index", "middle", "ring", "pinky")):
                a1, e1 = self._finger_axes[f"{f}_01_{s}"]
                spread = (-7.0 + 4.5 * fi) * (1.0 - curl)
                L[B[f"{f}_01_{s}"]] = _rot(e1, spread) @ _rot(a1, 75.0 * curl)
                L[B[f"{f}_02_{s}"]] = _rot(self._finger_axes[f"{f}_02_{s}"][0], 95.0 * curl)
                L[B[f"{f}_03_{s}"]] = _rot(self._finger_axes[f"{f}_03_{s}"][0], 60.0 * curl)
            for k, ang in ((1, 20.0), (2, 30.0), (3, 35.0)):
                L[B[f"thumb_0{k}_{s}"]] = _rot(self._finger_axes[f"thumb_0{k}_{s}"][0], ang * curl)

        # legs: planted-foot gait via two-bone IK
        fwd_w = _rz(math.degrees(heading)) @ np.array([0.0, -1.0, 0.0])
        for s in "lr":
            hip = pos[B["pelvis"]] + Gp @ self.hip_offset[s]
            ankle, fyaw = self._foot(t, s)
            G_thigh, G_calf = self._leg(hip, ankle, fwd_w)
            G_foot = _rz(math.degrees(fyaw))
            L[B[f"thigh_{s}"]] = Gp.T @ G_thigh
            L[B[f"calf_{s}"]] = G_thigh.T @ G_calf
            L[B[f"foot_{s}"]] = G_calf.T @ G_foot
        return S.fk_matrices(L, pos)

    def pose_matrices(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Global rotation matrices ``(64, 3, 3)`` and positions ``(64, 3)`` at time ``t`` (s)."""
        key = int(round(t * 4000.0))                     # 0.25 ms cache resolution
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = self._compute(key / 4000.0)
        self._cache[key] = out
        if len(self._cache) > 512:
            self._cache.popitem(last=False)
        return out

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Global quaternions ``(64, 4)`` wxyz and positions ``(64, 3)``."""
        gR, gp = self.pose_matrices(t)
        return Q.from_matrix(gR), gp

    def expression(self, t: float) -> dict[str, float]:
        """Face expression amounts for :func:`kifive_hub.face.deform_face`."""
        if not self.cfg.face:
            return {}
        talk_on = (t % 4.0) < 2.4
        env = _smoothstep((t % 4.0) / 0.2) * _smoothstep((2.4 - (t % 4.0)) / 0.2) if talk_on else 0.0
        jaw = env * 0.55 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 3.1 * t))
        bt = (t + 0.7) % 3.7
        blink = max(0.0, 1.0 - abs(bt - 0.09) / 0.09) if bt < 0.18 else 0.0
        smile = 0.35 + 0.3 * math.sin(2.0 * math.pi * t / 6.0)
        brow = 0.6 * max(0.0, math.sin(2.0 * math.pi * t / 5.3)) ** 3
        return {"jaw_open": jaw, "blink_l": blink, "blink_r": blink, "smile_l": smile, "smile_r": smile,
                "brow_up": brow}

    def keypoints(self, t: float, layout: Layout) -> np.ndarray:
        """World positions ``(K, 3)`` of the layout's keypoints (face deformed by the expression)."""
        key = (int(round(t * 4000.0)), layout.id)
        hit = self._kcache.get(key)
        if hit is not None:
            return hit
        tq = key[0] / 4000.0
        gR, gp = self.pose_matrices(tq)
        km = S.keypoint_model(layout)
        X = gp[km.bone] + np.einsum("kij,kj->ki", gR[km.bone], km.offset)
        if layout.id == 1 and self.cfg.face:
            hb = B["head"]
            F = deform_face(**self.expression(tq))
            X[FACE0:FACE0 + 68] = gp[hb] + (F - S.REST_POS_W[hb]) @ gR[hb].T
        self._kcache[key] = X
        if len(self._kcache) > 512:
            self._kcache.popitem(last=False)
        return X


# ============================================================================================
# rig
# ============================================================================================


def make_sim_rig(n: int = 3, radius: float = 3.0, height: float = 2.3, target: tuple[float, float, float] = (0.0, 0.0, 1.0),
                 image_size: tuple[int, int] = (1280, 720), portrait: bool = True, focal_px: float = 950.0,
                 seed: int = 0, start_deg: float = -90.0, distort: bool = True) -> list[CameraCalib]:
    """Ground-truth phone cameras evenly spread on a circle around ``target`` (see module docstring).

    ``portrait``: phones held upright, so the raw (sensor) image is rotated by 90 deg relative to
    the world (``SENSOR_ORIENTATION`` 90: world up points to the image's -x).
    """
    rng = np.random.default_rng(seed + 7919)
    w, h = image_size
    cams = []
    for i in range(n):
        a = math.radians(start_deg + 360.0 / n * i + rng.uniform(-5, 5))
        r = radius * (1.0 + rng.uniform(-0.05, 0.05))
        c = np.array([r * math.cos(a), r * math.sin(a), height + rng.uniform(-0.1, 0.1)])
        R, t = CS.look_at(c, np.asarray(target, np.float64) + rng.normal(0, 0.05, 3),
                          roll_deg=(-90.0 if portrait else 0.0) + rng.uniform(-2, 2))
        f = (focal_px + rng.uniform(-40, 40)) * w / 1280.0
        K = np.array([[f, 0.0, w / 2 - 0.5 + rng.uniform(-6, 6)],
                      [0.0, f * (1.0 + rng.uniform(-0.002, 0.002)), h / 2 - 0.5 + rng.uniform(-6, 6)],
                      [0.0, 0.0, 1.0]])
        dist = (np.array([0.08, -0.20, 0.0006, -0.0004, 0.08]) * (1.0 + rng.uniform(-0.25, 0.25, 5))) if distort else np.zeros(5)
        did = f"{(0x5135 << 48) | ((seed & 0xFFFF) << 16) | i:016x}"
        cams.append(CameraCalib(device_id=did, name=f"Sim {chr(65 + i)}", image_size=(w, h), K=K, dist=dist, R=R, t=t))
    return cams


def layout_for_model(model_id: str) -> int:
    """Keypoint layout of a catalogue model id (quantized variants included); default 1."""
    base = model_id.removesuffix("-a16w8")
    spec = CATALOG.get(base)
    return int(spec.layout_id) if spec is not None else 1


# ============================================================================================
# calibration board operator
# ============================================================================================


class BoardOperator:
    """Board poses per wizard step (see module docstring). Poses are generated lazily."""

    def __init__(self, board: BoardConfig, cams: list[CameraCalib], seed: int = 0, hold_s: float = 0.8,
                 move_s: float = 0.4, intrinsics_hold_s: float = 0.3, n_room: int = 30, n_intrinsics: int = 40) -> None:
        self.board = board
        self.cams = cams
        self.seed = int(seed)
        self.hold_s = float(hold_s)
        self.move_s = float(move_s)
        self.intrinsics_hold_s = float(intrinsics_hold_s)
        self.n_room = int(n_room)
        self.n_intrinsics = int(n_intrinsics)
        self.step = "idle"
        self.t0 = 0.0
        self._intr: list[list[np.ndarray]] | None = None
        self._room: list[np.ndarray] | None = None
        self._T_cw = [make_T(c.R, c.t) for c in cams]
        self.T_floor = CS.floor_board_pose((0.0, 0.0, 0.0), 0.0)

    def set_step(self, step: str, t_s: float) -> None:
        if step != self.step:
            log.info("board operator: %s -> %s", self.step, step)
            self.step = step
            self.t0 = t_s

    def prepare(self) -> None:
        """Generate the board poses here (the room poses take several seconds of pure-Python work)."""
        if self._intr is None or self._room is None:
            self.set_poses(*_operator_poses(self.board.to_json(), [c.to_json() for c in self.cams], self.seed,
                                            self.n_intrinsics, self.n_room))

    async def prepare_async(self) -> None:
        """Generate the board poses in a separate process, so the simulator's event loop (phones,
        clock-sync pongs) is not starved of the GIL for seconds."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        loop = asyncio.get_running_loop()
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            res = await loop.run_in_executor(pool, _operator_poses, self.board.to_json(),
                                             [c.to_json() for c in self.cams], self.seed, self.n_intrinsics, self.n_room)
        self.set_poses(*res)

    def set_poses(self, intr: list[list[np.ndarray]], room: list[np.ndarray]) -> None:
        self._intr, self._room = intr, room
        log.info("board operator: %d room poses ready", len(room))

    @property
    def ready(self) -> bool:
        return self._intr is not None and self._room is not None

    def _intrinsics(self) -> list[list[np.ndarray]]:
        return self._intr or [[] for _ in self.cams]

    def _room_poses(self) -> list[np.ndarray]:
        return self._room or []

    def T_cam_board(self, cam_index: int, t_s: float) -> np.ndarray | None:
        """Board pose in camera ``cam_index``'s frame at time ``t_s``, or ``None`` (no board visible)."""
        u = t_s - self.t0
        if self.step == "intrinsics":
            poses = self._intrinsics()[cam_index]
            if not poses:
                return None
            return poses[int(u // self.intrinsics_hold_s) % len(poses)]
        if self.step == "extrinsics":
            poses = self._room_poses()
            if not poses:
                return None
            cyc = self.hold_s + self.move_s
            k = int(u // cyc)
            if u - k * cyc > self.hold_s:
                return None                    # being carried to the next pose (printed side away)
            return self._T_cw[cam_index] @ poses[k % len(poses)]
        if self.step == "floor":
            return self._T_cw[cam_index] @ self.T_floor
        return None


def _operator_poses(board_json: dict, cams_json: list[dict], seed: int, n_intrinsics: int, n_room: int
                    ) -> tuple[list[list[np.ndarray]], list[np.ndarray]]:
    """Board poses of :class:`BoardOperator` (module level so a process pool can run it)."""
    board = BoardConfig.from_json(board_json)
    cams = [CameraCalib.from_json(c) for c in cams_json]
    intr = [CS.intrinsics_board_poses(board, cam, n=n_intrinsics, seed=seed * 100 + k) for k, cam in enumerate(cams)]
    room = [T for T, _ in CS.room_board_poses(board, cams, n=n_room, seed=seed + 4242,
                                              volume=((-0.9, 0.9), (-0.9, 0.9), (0.6, 1.7)))]
    return intr, room


# ============================================================================================
# phones
# ============================================================================================


@dataclass
class SimConfig:
    """Simulator options (``kifive-hub sim --help``)."""

    phones: int = 3
    seed: int = 0
    hub_host: str = "127.0.0.1"
    hub_port: int = P.PORT_UDP
    radius_m: float = 3.0
    height_m: float = 2.3
    portrait: bool = True
    image_w: int = 1280
    image_h: int = 720
    focal_px: float = 950.0
    noise_px: float = 1.0                # keypoint noise scale (body ~1 px, hands 1.6x, face 0.8x)
    outlier_prob: float = 0.002          # per keypoint: gross 2D error
    latency_ms: float = 3.0              # one-way network base delay
    jitter_ms: float = 2.0               # exponential jitter (mean)
    spike_prob: float = 0.01
    spike_ms: float = 25.0
    loss: float = 0.005                  # datagram loss probability (both directions)
    max_clock_offset_s: float = 2e5
    max_drift_ppm: float = 40.0
    exposure_ms: float = 4.0
    rolling_skew_ms: float = 16.0
    infer_ms: float = 9.0
    board_step: str = "follow"           # follow (poll the hub's wizard step) | intrinsics | extrinsics | floor | none
    board_hold_s: float = 0.8
    board_move_s: float = 0.4
    intrinsics_hold_s: float = 0.3
    room_poses: int = 30
    supersample: int = 1                 # board render supersampling (2 = slower, slightly sharper)
    t0_ns: int | None = None             # actor time origin on the hub clock (None = now); lets
                                         # another process reconstruct the ground truth
    ts_unknown: tuple[int, ...] = ()     # phones (indices) whose camera timestamp source is UNKNOWN
    ts_convert: bool = True              # those phones convert to elapsedRealtime (the kifive app does)
    sleep_s: float = 3 * 3600.0          # deep sleep since boot: uptime = elapsedRealtime - sleep
    actor: ActorConfig = field(default_factory=ActorConfig)


def _background(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Smooth random grayscale clutter in [0.2, 0.8] (float32), static per phone (the room)."""
    w, h = size
    out = np.zeros((h, w), np.float32)
    for cells, amp in ((4, 0.25), (12, 0.12), (40, 0.05)):
        small = rng.uniform(-1.0, 1.0, (max(2, h * cells // max(w, h)), cells)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    out += np.float32(0.5)
    return np.clip(out, 0.2, 0.8)


class SimPhone(PhoneClient):
    """One simulated phone (see module docstring)."""

    def __init__(self, sim: Simulator, index: int, cam: CameraCalib, rng: np.random.Generator) -> None:
        cfg = sim.cfg
        self.sim = sim
        self.index = index
        self.cam0 = cam
        self.rng = np.random.default_rng(rng.integers(1 << 62))
        self.offset_ns = int(self.rng.uniform(1e3, max(cfg.max_clock_offset_s, 1e3 + 1)) * 1e9)
        self.drift = float(self.rng.uniform(-cfg.max_drift_ppm, cfg.max_drift_ppm)) * 1e-6
        self.t_ref = sim.t0_ns
        self.phase_ns = int(self.rng.uniform(0.0, 1e9 / 60.0))
        self.exposure_ns = int(cfg.exposure_ms * 1e6)
        self.skew_ns = int(cfg.rolling_skew_ms * 1e6)
        self.ts_unknown = index in cfg.ts_unknown
        self.ts_convert = bool(cfg.ts_convert)
        self.sleep_ns = int(cfg.sleep_s * 1e9)
        net = NetSim(base_ms=cfg.latency_ms, jitter_ms=cfg.jitter_ms, spike_prob=cfg.spike_prob, spike_ms=cfg.spike_ms,
                     loss=cfg.loss, seed=int(self.rng.integers(1 << 31)))
        super().__init__(cam.device_id, cam.name, (cfg.hub_host, cfg.hub_port), clock_ns=self.phone_clock, net=net,
                         device_model="kifive-sim", soc="simulated")
        self.frame_seq = 0
        self.frames_sent = 0
        self.frames_skipped = 0
        self.upload_seq = 0
        self.uploads_dropped = 0
        self.slot_uploads = 0
        self.focus_locked = True
        self.exposure_locked = True
        self.identify_until = 0.0
        self._snapshot = False
        self._upload_busy = False
        self._last_start = 0
        self._fps_times: list[int] = []
        self._bg: np.ndarray | None = None
        self._cam_cache: tuple[tuple[int, int], CameraCalib] | None = None
        self._prev_kp: tuple[float, int, np.ndarray] | None = None
        self._scene_bg: tuple[tuple, np.ndarray] | None = None
        self.battery = 100.0 - 20.0 * float(self.rng.random())
        # an imperfect LENS_INTRINSIC_CALIBRATION hint (~1.5 % focal error), as many phones report
        e = 1.0 + float(self.rng.uniform(-0.015, 0.015))
        K = cam.K
        self.intrinsics_hint = [float(K[0, 0] * e), float(K[1, 1] * e), float(K[0, 2]), float(K[1, 2]), 0.0]

    # ------------------------------------------------------------------ clock
    def phone_time(self, t_true_ns: int) -> int:
        """Phone clock (elapsedRealtimeNanos) at true (hub clock) time ``t_true_ns``."""
        return int(t_true_ns) + self.offset_ns + int((int(t_true_ns) - self.t_ref) * self.drift)

    def phone_clock(self) -> int:
        return self.phone_time(now_ns())

    def capture_ts(self, t_true_ns: int) -> int:
        """Capture timestamp as sent (FRAME, ``X-KF-Timestamp``): elapsedRealtime, or for an UNKNOWN
        timestamp source the uptime base (elapsedRealtime - sleep) unless the phone converts it."""
        t = self.phone_time(t_true_ns)
        return t - self.sleep_ns if self.ts_unknown and not self.ts_convert else t

    def ts_flags(self) -> int:
        if not self.ts_unknown:
            return P.FLAG_TS_REALTIME
        return P.FLAG_TS_CONVERTED if self.ts_convert else 0

    def true_offset_ns(self, t_true_ns: int) -> float:
        """Phone minus hub clock at ``t_true_ns`` (what the hub's ClockModel should find)."""
        return float(self.phone_time(t_true_ns) - int(t_true_ns))

    # ------------------------------------------------------------------ camera
    @property
    def size(self) -> tuple[int, int]:
        return int(self.cam_cfg("width", self.cam0.image_size[0])), int(self.cam_cfg("height", self.cam0.image_size[1]))

    @property
    def cam(self) -> CameraCalib:
        """Ground-truth camera at the configured resolution (K scaled with the image size)."""
        size = self.size
        if self._cam_cache is None or self._cam_cache[0] != size:
            w0, h0 = self.cam0.image_size
            sx, sy = size[0] / w0, size[1] / h0
            K = self.cam0.K.copy()
            K[0, 0] *= sx
            K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
            K[1, 1] *= sy
            K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
            cam = CameraCalib(self.cam0.device_id, self.cam0.name, size, K, self.cam0.dist, self.cam0.R, self.cam0.t)
            self._cam_cache = (size, cam)
            self._bg = None
        return self._cam_cache[1]

    @property
    def fps(self) -> float:
        return float(self.cam_cfg("fps", 60))

    @property
    def layout(self) -> Layout:
        return get_layout(layout_for_model(str(self.cfg("model_id", "rtmw-m-256"))))

    def period_ns(self) -> float:
        return 1e9 / max(self.fps, 1.0) / (1.0 + self.drift)       # phone frame period in true time

    def next_frame_start(self, after_ns: int) -> int:
        """First exposure start on this phone's frame grid at or after ``after_ns``."""
        period = self.period_ns()
        g0 = self.sim.t0_ns + self.phase_ns
        k = math.ceil((after_ns - g0) / period)
        return int(round(g0 + k * period))

    # ------------------------------------------------------------------ PhoneClient hooks
    def camera_info(self) -> dict:
        w, h = self.size
        cam = self.cam
        hint = list(self.intrinsics_hint)
        if (w, h) != tuple(self.cam0.image_size):
            hint = [float(cam.K[0, 0]), float(cam.K[1, 1]), float(cam.K[0, 2]), float(cam.K[1, 2]), 0.0]
        return {"camera_id": "0", "physical_id": None, "width": w, "height": h, "fps": int(self.fps),
                "timestamp_source": "UNKNOWN" if self.ts_unknown else "REALTIME", "sensor_orientation": 90,
                "upright_rotation_deg": 90.0 if self.sim.cfg.portrait else 0.0,
                "focus_locked": self.focus_locked, "focus_distance_diopters": 0.33,
                "exposure_locked": self.exposure_locked, "exposure_ns": self.exposure_ns, "iso": 400,
                "intrinsics_hint": hint, "distortion_hint": None}

    def model_info(self) -> dict:
        mid = str(self.cfg("model_id", "rtmw-m-256"))
        return {"id": mid, "layout_id": layout_for_model(mid), "backend": "sim", "loaded": True}

    def stats_info(self) -> dict:
        now = now_ns()
        recent = [t for t in self._fps_times if now - t < 2e9]
        self._fps_times = recent
        fps = (len(recent) - 1) / ((recent[-1] - recent[0]) / 1e9) if len(recent) > 2 else 0.0
        self.battery = max(5.0, self.battery - 0.002)
        return {"fps": round(fps, 1), "infer_ms": self.sim.cfg.infer_ms, "det_ms": 0.0,
                "dropped": self.frames_skipped, "battery_pct": int(self.battery),
                "battery_temp_c": round(33.0 + 4.0 * (self.state == "track"), 1), "thermal_status": 0,
                "charging": False}

    def on_command(self, cmd: dict) -> None:
        c = cmd.get("cmd")
        if c == "identify":
            self.identify_until = now_s() + 2.0
            log.info("sim phone %s: identify", self.name)
        elif c in ("lock_focus", "unlock_focus"):
            self.focus_locked = c == "lock_focus"
        elif c in ("lock_exposure", "unlock_exposure"):
            self.exposure_locked = c == "lock_exposure"
        elif c == "snapshot":
            self._snapshot = True
        self.send_status()

    async def start(self) -> None:
        await super().start()
        self.spawn(self._frame_loop(), name=f"sim-{self.index}-frames")
        self.spawn(self._upload_loop(), name=f"sim-{self.index}-uploads")

    # ------------------------------------------------------------------ frames
    async def _frame_loop(self) -> None:
        cfg = self.sim.cfg
        while True:
            if self.state not in ("track", "preview"):
                await asyncio.sleep(0.05)
                continue
            now = now_ns()
            ready_ns = self.exposure_ns + self.skew_ns           # readout complete
            t_start = self.next_frame_start(self._last_start + 1) if self._last_start else 0
            if not self._last_start or now - (t_start + ready_ns) > 100_000_000:
                # first frame, or more than ~6 frames behind (process stalled): resynchronise and
                # count the frames a real phone would have dropped; small delays are absorbed
                t_next = self.next_frame_start(now - ready_ns)
                if self._last_start:
                    self.frames_skipped += max(0, int(round((t_next - self._last_start) / self.period_ns())) - 1)
                t_start = t_next
            infer_ns = int(max(2.0, self.rng.normal(cfg.infer_ms, 0.8)) * 1e6)
            t_ready = t_start + self.exposure_ns + self.skew_ns + infer_ns
            wait = (t_ready - now_ns()) / 1e9
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_start = t_start
            try:
                pkt = self.make_frame(t_start, infer_ns / 1e6)
            except Exception:
                log.exception("sim phone %s: frame failed", self.name)
                continue
            self.send(P.encode_frame(pkt))
            self.frames_sent += 1
            self._fps_times.append(t_start)

    def make_frame(self, t_start: int, infer_ms: float = 9.0) -> P.FramePacket:
        """The FRAME of the exposure starting at true time ``t_start`` (ns)."""
        cfg = self.sim.cfg
        cam = self.cam
        w, h = cam.image_size
        layout = self.layout
        actor = self.sim.actor
        t_eff = t_start + self.exposure_ns / 2 + self.skew_ns / 2
        ts = (t_eff - self.sim.t0_ns) / 1e9
        X1 = actor.keypoints(ts, layout)
        # keypoint velocities for the rolling shutter: backward difference to this phone's previous
        # frame when it is recent (one pose evaluation per frame), else a 4 ms forward difference
        prev = self._prev_kp
        if prev is not None and prev[1] == layout.id and 0.004 <= ts - prev[0] <= 0.035:
            V = (X1 - prev[2]) / (ts - prev[0])
        else:
            V = (actor.keypoints(ts + 0.004, layout) - X1) / 0.004
        self._prev_kp = (ts, layout.id, X1)
        uv1 = cam.project(X1)
        # rolling shutter: row v is exposed skew * (v / h - 1/2) after the frame's mid time
        v = np.clip(np.nan_to_num(uv1[:, 1], nan=h / 2), 0.0, h - 1.0)
        dt = self.skew_ns / 1e9 * (v / h - 0.5)
        X = X1 + V * dt[:, None]
        uv = cam.project(X)
        K = layout.num_kpts
        rng = self.rng
        noise = np.full(K, 1.0)
        base = np.full(K, 0.9)
        for grp, nz, cf in (("feet", 1.2, 0.85), ("face", 0.8, 0.8), ("left_hand", 1.6, 0.72), ("right_hand", 1.6, 0.72)):
            idx = list(layout.group(grp))               # empty when the layout lacks the group
            noise[idx] = nz
            base[idx] = cf
        noise *= cfg.noise_px
        conf = np.clip(base + rng.normal(0.0, 0.04, K), 0.35, 0.99)
        # crude self-occlusion: points well behind the torso (from this camera) and inside its 2D box
        Xc = cam.to_camera(X)
        torso_names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        ti = [layout.idx(n) for n in torso_names]
        if all(i is not None for i in ti) and np.isfinite(uv[ti]).all():
            zc = float(np.mean(Xc[ti, 2]))
            lo = uv[ti].min(axis=0) - 10.0
            hi = uv[ti].max(axis=0) + 10.0
            occl = (Xc[:, 2] > zc + 0.12) & np.all((uv >= lo) & (uv <= hi), axis=1)
            conf[occl] *= 0.5
            noise[occl] *= 3.0
        uv = uv + rng.normal(0.0, 1.0, uv.shape) * noise[:, None]
        out = rng.random(K) < cfg.outlier_prob
        if out.any():
            uv[out] += rng.normal(0.0, 20.0, (int(out.sum()), 2))
            conf[out] = 0.45
        vis = np.isfinite(uv).all(axis=1) & (Xc[:, 2] > 0.05)
        vis &= (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
        kp = np.zeros((K, 3), np.float32)
        kp[vis, :2] = uv[vis]
        kp[vis, 2] = conf[vis]
        body = [i for i in layout.body_indices if vis[i]]
        if body:
            b0 = uv[body].min(axis=0)
            b1 = uv[body].max(axis=0)
            pad = 0.1 * (b1 - b0)
            bbox = (float(b0[0] - pad[0]), float(b0[1] - pad[1]), float(b1[0] + pad[0]), float(b1[1] + pad[1]))
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)
        person = len(body) >= 6
        flags = self.ts_flags() | (P.FLAG_PERSON if person else 0) | (P.FLAG_ROTATED_CROP if self.sim.cfg.portrait else 0)
        if not person:
            kp[:] = 0.0
        self.frame_seq = (self.frame_seq + 1) & 0xFFFFFFFF
        return P.FramePacket(device_id=self.device_id, frame_seq=self.frame_seq, capture_ts_ns=self.capture_ts(t_start),
                             exposure_ns=self.exposure_ns, rolling_skew_ns=self.skew_ns, image_w=w, image_h=h,
                             layout_id=layout.id, infer_time_ms=float(infer_ms), person_score=0.93 if person else 0.0,
                             bbox=bbox, flags=flags, kpts=kp)

    # ------------------------------------------------------------------ uploads
    def next_slot_frame(self, after_ns: int) -> tuple[int, int]:
        """``(t_start, slot)``: the first frame starting at or after true time ``after_ns`` that is
        the frame of a new hub-time slot (:meth:`~kifive_hub.net.phone.PhoneClient.calib_slot`).
        Needs a hub-time estimate (a ping)."""
        period = self.period_ns()
        phone_period = 1e9 / max(self.fps, 1.0)
        t = self.next_frame_start(after_ns)
        while True:
            k = self.calib_slot(self.phone_time(t) + self.exposure_ns // 2 + self.skew_ns // 2, phone_period)
            if k is not None:
                return t, k
            t = self.next_frame_start(t + int(period / 2))

    async def _upload_loop(self) -> None:
        last = 0
        while True:
            mode = self.state
            kind = None
            interval_ms = 0.0
            if self._snapshot:
                kind = "snapshot"
            elif mode == "calibrate":
                kind, interval_ms = "calib", float(self.cfg("calib_interval_ms", 250))
            elif mode == "preview" or (mode == "track" and float(self.cfg("preview_interval_ms", 500)) > 0):
                kind, interval_ms = "preview", max(50.0, float(self.cfg("preview_interval_ms", 500)))
            if kind is None:
                await asyncio.sleep(0.05)
                continue
            now = now_ns()
            slot = None
            if kind == "calib" and self.hub_offset_ns() is not None:
                # synchronised uploads: the frame of the next hub-time slot (SPEC 9 step 2)
                t_start, slot = self.next_slot_frame(now)
            else:
                if kind != "snapshot" and now - last < interval_ms * 1e6:
                    await asyncio.sleep(min(0.05, (interval_ms * 1e6 - (now - last)) / 1e9))
                    continue
                t_start = self.next_frame_start(max(now, last + int(interval_ms * 1e6)) if kind != "snapshot" else now)
            wait = (t_start + self.exposure_ns + self.skew_ns - now_ns()) / 1e9
            if wait > 0:
                await asyncio.sleep(wait)
            last = t_start
            if slot is not None:
                self.last_calib_slot = slot              # used or skipped, never queued
            if kind == "snapshot":
                self._snapshot = False
            if self._upload_busy:
                self.uploads_dropped += 1            # like a phone whose encoder is still busy
                continue
            self._upload_busy = True
            self.spawn(self._render_and_upload(kind, t_start, slot), name=f"sim-{self.index}-upload")

    async def _render_and_upload(self, kind: str, t_start: int, slot: int | None = None) -> None:
        try:
            loop = asyncio.get_running_loop()
            jpeg = await loop.run_in_executor(self.sim.executor, self.render_jpeg, kind, t_start)
            self.upload_seq += 1
            if await self.upload_jpeg(jpeg, kind, self.capture_ts(t_start), self.exposure_ns, self.skew_ns,
                                      self.upload_seq, slot=slot) and slot is not None:
                self.slot_uploads += 1
        except Exception:
            log.exception("sim phone %s: upload failed", self.name)
        finally:
            self._upload_busy = False

    def _background(self) -> np.ndarray:
        if self._bg is None:
            self._bg = _background(self.size, np.random.default_rng(self.index + 17))
        return self._bg

    def render_jpeg(self, kind: str, t_start: int) -> bytes:
        """JPEG of the camera image at exposure start ``t_start`` (worker thread)."""
        t_eff = t_start + self.exposure_ns / 2 + self.skew_ns / 2
        ts = (t_eff - self.sim.t0_ns) / 1e9
        q = int(self.cfg("jpeg_quality", 90))
        rng = np.random.default_rng(int(t_start) & 0x7FFFFFFF)
        T_cb = self.sim.operator.T_cam_board(self.index, ts) if self.state == "calibrate" else None
        if kind in ("calib", "snapshot") and (T_cb is not None or self.state == "calibrate"):
            cam = self.cam
            bg = self._background()
            if T_cb is None:
                img = np.clip(bg * 255.0 + rng.normal(0.0, 2.0, bg.shape), 0, 255).astype(np.uint8)
            else:
                img = CS.render_board_view(self.sim.board, cam.K, cam.dist, cam.image_size, T_cb[:3, :3], T_cb[:3, 3],
                                           blur_sigma=0.7, noise_sigma=2.0, rng=rng,
                                           supersample=self.sim.cfg.supersample, background=bg)
        else:
            maxw = None if kind == "snapshot" else int(self.cfg("preview_max_width", 640))
            img = self.render_scene(ts, maxw)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, max(10, min(100, q))])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return buf.tobytes()

    def _scene_background(self, s: float, proj: Any) -> np.ndarray:
        """Static part of the preview image (gradient + floor grid), cached per scale."""
        key = (self.size, round(s, 6))
        if self._scene_bg is not None and self._scene_bg[0] == key:
            return self._scene_bg[1]
        w, h = self.size
        W, H = max(1, int(round(w * s))), max(1, int(round(h * s)))
        img = np.zeros((H, W, 3), np.float32)
        img[:] = (46, 40, 36)
        img += np.linspace(0, 30, W, dtype=np.float32)[None, :, None]
        img = np.clip(img, 0, 255).astype(np.uint8)
        for k in np.arange(-2.0, 2.01, 0.5):
            for a, b in (((k, -2.0, 0.0), (k, 2.0, 0.0)), ((-2.0, k, 0.0), (2.0, k, 0.0))):
                pts = proj(np.linspace(a, b, 20))
                ok = np.isfinite(pts).all(axis=1)
                for p, q in zip(pts[:-1][ok[:-1] & ok[1:]], pts[1:][ok[:-1] & ok[1:]], strict=True):
                    cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), (80, 80, 80), 1,
                             cv2.LINE_AA)
        self._scene_bg = (key, img)
        return img

    def render_scene(self, ts: float, max_width: int | None) -> np.ndarray:
        """A simple synthetic camera image: floor grid and the actor as a stick figure (BGR)."""
        cam = self.cam
        w = cam.image_size[0]
        s = 1.0 if not max_width or max_width >= w else max_width / w

        def proj(X: np.ndarray) -> np.ndarray:
            return cam.project(np.asarray(X, np.float64).reshape(-1, 3)) * s

        img = self._scene_background(s, proj).copy()
        W, H = img.shape[1], img.shape[0]
        _, gp = self.sim.actor.pose_matrices(ts)
        P2 = proj(gp)
        for i, p in enumerate(S.PARENTS):
            if p <= 0 or not (np.isfinite(P2[i]).all() and np.isfinite(P2[p]).all()):
                continue
            thin = any(f in S.BONES[i] for f in ("thumb", "index", "middle", "ring", "pinky"))
            col = (90, 200, 255) if S.BONES[i].endswith("_l") else (255, 170, 90) if S.BONES[i].endswith("_r") else (220, 220, 220)
            cv2.line(img, tuple(np.round(P2[p]).astype(int)), tuple(np.round(P2[i]).astype(int)), col,
                     1 if thin else max(2, int(4 * s)), cv2.LINE_AA)
        X = self.sim.actor.keypoints(ts, get_layout(1))
        F = proj(X[FACE0:FACE0 + 68])
        for p in F[np.isfinite(F).all(axis=1)]:
            cv2.circle(img, tuple(np.round(p).astype(int)), 1, (200, 255, 200), -1)
        if now_s() < self.identify_until:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (255, 255, 255), max(4, W // 40))
        cv2.putText(img, self.name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        return img


# ============================================================================================
# simulator
# ============================================================================================


class Simulator:
    """N synthetic phones + one actor + the board operator (see module docstring)."""

    def __init__(self, cfg: SimConfig | None = None, board: BoardConfig | None = None) -> None:
        self.cfg = cfg or SimConfig()
        c = self.cfg
        self.t0_ns = int(c.t0_ns) if c.t0_ns is not None else now_ns()
        self.board = board or BoardConfig()
        self.cams = make_sim_rig(c.phones, c.radius_m, c.height_m, image_size=(c.image_w, c.image_h), portrait=c.portrait,
                                 focal_px=c.focal_px, seed=c.seed)
        self.actor = SimActor(c.actor)
        self.operator = BoardOperator(self.board, self.cams, seed=c.seed, hold_s=c.board_hold_s, move_s=c.board_move_s,
                                      intrinsics_hold_s=c.intrinsics_hold_s, n_room=c.room_poses)
        rng = np.random.default_rng(c.seed)
        self.phones = [SimPhone(self, i, cam, rng) for i, cam in enumerate(self.cams)]
        self.executor = ThreadPoolExecutor(max_workers=max(2, min(4, c.phones)), thread_name_prefix="kf-sim")
        self._tasks: list[asyncio.Task] = []
        self.gt_installed = False

    # ------------------------------------------------------------------ ground truth
    def ground_truth(self) -> Calibration:
        """The true calibration (world = floor frame with the floor board at the origin)."""
        return Calibration(cameras=[CameraCalib(c.device_id, c.name, c.image_size, c.K, c.dist, c.R, c.t)
                                    for c in self.cams],
                           board=BoardConfig.from_json(self.board.to_json()),
                           world={"method": "board_floor", "floor_z": 0.0, "source": "simulator ground truth"},
                           created="")

    def write_ground_truth(self, path: str | Path) -> Path:
        path = Path(path)
        self.ground_truth().save(path)
        return path

    def actor_time(self, t_hub_ns: int) -> float:
        return (int(t_hub_ns) - self.t0_ns) / 1e9

    def gt_pose(self, t_hub_ns: int) -> tuple[np.ndarray, np.ndarray]:
        """True global bone quaternions and positions at hub time ``t_hub_ns``."""
        return self.actor.pose(self.actor_time(t_hub_ns))

    def gt_keypoints(self, t_hub_ns: int, layout_id: int = 1) -> np.ndarray:
        return self.actor.keypoints(self.actor_time(t_hub_ns), get_layout(layout_id))

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        for ph in self.phones:
            await ph.start()
        if self.cfg.board_step != "none":
            self._tasks.append(asyncio.create_task(self._prepare_operator(), name="sim-board-poses"))
        self._tasks.append(asyncio.create_task(self._operator_loop(), name="sim-operator"))
        log.info("simulator: %d phones -> %s:%d", len(self.phones), self.cfg.hub_host, self.cfg.hub_port)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        for ph in self.phones:
            await ph.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)

    async def install_ground_truth(self, save: bool = False, timeout_s: float = 10.0) -> dict:
        """Send the ground-truth calibration to the hub (``POST /api/calibration/load``) once a CONFIG
        told the phones where the hub's HTTP server is. The hub uses it until it restarts or the
        dashboard reverts / loads another calibration; only with ``save`` does it replace the hub's
        ``calibration.json`` (the old file goes to ``calibration_backups/``)."""
        t_end = now_s() + timeout_s
        ph = self.phones[0]
        while ph.http_base is None and now_s() < t_end:
            await asyncio.sleep(0.1)
        if ph.http_base is None or ph._session is None:
            return {"ok": False, "error": "the hub has not configured the phones"}
        body = {"calibration": self.ground_truth().to_json(), "save": bool(save)}
        try:
            async with ph._session.post(ph.http_base + "/api/calibration/load", json=body) as r:
                res = json.loads(await r.text())
        except Exception as e:
            return {"ok": False, "error": str(e)}
        self.gt_installed = bool(res.get("ok"))
        return res

    async def _prepare_operator(self) -> None:
        try:
            await self.operator.prepare_async()
        except Exception:                                  # e.g. no multiprocessing: compute here
            log.exception("board pose process failed; computing in-process")
            self.operator.prepare()

    async def _operator_loop(self) -> None:
        """The operator follows the hub's wizard step (or a fixed step) while phones calibrate."""
        fixed = self.cfg.board_step
        while True:
            t = self.actor_time(now_ns())
            if fixed != "follow":
                self.operator.set_step("idle" if fixed == "none" else fixed, t)
                await asyncio.sleep(0.5)
                continue
            if any(p.state == "calibrate" for p in self.phones):
                st = await self.phones[0].get_json("/api/calibration")
                if isinstance(st, dict) and isinstance(st.get("step"), str):
                    self.operator.set_step(st["step"], self.actor_time(now_ns()))
            else:
                self.operator.set_step("idle", t)
            await asyncio.sleep(0.3)

    async def run(self, duration_s: float | None = None, stop_event: asyncio.Event | None = None) -> None:
        await self.start()
        try:
            if stop_event is not None:
                if duration_s:
                    try:
                        await asyncio.wait_for(stop_event.wait(), duration_s)
                    except TimeoutError:
                        pass
                else:
                    await stop_event.wait()
            else:
                await asyncio.sleep(duration_s if duration_s else 1e9)
        finally:
            await self.stop()

    def stats(self) -> dict:
        now = now_ns()
        return {ph.device_id: {"name": ph.name, "state": ph.state, "frames_sent": ph.frames_sent,
                               "frames_skipped": ph.frames_skipped, "dropped_net": ph.dropped_net, "pings": ph.pings,
                               "uploads_ok": ph.uploads_ok, "uploads_failed": ph.uploads_failed,
                               "uploads_dropped": ph.uploads_dropped, "slot_uploads": ph.slot_uploads,
                               "offset_ms": ph.true_offset_ns(now) / 1e6,
                               "drift_ppm": ph.drift * 1e6} for ph in self.phones}

