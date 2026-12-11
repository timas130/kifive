"""Synthetic cameras, actors and poses shared by the fusion tests."""

from __future__ import annotations

import math
import os

import numpy as np

from kifive_hub import quat as Q
from kifive_hub import skeleton as S
from kifive_hub.calibration.store import BoardConfig, Calibration, CameraCalib
from kifive_hub.layouts import Layout

B = S.BONE_INDEX

#: Scale of the tests' wall-clock budgets (engine step time, end-to-end latency): 1 on the
#: development machine, 2 on shared CI runners (other CPUs, Windows / macOS builds of Python, noisy
#: neighbours; GitHub Actions sets CI), or ``KIFIVE_PERF_SCALE``.
PERF_SCALE = float(os.environ.get("KIFIVE_PERF_SCALE") or (2.0 if os.environ.get("CI") else 1.0))


def look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV world->camera ``R, t`` for a camera at ``center`` looking at ``target`` (Z-up world)."""
    z = target - center
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack((x, y, z))
    return R, -R @ center


def make_cameras(n: int = 3, radius: float = 3.0, start_deg: float = -90.0, step_deg: float = 120.0,
                 seed: int = 0, distort: bool = True) -> list[CameraCalib]:
    """Phone-like cameras (1280x720, f ~ 1000 px, mild distortion) on a circle around the origin."""
    rng = np.random.default_rng(seed)
    cams = []
    for i in range(n):
        a = math.radians(start_deg + step_deg * i)
        c = np.array([radius * math.cos(a), radius * math.sin(a), 1.25 + 0.15 * rng.uniform(-1, 1)])
        R, t = look_at(c, np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.05, 3))
        f = 1000.0 + rng.uniform(-40, 40)
        K = np.array([[f, 0, 640 + rng.uniform(-6, 6)], [0, f * (1 + rng.uniform(-0.002, 0.002)), 360 + rng.uniform(-6, 6)], [0, 0, 1]])
        dist = np.array([0.09, -0.18, 0.0006, -0.0004, 0.07]) if distort else np.zeros(5)
        if distort:
            dist = dist * (1 + rng.uniform(-0.2, 0.2, 5))
        cams.append(CameraCalib(device_id=f"{0xA0 + i:016x}", name=f"Cam {i}", image_size=(1280, 720),
                                K=K, dist=dist, R=R, t=t))
    return cams


def make_calibration(cams: list[CameraCalib]) -> Calibration:
    return Calibration(cameras=cams, board=BoardConfig(), world={"method": "board_floor", "floor_z": 0.0},
                       created="2026-12-11T00:00:00Z")


def project(cams: list[CameraCalib], X: np.ndarray, noise_px: float = 0.0, conf: float = 0.9,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """``(C, K, 3)`` pixel keypoints (x, y, conf) of world points ``X (K, 3)``."""
    rng = rng or np.random.default_rng(0)
    out = np.zeros((len(cams), len(X), 3))
    for c, cam in enumerate(cams):
        uv = cam.project(X)
        if noise_px:
            uv = uv + rng.normal(0, noise_px, uv.shape)
        out[c, :, :2] = uv
        out[c, :, 2] = np.where(np.isfinite(uv).all(axis=1), conf, 0.0)
    return np.nan_to_num(out)


# --------------------------------------------------------------------------------------------
# poses
# --------------------------------------------------------------------------------------------

def _rot(axis, deg):
    return Q.from_axis_angle(np.asarray(axis, dtype=float), math.radians(deg))


def _finger_axes(bone: str):
    """(d0, e3, a) clamp frame of a finger / thumb bone (rest)."""
    b = B[bone]
    side = bone[-1]
    name = bone[:-2]
    finger, k = name.rsplit("_", 1)
    k = int(k)
    child = S.REST_POS_W[B[f"{finger}_0{k + 1}_{side}"]] if k < 3 else S.REST_TIPS_W[f"{finger}_tip_{side}"]
    d0 = child - S.REST_POS_W[b]
    d0 /= np.linalg.norm(d0)
    n0 = np.array([0.0, 0.0, -1.0])
    e3 = n0 - np.dot(n0, d0) * d0
    e3 /= np.linalg.norm(e3)
    a = np.cross(d0, e3)
    return d0, e3, a / np.linalg.norm(a)


def random_locals(rng: np.random.Generator, amount: float = 1.0, spine_twist: bool = True) -> np.ndarray:
    """Plausible local rotations consistent with the solver's observability model:
    twist-only spine, slerp neck, hinge elbows / knees with forearm / shank twist, wrists and
    ankles without twist, fingers flexion+abduction, phalanges hinges."""
    L = Q.identity(64)
    u = lambda lo, hi: rng.uniform(lo, hi) * amount  # noqa: E731
    L[B["pelvis"]] = Q.mul(_rot([0, 0, 1], rng.uniform(-180, 180)),
                           Q.mul(_rot([1, 0, 0], u(-15, 25)), _rot([0, 1, 0], u(-15, 15))))
    psi = u(-35, 35) if spine_twist else 0.0
    for k in range(1, 6):
        L[B[f"spine_0{k}"]] = _rot([0, 0, 1], psi / 5)
    H = Q.mul(_rot([0, 0, 1], u(-40, 40)), Q.mul(_rot([1, 0, 0], u(-25, 25)), _rot([0, 1, 0], u(-20, 20))))
    h3 = Q.from_rotvec(Q.to_rotvec(H) / 3.0)
    for n in ("neck_01", "neck_02", "head"):
        L[B[n]] = h3
    for s, sx in (("l", 1.0), ("r", -1.0)):
        # upper arm: arbitrary swing + twist
        L[B[f"upperarm_{s}"]] = Q.mul(_rot(rng.normal(size=3), u(10, 70)), _rot([sx, 0, 0], u(-50, 50)))
        hinge = np.cross([sx, 0, 0], [0, -1, 0])
        L[B[f"lowerarm_{s}"]] = Q.mul(_rot(hinge, rng.uniform(20, 130)), _rot([sx, 0, 0], u(-70, 70)))
        flex_axis = np.cross([sx, 0, 0], [0, 0, -1])
        L[B[f"hand_{s}"]] = Q.mul(_rot([0, 0, 1], u(-20, 20)), _rot(flex_axis, u(-50, 50)))
        for f in ("index", "middle", "ring", "pinky"):
            d0, e3, a = _finger_axes(f"{f}_01_{s}")
            L[B[f"{f}_01_{s}"]] = Q.mul(_rot(e3, u(-20, 20)), _rot(a, rng.uniform(-20, 90)))
            for k in (2, 3):
                d0, e3, a = _finger_axes(f"{f}_0{k}_{s}")
                L[B[f"{f}_0{k}_{s}"]] = _rot(a, rng.uniform(0, 100))
        for k in (1, 2, 3):
            d0, e3, a = _finger_axes(f"thumb_0{k}_{s}")
            L[B[f"thumb_0{k}_{s}"]] = Q.mul(_rot(e3, rng.uniform(-40, 40)), _rot(a, rng.uniform(-40, 40)))
        # leg
        L[B[f"thigh_{s}"]] = Q.mul(_rot(rng.normal(size=3), u(5, 50)), _rot([0, 0, -1], u(-30, 30)))
        L[B[f"calf_{s}"]] = Q.mul(_rot([1, 0, 0], rng.uniform(20, 110)), _rot([0, 0, -1], u(-25, 25)))
        L[B[f"foot_{s}"]] = Q.mul(_rot([1, 0, 0], u(-30, 30)), _rot([0, -1, 0], u(-15, 15)))
    return Q.normalize(L)


def pose_from_locals(L: np.ndarray, pelvis_pos=(0.0, 0.0, 0.95), offsets: np.ndarray | None = None):
    off = S.rest_local_offsets() if offsets is None else np.array(offsets)
    off[B["pelvis"]] = pelvis_pos
    return S.fk(L, off)


def keypoints(layout: Layout, gr: np.ndarray, gp: np.ndarray) -> np.ndarray:
    return S.keypoints_from_pose(gr, gp, layout)


class Actor:
    """A smoothly moving synthetic actor (pose is a function of time in seconds)."""

    def __init__(self, layout: Layout, seed: int = 1, speed: float = 1.0, scale: float = 1.0) -> None:
        self.layout = layout
        rng = np.random.default_rng(seed)
        self.base = random_locals(rng, amount=0.5)
        self.base[B["pelvis"]] = _rot([0, 0, 1], 20.0)
        self.phase = rng.uniform(0, 2 * np.pi, 16)
        self.speed = speed
        self.scale = scale

    def locals(self, t: float) -> np.ndarray:
        L = self.base.copy()
        w = 2 * np.pi * 0.5 * self.speed
        ph = self.phase
        L[B["pelvis"]] = _rot([0, 0, 1], 20.0 + 25.0 * math.sin(w * 0.5 * t + ph[0]))
        for s, sx, k in (("l", 1.0, 1), ("r", -1.0, 2)):
            L[B[f"upperarm_{s}"]] = Q.mul(_rot([0, 1, 0], sx * (35.0 * math.sin(w * t + ph[k]))),
                                          _rot([1, 0, 0], 30.0 + 20.0 * math.sin(w * t + ph[k + 2])))
            hinge = np.cross([sx, 0, 0], [0, -1, 0])
            L[B[f"lowerarm_{s}"]] = Q.mul(_rot(hinge, 60.0 + 30.0 * math.sin(w * t + ph[k + 4])),
                                          _rot([sx, 0, 0], 30.0 * math.sin(w * t + ph[k + 6])))
            L[B[f"thigh_{s}"]] = _rot([1, 0, 0], -15.0 * math.sin(w * t + ph[k + 8]))
            L[B[f"calf_{s}"]] = _rot([1, 0, 0], 20.0 + 15.0 * math.sin(w * t + ph[k + 10]))
            for f in ("index", "middle", "ring", "pinky"):
                for kk in (1, 2, 3):
                    d0, e3, a = _finger_axes(f"{f}_0{kk}_{s}")
                    L[B[f"{f}_0{kk}_{s}"]] = _rot(a, 35.0 + 30.0 * math.sin(w * t + ph[12]))
        L[B["head"]] = Q.mul(_rot([0, 0, 1], 20.0 * math.sin(w * 0.7 * t + ph[13])), self.base[B["head"]])
        return Q.normalize(L)

    def pelvis_pos(self, t: float) -> np.ndarray:
        w = 2 * np.pi * 0.1 * self.speed
        return np.array([0.3 * math.sin(w * t), 0.3 * math.cos(w * t) - 0.3, 1.05 * self.scale])

    def pose(self, t: float):
        off = S.rest_local_offsets() * self.scale
        return pose_from_locals(self.locals(t), self.pelvis_pos(t), off)

    def keypoints(self, t: float) -> np.ndarray:
        gr, gp = self.pose(t)
        return S.keypoints_from_pose(gr, gp, self.layout, marker_scale=self.scale)
