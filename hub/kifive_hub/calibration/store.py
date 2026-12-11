"""Calibration data types and the ``calibration.json`` file format (SPEC section 9).

Conventions (SPEC 2.1): ``x_C = R @ x_W + t`` (OpenCV), world is right-handed Z-up metres, pixel
coordinates have the centre of the top-left pixel at (0, 0) in the raw sensor orientation.
Distortion uses OpenCV's 5-parameter model ``(k1, k2, p1, p2, k3)``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cvcompat import undistort_points

__all__ = ["CameraCalib", "BoardConfig", "Calibration", "distort_normalized", "CALIBRATION_VERSION"]

CALIBRATION_VERSION = 1

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-12)


def distort_normalized(xn: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Apply OpenCV's radial-tangential model to normalised coordinates ``(..., 2)``."""
    k1, k2, p1, p2, k3 = (float(v) for v in np.asarray(dist, dtype=np.float64).reshape(-1)[:5])
    x = xn[..., 0]
    y = xn[..., 1]
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy2 = 2.0 * x * y
    xd = x * radial + p1 * xy2 + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + p2 * xy2
    return np.stack((xd, yd), axis=-1)


def _as_dist5(dist: Any) -> np.ndarray:
    d = np.zeros(5, dtype=np.float64)
    if dist is not None:
        v = np.asarray(dist, dtype=np.float64).reshape(-1)
        d[: min(5, v.size)] = v[:5]
    return d


@dataclass
class CameraCalib:
    """Intrinsics + extrinsics of one phone camera."""

    device_id: str
    name: str
    image_size: tuple[int, int]          # (w, h)
    K: np.ndarray                        # (3, 3)
    dist: np.ndarray                     # (5,)  k1 k2 p1 p2 k3
    R: np.ndarray                        # (3, 3) world -> camera
    t: np.ndarray                        # (3,)   world -> camera, metres
    intrinsics_rms_px: float = 0.0
    extrinsics_rms_px: float = 0.0

    def __post_init__(self) -> None:
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.dist = _as_dist5(self.dist)
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        self.intrinsics_rms_px = float(self.intrinsics_rms_px)
        self.extrinsics_rms_px = float(self.extrinsics_rms_px)

    # ---------------------------------------------------------------- geometry
    @property
    def P(self) -> np.ndarray:
        """``[R | t]`` (3, 4): projection to normalised (undistorted) coordinates."""
        return np.hstack((self.R, self.t[:, None]))

    @property
    def center_w(self) -> np.ndarray:
        """Camera centre in world coordinates (``-R^T t``)."""
        return -self.R.T @ self.t

    @property
    def diagonal_px(self) -> float:
        return float(np.hypot(*self.image_size))

    def to_camera(self, X_w: np.ndarray) -> np.ndarray:
        """World points ``(N, 3)`` -> camera frame ``(N, 3)``."""
        X_w = np.asarray(X_w, dtype=np.float64)
        return X_w @ self.R.T + self.t

    def project(self, X_w: np.ndarray) -> np.ndarray:
        """World points ``(N, 3)`` -> distorted pixel coordinates ``(N, 2)``.

        Points at or behind the camera plane (``z_C <= 0``) give NaN.
        """
        Xc = self.to_camera(X_w)
        z = Xc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = Xc[..., :2] / z[..., None]
        xd = distort_normalized(xn, self.dist)
        K = self.K
        u = K[0, 0] * xd[..., 0] + K[0, 1] * xd[..., 1] + K[0, 2]
        v = K[1, 1] * xd[..., 1] + K[1, 2]
        uv = np.stack((u, v), axis=-1)
        uv[z <= 0.0] = np.nan
        return uv

    def undistort_norm(self, uv: np.ndarray) -> np.ndarray:
        """Distorted pixel coordinates ``(N, 2)`` -> normalised undistorted ``(N, 2)``."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        if uv.shape[0] == 0:
            return np.zeros((0, 2))
        # cvcompat: 4.x has no ``criteria`` keyword on undistortPoints (it is undistortPointsIter).
        return undistort_points(uv, self.K, self.dist, _UNDISTORT_CRITERIA)

    def matches_image_size(self, w: int, h: int) -> bool:
        return (int(w), int(h)) == tuple(self.image_size)

    # ---------------------------------------------------------------- json
    def to_json(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "intrinsics_rms_px": float(self.intrinsics_rms_px),
            "extrinsics_rms_px": float(self.extrinsics_rms_px),
        }

    @classmethod
    def from_json(cls, d: dict) -> "CameraCalib":
        try:
            cam = cls(
                device_id=str(d["device_id"]).lower(),
                name=str(d.get("name", d["device_id"])),
                image_size=tuple(d["image_size"]),
                K=d["K"],
                dist=d.get("dist", [0, 0, 0, 0, 0]),
                R=d["R"],
                t=d["t"],
                intrinsics_rms_px=float(d.get("intrinsics_rms_px", 0.0) or 0.0),
                extrinsics_rms_px=float(d.get("extrinsics_rms_px", 0.0) or 0.0),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"invalid camera entry in calibration: {e}") from e
        if not np.all(np.isfinite(cam.K)) or cam.K[0, 0] <= 0 or cam.K[1, 1] <= 0:
            raise ValueError(f"camera {cam.device_id}: invalid K")
        if abs(np.linalg.det(cam.R) - 1.0) > 1e-3 or not np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-3):
            raise ValueError(f"camera {cam.device_id}: R is not a rotation")
        return cam


@dataclass
class BoardConfig:
    """ChArUco board (SPEC 9). Default: 7 x 5 squares, 110 mm squares, 82 mm markers, DICT_4X4_50."""

    cols: int = 7
    rows: int = 5
    square_m: float = 0.110
    marker_m: float = 0.082
    dictionary: str = "DICT_4X4_50"

    def to_json(self) -> dict:
        return {"cols": int(self.cols), "rows": int(self.rows), "square_m": float(self.square_m),
                "marker_m": float(self.marker_m), "dictionary": str(self.dictionary)}

    @classmethod
    def from_json(cls, d: dict | None) -> "BoardConfig":
        d = d or {}
        b = cls()
        return cls(
            cols=int(d.get("cols", b.cols)),
            rows=int(d.get("rows", b.rows)),
            square_m=float(d.get("square_m", b.square_m)),
            marker_m=float(d.get("marker_m", b.marker_m)),
            dictionary=str(d.get("dictionary", b.dictionary)),
        )


def _default_world() -> dict:
    return {"method": "camera0", "floor_z": 0.0}


@dataclass
class Calibration:
    """All cameras of one setup + board + world-frame definition (``calibration.json``)."""

    cameras: list[CameraCalib]
    board: BoardConfig = field(default_factory=BoardConfig)
    world: dict = field(default_factory=_default_world)
    created: str = ""

    def by_device(self, device_id: str) -> CameraCalib | None:
        did = str(device_id).lower()
        for c in self.cameras:
            if c.device_id == did:
                return c
        return None

    @property
    def floor_z(self) -> float:
        try:
            return float(self.world.get("floor_z", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @property
    def device_ids(self) -> list[str]:
        return [c.device_id for c in self.cameras]

    def to_json(self) -> dict:
        created = self.created or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "version": CALIBRATION_VERSION,
            "created": created,
            "board": self.board.to_json(),
            "cameras": [c.to_json() for c in self.cameras],
            "world": dict(self.world),
        }

    @classmethod
    def from_json(cls, d: dict) -> "Calibration":
        if not isinstance(d, dict):
            raise ValueError("calibration must be a JSON object")
        version = int(d.get("version", 1))
        if version > CALIBRATION_VERSION:
            raise ValueError(f"calibration version {version} is newer than supported ({CALIBRATION_VERSION})")
        cams = [CameraCalib.from_json(c) for c in d.get("cameras", [])]
        ids = [c.device_id for c in cams]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate device_id in calibration")
        world = d.get("world") or _default_world()
        world = dict(world)
        world.setdefault("floor_z", 0.0)
        return cls(cameras=cams, board=BoardConfig.from_json(d.get("board")), world=world,
                   created=str(d.get("created", "")))

    @staticmethod
    def load(path: str | os.PathLike) -> "Calibration":
        with open(path, "r", encoding="utf-8") as f:
            return Calibration.from_json(json.load(f))

    def save(self, path: str | os.PathLike) -> None:
        """Write atomically (temp file + rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.created:
            self.created = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data = json.dumps(self.to_json(), indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
