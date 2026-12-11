"""Synthetic camera views of a ChArUco board (tests and the simulator).

``render_board_view`` renders what a camera with intrinsics ``K``, distortion ``dist`` sees of a
board at pose ``T_cam_board`` (``X_cam = R X_board + t``) as a ``uint8`` grayscale image:

1. every output pixel (on a ``supersample`` x finer grid) is undistorted to a normalised ray with
   OpenCV's iterative solver (cached per camera), so lens distortion is exact;
2. the ray is intersected with the board plane through the plane homography
   ``[x_b, y_b, 1] ~ [r1 r2 t]^-1 [x_n, y_n, 1]``;
3. the board texture (``generateImage`` bitmap with a white paper margin, resolution chosen from
   the closest board point so it is never magnified much) is sampled bilinearly with
   ``cv2.remap``, composited over a smooth random background, then averaged down
   (``INTER_AREA``) to the output size;
4. optional Gaussian blur (optics / motion) and Gaussian noise.

Pixel conventions match OpenCV everywhere (pixel centres at integer coordinates), so corners
detected in a rendered image agree with ``cv2.projectPoints`` of the board corners to well below
0.1 px. The module also has helpers to build synthetic rigs and board trajectories.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .board import board_image
from .cvcompat import undistort_points
from .detect import board_object_points
from .geometry import inv_T, make_T, project
from .store import BoardConfig, CameraCalib

__all__ = [
    "render_board_view",
    "board_corners_px",
    "board_view_quality",
    "look_at",
    "make_rig",
    "board_pose_facing",
    "floor_board_pose",
    "intrinsics_board_poses",
    "room_board_poses",
    "ViewQuality",
    "SyntheticFrame",
    "synthetic_calibration_capture",
    "camera_from_world",
    "world_from_camera",
]

_CACHE_LOCK = threading.Lock()
_RAY_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_TEX_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_RAY_CACHE_MAX = 8
_TEX_CACHE_MAX = 16


def _rays(K: np.ndarray, dist: np.ndarray, size: tuple[int, int], ss: int) -> np.ndarray:
    """Normalised undistorted coordinates ``(H*ss, W*ss, 2)`` float32 of the supersampled pixel grid."""
    w, h = size
    key = (np.asarray(K, np.float64).tobytes(), np.asarray(dist, np.float64).tobytes(), int(w), int(h), int(ss))
    with _CACHE_LOCK:
        hit = _RAY_CACHE.get(key)
        if hit is not None:
            _RAY_CACHE.move_to_end(key)
            return hit
    # Sub-sample centres of output pixel u: u - 0.5 + (k + 0.5) / ss, k = 0..ss-1.
    us = (np.arange(w * ss) + 0.5) / ss - 0.5
    vs = (np.arange(h * ss) + 0.5) / ss - 0.5
    uu, vv = np.meshgrid(us, vs)
    pts = np.stack([uu.ravel(), vv.ravel()], axis=1)
    if np.any(np.asarray(dist) != 0):
        xn = undistort_points(pts, K, dist)
    else:
        Ki = np.linalg.inv(np.asarray(K, np.float64))
        xn = pts @ Ki[:2, :2].T + Ki[:2, 2]
    rays = np.ascontiguousarray(xn.reshape(h * ss, w * ss, 2), dtype=np.float32)
    with _CACHE_LOCK:
        _RAY_CACHE[key] = rays
        while len(_RAY_CACHE) > _RAY_CACHE_MAX:
            _RAY_CACHE.popitem(last=False)
    return rays


def _texture(cfg: BoardConfig, px_per_square: int, margin_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Board texture in [0, 1] (float32, with white paper margin) and a same-size array of ones
    (remapped to get the anti-aliased paper coverage)."""
    key = (cfg.cols, cfg.rows, cfg.square_m, cfg.marker_m, cfg.dictionary, int(px_per_square), int(margin_px))
    with _CACHE_LOCK:
        hit = _TEX_CACHE.get(key)
        if hit is not None:
            _TEX_CACHE.move_to_end(key)
            return hit
    tex = board_image(cfg, px_per_square, margin_px).astype(np.float32) / np.float32(255.0)
    entry = (tex, np.ones_like(tex))
    with _CACHE_LOCK:
        _TEX_CACHE[key] = entry
        while len(_TEX_CACHE) > _TEX_CACHE_MAX:
            _TEX_CACHE.popitem(last=False)
    return entry


def _background(size: tuple[int, int], rng: np.random.Generator, ss: int = 1) -> np.ndarray:
    """Smooth random clutter in [0.2, 0.8] (float32, (h*ss, w*ss)); generated at (w, h) and upsampled."""
    w, h = size
    out = np.zeros((h, w), np.float32)
    for cells, amp in ((4, 0.25), (12, 0.12), (40, 0.05)):
        small = rng.uniform(-1.0, 1.0, (max(2, h * cells // max(w, h)), cells)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    out += np.linspace(-1, 1, w, dtype=np.float32)[None, :] * np.float32(rng.uniform(-0.1, 0.1)) + np.float32(0.5)
    np.clip(out, 0.2, 0.8, out=out)
    if ss > 1:
        out = cv2.resize(out, (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    return out


def render_board_view(cfg: BoardConfig, K: np.ndarray, dist: np.ndarray | None, image_size: tuple[int, int],
                      R: np.ndarray, t: np.ndarray, *, blur_sigma: float = 0.6, noise_sigma: float = 2.0,
                      rng: np.random.Generator | None = None, supersample: int = 2,
                      background: np.ndarray | float | None = None, black: float = 25.0, white: float = 225.0,
                      margin_squares: float = 0.5) -> np.ndarray:
    """Render the board seen by a camera. ``R, t``: board -> camera (``X_c = R X_b + t``).

    ``background``: ``None`` = smooth random clutter, a float in [0, 1] = uniform level, or an
    ``(h, w)`` float array in [0, 1]. Intensities: board black/white levels in 0..255.
    Returns ``uint8 (h, w)``.
    """
    rng = rng or np.random.default_rng()
    w, h = int(image_size[0]), int(image_size[1])
    ss = max(1, int(supersample))
    K = np.asarray(K, np.float64).reshape(3, 3)
    dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64).reshape(-1)
    R = np.asarray(R, np.float64).reshape(3, 3)
    t = np.asarray(t, np.float64).reshape(3)
    rays = _rays(K, dist, (w, h), ss)

    # Texture resolution: enough texels per (supersampled) output pixel at the closest board point.
    bw, bh = cfg.cols * cfg.square_m, cfg.rows * cfg.square_m
    m = margin_squares * cfg.square_m
    outline = np.array([[-m, -m, 0], [bw + m, -m, 0], [bw + m, bh + m, 0], [-m, bh + m, 0]])
    z = (outline @ R.T + t)[:, 2]
    zmin = max(float(z.min()), 0.05)
    f = float(max(K[0, 0], K[1, 1]))
    px_sq = int(np.clip(math.ceil(1.5 * ss * f * cfg.square_m / zmin), 16, 400))
    margin_px = int(round(margin_squares * px_sq))
    tex, ones = _texture(cfg, px_sq, margin_px)
    ppm = px_sq / cfg.square_m

    # Ray -> board plane: H_n = [r1 r2 t] maps (x_b, y_b, 1) to homogeneous normalised coordinates,
    # so H_n^-1 (x_n, y_n, 1) = (x_b, y_b, 1) / z_c. Texture pixel-centre coordinates of a board
    # point: texel i covers [i, i + 1) in edge coordinates, hence the -0.5.
    Hn = np.column_stack([R[:, 0], R[:, 1], t])
    Hi = np.linalg.inv(Hn)
    A = np.array([[ppm, 0.0, margin_px - 0.5], [0.0, ppm, margin_px - 0.5], [0.0, 0.0, 1.0]])
    maps = cv2.perspectiveTransform(rays.reshape(-1, 1, 2), A @ Hi).reshape(rays.shape)
    # The third homogeneous coordinate is 1 / depth: the plane point is in front iff it is > 0.
    W = Hi[2, 0] * rays[..., 0] + Hi[2, 1] * rays[..., 1] + np.float32(Hi[2, 2])
    maps[W <= 1e-9] = -1e6
    printed_face_visible = float((-R.T @ t)[2]) < 0.0          # camera on the -Z (printed) side of the board
    alpha = cv2.remap(ones, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    if printed_face_visible:
        val = cv2.remap(tex, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
        board = black / 255.0 + (white - black) / 255.0 * val
    else:
        board = np.full(alpha.shape, 0.45, np.float32)        # back of the mounting panel

    if background is None:
        bg = _background((w, h), rng, ss)
    elif np.isscalar(background):
        bg = np.full((h * ss, w * ss), float(background), np.float32)
    else:
        bg = cv2.resize(np.asarray(background, np.float32), (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    img = board - bg                       # alpha-composite in place: bg + alpha * (board - bg)
    img *= alpha
    img += bg
    if ss > 1:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = img * 255.0
    if blur_sigma and blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), float(blur_sigma))
    if noise_sigma and noise_sigma > 0:
        img = img + rng.normal(0.0, float(noise_sigma), img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def board_corners_px(cfg: BoardConfig, K: np.ndarray, dist: np.ndarray, R: np.ndarray, t: np.ndarray,
                     image_size: tuple[int, int] | None = None, margin_px: float = 0.0
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth ChArUco corners: ``(ids, uv (N, 2), obj (N, 3))`` of corners in front of the camera
    (and inside the image shrunk by ``margin_px`` when ``image_size`` is given)."""
    obj = board_object_points(cfg)
    Xc = obj @ np.asarray(R).T + np.asarray(t).reshape(3)
    ok = Xc[:, 2] > 1e-6
    uv = np.full((obj.shape[0], 2), np.nan)
    if ok.any():
        uv[ok] = project(Xc[ok], np.asarray(K, np.float64), np.asarray(dist, np.float64).reshape(-1)[:5])
    if image_size is not None:
        w, h = image_size
        ok &= (uv[:, 0] >= margin_px) & (uv[:, 0] <= w - 1 - margin_px) & (uv[:, 1] >= margin_px) & (uv[:, 1] <= h - 1 - margin_px)
    ids = np.nonzero(ok)[0].astype(np.int32)
    return ids, uv[ok], obj[ok]


@dataclass
class ViewQuality:
    visible_fraction: float      # fraction of ChArUco corners inside the image (with margin)
    min_px_per_square: float     # smallest projected square edge (px) along either board axis
    angle_deg: float             # angle between the board's printed-face normal and the direction to the camera
    printed_side: bool           # camera sees the printed face
    depth_m: float               # distance of the board centre along the optical axis


def board_view_quality(cfg: BoardConfig, cam: CameraCalib, T_cam_board: np.ndarray, margin_px: float = 8.0) -> ViewQuality:
    """How well a camera sees a board pose (used to pick plausible synthetic views)."""
    R, t = T_cam_board[:3, :3], T_cam_board[:3, 3]
    n_total = (cfg.cols - 1) * (cfg.rows - 1)
    ids, _uv, _ = board_corners_px(cfg, cam.K, cam.dist, R, t, cam.image_size, margin_px)
    centre_b = np.array([cfg.cols * cfg.square_m / 2, cfg.rows * cfg.square_m / 2, 0.0])
    centre_c = R @ centre_b + t
    to_cam = -centre_c / max(np.linalg.norm(centre_c), 1e-9)
    normal_c = -R[:, 2]                                           # printed face normal (board -Z) in camera frame
    cosang = float(np.clip(normal_c @ to_cam, -1.0, 1.0))
    # Square size: project small steps along board X and Y at every corner.
    obj = board_object_points(cfg)
    s = cfg.square_m
    sizes = []
    for d in (np.array([s, 0, 0]), np.array([0, s, 0])):
        a = obj @ R.T + t
        b = (obj + d) @ R.T + t
        good = (a[:, 2] > 1e-6) & (b[:, 2] > 1e-6)
        if good.any():
            pa = project(a[good], cam.K, cam.dist)
            pb = project(b[good], cam.K, cam.dist)
            sizes.append(float(np.min(np.linalg.norm(pb - pa, axis=1))))
    return ViewQuality(visible_fraction=len(ids) / n_total, min_px_per_square=min(sizes) if sizes else 0.0,
                       angle_deg=float(np.degrees(np.arccos(cosang))), printed_side=cosang > 0,
                       depth_m=float(centre_c[2]))


# --------------------------------------------------------------------------------- rigs & trajectories
def look_at(center: np.ndarray, target: np.ndarray, up: Sequence[float] = (0.0, 0.0, 1.0),
            roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV world->camera ``(R, t)`` of a camera at ``center`` looking at ``target`` (Z-up world)."""
    up = np.asarray(up, np.float64)
    center = np.asarray(center, np.float64)
    zc = np.asarray(target, np.float64) - center
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, up)
    if np.linalg.norm(xc) < 1e-9:
        xc = np.cross(zc, np.array([0.0, 1.0, 0.0]))
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    if roll_deg:
        a = math.radians(roll_deg)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        R = Rz @ R
    return R, -R @ center


def make_rig(n: int = 4, radius: float = 3.0, height: float = 2.0, target: Sequence[float] = (0.0, 0.0, 0.9),
             image_size: tuple[int, int] = (1280, 720), seed: int = 0, start_deg: float = -90.0,
             span_deg: float = 360.0, distort: bool = True) -> list[CameraCalib]:
    """Phone-like cameras (f ~ 1000 px at 1280 wide, realistic distortion) on a circle, ground truth."""
    rng = np.random.default_rng(seed)
    w, h = image_size
    cams = []
    step = span_deg / n if span_deg >= 360.0 else span_deg / max(1, n - 1)
    for i in range(n):
        a = math.radians(start_deg + step * i + rng.uniform(-8, 8))
        r = radius * (1 + rng.uniform(-0.08, 0.08))
        c = np.array([r * math.cos(a), r * math.sin(a), height + rng.uniform(-0.15, 0.15)])
        R, t = look_at(c, np.asarray(target, np.float64) + rng.normal(0, 0.1, 3), roll_deg=rng.uniform(-3, 3))
        f = (1000.0 + rng.uniform(-60, 60)) * w / 1280.0
        K = np.array([[f, 0, w / 2 - 0.5 + rng.uniform(-8, 8)], [0, f * (1 + rng.uniform(-0.002, 0.002)),
                                                                     h / 2 - 0.5 + rng.uniform(-8, 8)], [0, 0, 1]])
        dist = (np.array([0.10, -0.22, 0.0008, -0.0005, 0.09]) * (1 + rng.uniform(-0.25, 0.25, 5))) if distort else np.zeros(5)
        cams.append(CameraCalib(device_id=f"{0xC0FFEE00 + i:016x}", name=f"Synthetic {chr(65 + i)}",
                                image_size=(w, h), K=K, dist=dist, R=R, t=t))
    return cams


def board_pose_facing(cfg: BoardConfig, centre_w: np.ndarray, face_dir_w: np.ndarray, spin_deg: float = 0.0
                      ) -> np.ndarray:
    """``T_world_board`` with the board centre at ``centre_w`` and the printed face looking along
    ``face_dir_w`` (board -Z), rotated by ``spin_deg`` about that normal."""
    n = np.asarray(face_dir_w, np.float64)
    n = n / np.linalg.norm(n)
    zb = -n                                                     # board +Z points into the board
    ref = np.array([0.0, 0.0, -1.0]) if abs(zb[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    yb = ref - (ref @ zb) * zb                                  # board +Y (rows, "down" on the print)
    yb /= np.linalg.norm(yb)
    xb = np.cross(yb, zb)
    Rwb = np.column_stack([xb, yb, zb])
    if spin_deg:
        a = math.radians(spin_deg)
        Rs = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        Rwb = Rwb @ Rs
    centre_b = np.array([cfg.cols * cfg.square_m / 2, cfg.rows * cfg.square_m / 2, 0.0])
    return make_T(Rwb, np.asarray(centre_w, np.float64) - Rwb @ centre_b)


def floor_board_pose(origin_w: Sequence[float] = (0.0, 0.0, 0.0), yaw_deg: float = 0.0) -> np.ndarray:
    """``T_world_board`` of a board lying printed side up with its origin at ``origin_w``.

    With ``yaw_deg = 0`` the board frame maps to the kifive floor world exactly (SPEC 9:
    X_w = board X, Z_w = up = board -Z, hence Y_w = board -Y), i.e. ``R_wb = diag(1, -1, -1)``.
    """
    a = math.radians(yaw_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    return make_T(Rz @ np.diag([1.0, -1.0, -1.0]), np.asarray(origin_w, np.float64))


def intrinsics_board_poses(cfg: BoardConfig, cam: CameraCalib, n: int = 30, seed: int = 0,
                           max_tilt_deg: float = 50.0, fill: tuple[float, float] = (0.35, 0.8),
                           min_visible: float = 0.6) -> list[np.ndarray]:
    """Board poses ``T_cam_board`` for an intrinsics session of one camera: the board close to the
    camera at random image positions (covering the corners), random tilts and spins."""
    rng = np.random.default_rng(seed)
    w, h = cam.image_size
    f = float(cam.K[0, 0])
    bw = cfg.cols * cfg.square_m
    poses: list[np.ndarray] = []
    tries = 0
    while len(poses) < n and tries < 200 * n:
        tries += 1
        frac = rng.uniform(*fill)                               # board width / image width
        depth = f * bw / (frac * w)
        u = rng.uniform(0.1, 0.9) * w
        v = rng.uniform(0.1, 0.9) * h
        ray = np.linalg.solve(cam.K, np.array([u, v, 1.0]))
        centre_c = ray / ray[2] * depth
        tilt = math.radians(rng.uniform(0, max_tilt_deg))
        az = rng.uniform(0, 2 * math.pi)
        face = -np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        # board_pose_facing works in any frame: here the "world" is the camera frame.
        T_cb = board_pose_facing(cfg, centre_c, face, spin_deg=rng.uniform(-30, 30) + rng.choice([0.0, 180.0]))
        q = board_view_quality(cfg, cam, T_cb)
        if q.visible_fraction >= min_visible and q.printed_side and q.min_px_per_square >= 25 and q.angle_deg < 60:
            poses.append(T_cb)
    return poses


def room_board_poses(cfg: BoardConfig, cams: Sequence[CameraCalib], n: int = 40, seed: int = 0,
                     volume: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ((-1.0, 1.0), (-1.0, 1.0), (0.5, 1.8)),
                     min_cams: int = 2, max_angle_deg: float = 60.0, min_px_per_square: float = 22.0,
                     min_visible: float = 0.7) -> list[tuple[np.ndarray, list[int]]]:
    """Board poses ``T_world_board`` waved through the capture volume, each seen well by at least
    ``min_cams`` cameras. Returns ``[(T_world_board, [camera indices that see it]), ...]``."""
    rng = np.random.default_rng(seed)
    out: list[tuple[np.ndarray, list[int]]] = []
    centres = np.array([c.center_w for c in cams])
    tries = 0
    while len(out) < n and tries < 500 * n:
        tries += 1
        p = np.array([rng.uniform(*volume[0]), rng.uniform(*volume[1]), rng.uniform(*volume[2])])
        # Face roughly towards the bisector of two random cameras (that is how people wave a board).
        i, j = rng.choice(len(cams), size=2, replace=False)
        d = (centres[i] - p) / np.linalg.norm(centres[i] - p) + (centres[j] - p) / np.linalg.norm(centres[j] - p)
        d = d / np.linalg.norm(d) + rng.normal(0, 0.25, 3)
        T_wb = board_pose_facing(cfg, p, d, spin_deg=rng.uniform(-40, 40))
        seen = []
        for k, cam in enumerate(cams):
            T_cb = make_T(cam.R, cam.t) @ T_wb
            q = board_view_quality(cfg, cam, T_cb)
            if (q.printed_side and q.angle_deg < max_angle_deg and q.visible_fraction >= min_visible
                    and q.min_px_per_square >= min_px_per_square):
                seen.append(k)
        if len(seen) >= min_cams:
            out.append((T_wb, seen))
    return out


def camera_from_world(cam: CameraCalib) -> np.ndarray:
    """``T_cam_world`` of a :class:`CameraCalib`."""
    return make_T(cam.R, cam.t)


def world_from_camera(cam: CameraCalib) -> np.ndarray:
    """``T_world_cam`` of a :class:`CameraCalib`."""
    return inv_T(make_T(cam.R, cam.t))


# --------------------------------------------------------------------------------- full capture
@dataclass
class SyntheticFrame:
    """One rendered calibration upload."""

    step: str                 # "intrinsics" | "extrinsics" | "floor"
    device_id: str
    t_hub_ns: int
    image: np.ndarray         # uint8 grayscale


def synthetic_calibration_capture(cfg: BoardConfig, cams: Sequence[CameraCalib], n_intrinsics: int = 30,
                                  n_room: int = 40, n_floor: int = 2, seed: int = 0,
                                  floor_origin_w: Sequence[float] = (0.0, 0.0, 0.0), floor_yaw_deg: float = 0.0,
                                  sync_jitter_ns: int = 4_000_000, blur_sigma: float = 0.7, noise_sigma: float = 2.0,
                                  workers: int | None = None, t0_ns: int = 1_000_000_000_000) -> list[SyntheticFrame]:
    """Render a complete calibration session for ground-truth cameras ``cams`` (world frame = floor):

    * ``intrinsics``: per camera ``n_intrinsics`` close-up views, one every 250 ms;
    * ``extrinsics``: ``n_room`` board poses in the capture volume, 500 ms apart, each rendered by
      every camera that sees it well, with capture times jittered by up to ``sync_jitter_ns``;
    * ``floor``: the board lying on the floor (``T_world_board`` from :func:`floor_board_pose`),
      ``n_floor`` unsynchronised frames per camera that sees it.

    Rendering runs in a thread pool (``workers``). Frames are returned in time order.
    """
    rng = np.random.default_rng(seed)
    jobs: list[tuple[str, CameraCalib, int, np.ndarray, int]] = []
    t = int(t0_ns)
    for k, cam in enumerate(cams):
        for T_cb in intrinsics_board_poses(cfg, cam, n=n_intrinsics, seed=seed * 1000 + k):
            jobs.append(("intrinsics", cam, t, T_cb, int(rng.integers(1 << 31))))
            t += 250_000_000
    t += 2_000_000_000
    for T_wb, seen in room_board_poses(cfg, cams, n=n_room, seed=seed * 1000 + 999):
        for k in seen:
            jt = int(rng.integers(-sync_jitter_ns, sync_jitter_ns + 1))
            jobs.append(("extrinsics", cams[k], t + jt, make_T(cams[k].R, cams[k].t) @ T_wb, int(rng.integers(1 << 31))))
        t += 500_000_000
    t += 2_000_000_000
    T_floor = floor_board_pose(floor_origin_w, floor_yaw_deg)
    for _ in range(n_floor):
        for cam in cams:
            T_cb = make_T(cam.R, cam.t) @ T_floor
            q = board_view_quality(cfg, cam, T_cb, margin_px=0.0)
            if q.printed_side and q.visible_fraction > 0.3:
                jobs.append(("floor", cam, t + int(rng.integers(0, 250_000_000)), T_cb, int(rng.integers(1 << 31))))
        t += 300_000_000

    def render(job: tuple[str, CameraCalib, int, np.ndarray, int]) -> SyntheticFrame:
        step, cam, tt, T_cb, s = job
        img = render_board_view(cfg, cam.K, cam.dist, cam.image_size, T_cb[:3, :3], T_cb[:3, 3],
                                blur_sigma=blur_sigma, noise_sigma=noise_sigma, rng=np.random.default_rng(s))
        return SyntheticFrame(step, cam.device_id, tt, img)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(render, jobs))
    frames.sort(key=lambda f: (f.t_hub_ns, f.device_id))
    return frames
