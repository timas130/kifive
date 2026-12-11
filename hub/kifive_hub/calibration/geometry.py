"""Rigid-transform and projection helpers shared by the calibration solvers.

Notation: ``T_a_b`` is a 4x4 homogeneous transform taking points from frame ``b`` to frame ``a``
(``X_a = R X_b + t``). A camera extrinsic in OpenCV convention is ``T_cam_ref``. Rotation vectors
are Rodrigues vectors (axis * angle, radians).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = [
    "to_T",
    "from_T",
    "inv_T",
    "make_T",
    "rotvec_to_matrix",
    "matrix_to_rotvec",
    "rot_angle_deg",
    "rotate",
    "project",
    "robust_mean_T",
    "project_to_so3",
]


def rotvec_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Rodrigues vector ``(3,)`` -> rotation matrix ``(3, 3)``."""
    return Rotation.from_rotvec(np.asarray(rvec, dtype=np.float64).reshape(3)).as_matrix()


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix ``(3, 3)`` -> Rodrigues vector ``(3,)``."""
    return Rotation.from_matrix(project_to_so3(R)).as_rotvec()


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation matrix (Frobenius norm) to a 3x3 matrix, via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64).reshape(3, 3))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 transform from ``R (3, 3)`` and ``t (3,)``."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """4x4 transform from a Rodrigues vector and a translation."""
    return make_T(rotvec_to_matrix(rvec), tvec)


def from_T(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4x4 transform -> ``(rvec (3,), t (3,))``."""
    T = np.asarray(T, dtype=np.float64)
    return matrix_to_rotvec(T[:3, :3]), T[:3, 3].copy()


def inv_T(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform."""
    T = np.asarray(T, dtype=np.float64)
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle (degrees) of the relative rotation ``Ra^T Rb``."""
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rotate(points: np.ndarray, rvecs: np.ndarray) -> np.ndarray:
    """Rotate ``points (N, 3)`` by per-row Rodrigues vectors ``rvecs (N, 3)`` (vectorised Rodrigues formula)."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(points * k, axis=1)[:, None]
    return cos * points + sin * np.cross(k, points) + dot * (1.0 - cos) * k


def project(Xc: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """OpenCV pinhole + ``(k1, k2, p1, p2, k3)`` projection of camera-frame points.

    ``Xc (N, 3)``; ``K (N, 3, 3)`` per point (or ``(3, 3)``); ``D (N, 5)`` per point (or ``(5,)``).
    Matches ``cv2.projectPoints`` to ~1e-13 px (verified in the research notes).
    """
    Xc = np.asarray(Xc, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    if K.ndim == 2:
        K = np.broadcast_to(K, (Xc.shape[0], 3, 3))
    if D.ndim == 1:
        D = np.broadcast_to(D[:5], (Xc.shape[0], 5))
    x = Xc[:, 0] / Xc[:, 2]
    y = Xc[:, 1] / Xc[:, 2]
    k1, k2, p1, p2, k3 = D[:, 0], D[:, 1], D[:, 2], D[:, 3], D[:, 4]
    r2 = x * x + y * y
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([K[:, 0, 0] * xd + K[:, 0, 1] * yd + K[:, 0, 2], K[:, 1, 1] * yd + K[:, 1, 2]], axis=1)


def robust_mean_T(Ts: Sequence[np.ndarray], rot_thresh_deg: float = 2.0, trans_thresh: float = 0.05,
                  iters: int = 3, weights: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Robust average of rigid transforms -> ``(T_mean, inlier_mask)``.

    Start: rotation medoid (smallest summed geodesic distance to the others) and the component-wise
    median translation. Then ``iters`` times: inliers are the samples with
    ``angle < max(rot_thresh_deg, 3 * 1.4826 * MAD)`` and ``|dt| < max(trans_thresh, 3 * 1.4826 * MAD)``;
    the estimate is recomputed as the chordal L2 mean (``Rotation.mean``) and mean translation of the
    inliers (optionally weighted).
    """
    Ts = np.asarray(Ts, dtype=np.float64).reshape(-1, 4, 4)
    n = Ts.shape[0]
    if n == 0:
        raise ValueError("robust_mean_T needs at least one transform")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64).reshape(n)
    R = Rotation.from_matrix(Ts[:, :3, :3])
    t = Ts[:, :3, 3]
    if n == 1:
        return Ts[0].copy(), np.ones(1, dtype=bool)
    q = R.as_quat()
    d = 2.0 * np.arccos(np.clip(np.abs(q @ q.T), -1.0, 1.0))
    Rm = R[int(np.argmin(d.sum(axis=1)))]
    tm = np.median(t, axis=0)
    inl = np.ones(n, dtype=bool)
    for _ in range(max(1, iters)):
        ang = np.degrees((Rm.inv() * R).magnitude())
        dt = np.linalg.norm(t - tm, axis=1)
        ra = max(rot_thresh_deg, 3.0 * 1.4826 * float(np.median(ang)))
        rt = max(trans_thresh, 3.0 * 1.4826 * float(np.median(dt)))
        inl = (ang < ra) & (dt < rt)
        if not inl.any():
            inl[:] = True
        Rm = R[inl].mean(weights=w[inl])
        tm = np.average(t[inl], axis=0, weights=w[inl])
    return make_T(Rm.as_matrix(), tm), inl
