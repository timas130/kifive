"""Quaternion helpers (Hamilton product, ``(w, x, y, z)`` order, batch-capable).

Every function accepts arrays whose last axis holds the quaternion (``(..., 4)``) or the vector
(``(..., 3)``) and broadcasts over the leading axes. Rotation matrices are ``(..., 3, 3)`` and act
on column vectors (``v' = R @ v``). ``q`` and ``-q`` describe the same rotation; functions that
return a quaternion do not canonicalise the sign unless documented (use :func:`canonical`).

The wire formats (KFLL, VMC) use ``(x, y, z, w)``; convert with :func:`to_xyzw` / :func:`from_xyzw`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "identity",
    "normalize",
    "mul",
    "conj",
    "inv",
    "rotate",
    "to_matrix",
    "from_matrix",
    "from_axis_angle",
    "from_rotvec",
    "to_rotvec",
    "angle",
    "angle_between",
    "slerp",
    "from_two_vectors",
    "swing_twist",
    "canonical",
    "to_xyzw",
    "from_xyzw",
    "cross3",
]

_EPS = 1e-12


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product over the last axis (size 3); a lean, broadcasting ``np.cross``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.float64)
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out


def identity(shape: tuple[int, ...] | int = ()) -> np.ndarray:
    """Identity quaternion(s) of the given leading shape."""
    if isinstance(shape, int):
        shape = (shape,)
    q = np.zeros(tuple(shape) + (4,), dtype=np.float64)
    q[..., 0] = 1.0
    return q


def normalize(q: np.ndarray) -> np.ndarray:
    """Unit quaternion(s); zero quaternions become identity."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    out = q / np.where(n < _EPS, 1.0, n)
    if np.any(n < _EPS):
        bad = (n < _EPS)[..., 0]
        out = out.copy()
        out[bad] = (1.0, 0.0, 0.0, 0.0)
    return out


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def conj(q: np.ndarray) -> np.ndarray:
    """Conjugate ``(w, -x, -y, -z)`` (= inverse for unit quaternions)."""
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def inv(q: np.ndarray) -> np.ndarray:
    """Inverse of (not necessarily unit) quaternions."""
    q = np.asarray(q, dtype=np.float64)
    return conj(q) / np.maximum(np.sum(q * q, axis=-1, keepdims=True), _EPS)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v (..., 3)`` by unit quaternions ``q (..., 4)``."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * cross3(u, v)
    return v + w * t + cross3(u, t)


def to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` of unit quaternions."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def from_matrix(m: np.ndarray) -> np.ndarray:
    """Unit quaternions (``w >= 0``) from rotation matrices ``(..., 3, 3)``.

    Shepperd's method, vectorised: of the four algebraically equivalent formulas the one with
    the largest pivot (``1 + trace`` or ``1 + 2 m_ii - trace``) is used per matrix, which keeps
    the result accurate for every rotation angle. Slightly non-orthonormal input is tolerated
    (the result is normalised).
    """
    m = np.asarray(m, dtype=np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    tr = m00 + m11 + m22
    piv = np.stack((tr, m00, m11, m22), axis=-1)
    case = np.argmax(piv, axis=-1)

    q = np.empty(m.shape[:-2] + (4,), dtype=np.float64)
    # case 0: w is largest
    s0 = np.sqrt(np.maximum(1.0 + tr, _EPS)) * 2.0
    c0 = np.stack((0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), axis=-1)
    s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, _EPS)) * 2.0
    c1 = np.stack(((m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1), axis=-1)
    s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, _EPS)) * 2.0
    c2 = np.stack(((m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2), axis=-1)
    s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, _EPS)) * 2.0
    c3 = np.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3), axis=-1)
    c = case[..., None]
    q = np.where(c == 0, c0, np.where(c == 1, c1, np.where(c == 2, c2, c3)))
    q = normalize(q)
    return canonical(q)


def from_axis_angle(axis: np.ndarray, angle_rad: np.ndarray | float) -> np.ndarray:
    """Quaternions for rotations of ``angle_rad`` about ``axis`` (normalised internally)."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = axis / np.where(n < _EPS, 1.0, n)
    half = 0.5 * np.asarray(angle_rad, dtype=np.float64)[..., None]
    return np.concatenate((np.cos(half), np.sin(half) * axis), axis=-1)


def from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Quaternions from rotation vectors (axis * angle in radians)."""
    rv = np.asarray(rv, dtype=np.float64)
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * ang
    # sin(half)/ang with a series expansion near zero
    small = ang < 1e-8
    k = np.where(small, 0.5 - ang * ang / 48.0, np.sin(half) / np.where(small, 1.0, ang))
    return np.concatenate((np.cos(half), k * rv), axis=-1)


def to_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vectors (axis * angle, angle in [0, pi]) of unit quaternions."""
    q = canonical(np.asarray(q, dtype=np.float64))
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, q[..., :1])
    small = s < 1e-8
    k = np.where(small, 2.0 / np.maximum(q[..., :1], _EPS), ang / np.where(small, 1.0, s))
    return k * v


def angle(q: np.ndarray) -> np.ndarray:
    """Rotation angle in radians, in [0, pi]."""
    q = np.asarray(q, dtype=np.float64)
    return 2.0 * np.arctan2(np.linalg.norm(q[..., 1:], axis=-1), np.abs(q[..., 0]))


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in radians of the relative rotation ``a^-1 b`` (geodesic distance)."""
    return angle(mul(conj(a), b))


def canonical(q: np.ndarray) -> np.ndarray:
    """Flip signs so that ``w >= 0`` (unique representative of each rotation)."""
    q = np.asarray(q, dtype=np.float64)
    return np.where(q[..., :1] < 0.0, -q, q)


def slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Spherical linear interpolation along the shortest arc; ``t`` broadcasts (0 -> a, 1 -> b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim > 0 and t.shape[-1:] != (1,):
        t = t[..., None]
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0.0, -b, b)
    d = np.abs(d)
    d = np.minimum(d, 1.0)
    theta = np.arccos(d)
    s = np.sin(theta)
    lin = s < 1e-6
    safe = np.where(lin, 1.0, s)
    wa = np.where(lin, 1.0 - t, np.sin((1.0 - t) * theta) / safe)
    wb = np.where(lin, t, np.sin(t * theta) / safe)
    return normalize(wa * a + wb * b)


def from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation taking direction ``a`` to direction ``b`` (any lengths).

    For antiparallel inputs a 180 degree rotation about an axis perpendicular to ``a`` is used.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), _EPS)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), _EPS)
    d = np.sum(a * b, axis=-1, keepdims=True)
    c = cross3(a, b)
    q = np.concatenate((1.0 + d, c), axis=-1)
    anti = (1.0 + d)[..., 0] < 1e-9
    if np.any(anti):
        # any axis perpendicular to a
        ref = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        ax = cross3(a, ref)
        ax = ax / np.maximum(np.linalg.norm(ax, axis=-1, keepdims=True), _EPS)
        q180 = np.concatenate((np.zeros(ax.shape[:-1] + (1,)), ax), axis=-1)
        q = np.where(anti[..., None], q180, q)
    return normalize(q)


def swing_twist(q: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``q = swing * twist`` where ``twist`` rotates about ``axis`` (in the frame
    ``q`` acts on, i.e. applied first) and ``swing`` rotates about an axis perpendicular to it.

    Returns ``(swing, twist)``. When ``q`` is a 180 degree rotation about an axis perpendicular
    to ``axis`` the twist is the identity.
    """
    q = np.asarray(q, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), _EPS)
    p = np.sum(q[..., 1:] * axis, axis=-1, keepdims=True) * axis
    twist = np.concatenate((q[..., :1], p), axis=-1)
    n = np.linalg.norm(twist, axis=-1, keepdims=True)
    degenerate = n < 1e-9
    twist = np.where(degenerate, identity(q.shape[:-1]), twist / np.where(degenerate, 1.0, n))
    swing = mul(q, conj(twist))
    return swing, twist


def to_xyzw(q: np.ndarray) -> np.ndarray:
    """``(w, x, y, z)`` -> ``(x, y, z, w)`` (wire order)."""
    q = np.asarray(q)
    return np.concatenate((q[..., 1:], q[..., :1]), axis=-1)


def from_xyzw(q: np.ndarray) -> np.ndarray:
    """``(x, y, z, w)`` -> ``(w, x, y, z)``."""
    q = np.asarray(q)
    return np.concatenate((q[..., 3:], q[..., :3]), axis=-1)
