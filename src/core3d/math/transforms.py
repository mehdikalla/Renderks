"""src/core3d/math/transforms.py — Algebre SE(3), quaternions (x, y, z, w) et Swing-Twist."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]


def normalize_vec(v: ArrayLike) -> FloatArray:
    """Normalise un vecteur 3D en float64 (retourne le vecteur nul si norme < 1e-12)."""
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return arr / norm


def normalize_quat(q: ArrayLike) -> FloatArray:
    """Normalise un quaternion (x, y, z, w) en float64 (identite si norme < 1e-12)."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def quat_conjugate(q: ArrayLike) -> FloatArray:
    """Retourne le conjugue d'un quaternion (x, y, z, w)."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([-arr[0], -arr[1], -arr[2], arr[3]], dtype=np.float64)


def quat_multiply(q1: ArrayLike, q2: ArrayLike) -> FloatArray:
    """Multiplie deux quaternions en convention (x, y, z, w)."""
    a = np.asarray(q1, dtype=np.float64).reshape(4)
    b = np.asarray(q2, dtype=np.float64).reshape(4)
    x1, y1, z1, w1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    x2, y2, z2, w2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_rotate_vec(q: ArrayLike, v: ArrayLike) -> FloatArray:
    """Applique la rotation d'un quaternion unitaire (x, y, z, w) a un vecteur 3D."""
    qn = normalize_quat(q)
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    qv = np.array([vec[0], vec[1], vec[2], 0.0], dtype=np.float64)
    rotated = quat_multiply(quat_multiply(qn, qv), quat_conjugate(qn))
    return rotated[:3].copy()


def quat_from_axis_angle(axis: ArrayLike, angle_rad: float) -> FloatArray:
    """Construit un quaternion unitaire (x, y, z, w) depuis un axe et un angle en radians."""
    unit_axis = normalize_vec(axis)
    if float(np.linalg.norm(unit_axis)) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    c = math.cos(half)
    return normalize_quat([unit_axis[0] * s, unit_axis[1] * s, unit_axis[2] * s, c])


def quat_to_rotvec(q: ArrayLike) -> FloatArray:
    """Convertit un quaternion (x, y, z, w) en vecteur rotation (axe * angle dans [0, pi])."""
    qn = normalize_quat(q)
    if qn[3] < 0.0:
        qn = -qn
    rotvec = Rotation.from_quat(qn).as_rotvec()
    return np.asarray(rotvec, dtype=np.float64).reshape(3)


def quat_from_rotvec(rotvec: ArrayLike) -> FloatArray:
    """Convertit un vecteur rotation 3D en quaternion unitaire (x, y, z, w)."""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quat_from_axis_angle(rv / angle, angle)


def quat_to_matrix(q: ArrayLike) -> FloatArray:
    """Convertit un quaternion (x, y, z, w) en matrice de rotation 3x3."""
    qn = normalize_quat(q)
    mat = Rotation.from_quat(qn).as_matrix()
    return np.asarray(mat, dtype=np.float64).reshape(3, 3)


def matrix_to_quat(rot: ArrayLike) -> FloatArray:
    """Convertit une matrice de rotation 3x3 en quaternion unitaire (x, y, z, w)."""
    mat = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    quat = Rotation.from_matrix(mat).as_quat()
    return normalize_quat(quat)


def compose_se3(translation: ArrayLike, rotation_xyzw: ArrayLike) -> FloatArray:
    """Assemble une matrice homogene SE(3) 4x4 depuis translation (3,) et quaternion."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_to_matrix(rotation_xyzw)
    mat[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return mat


def decompose_se3(mat: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Extrait (translation (3,), quaternion (x, y, z, w)) d'une matrice SE(3) 4x4."""
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    translation = arr[:3, 3].copy()
    rotation_xyzw = matrix_to_quat(arr[:3, :3])
    return translation, rotation_xyzw


def orthonormal_basis_from_axis(axis: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Construit une base orthonormee directe (u, b, a) ou a = normalize(axis)."""
    a = normalize_vec(axis)
    if float(np.linalg.norm(a)) < 1e-12:
        a = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u = normalize_vec(np.cross(ref, a))
    b = normalize_vec(np.cross(a, u))
    return u, b, a


def swing_twist_decompose(
    q: ArrayLike,
    twist_axis: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Decompose q en (q_swing, q_twist) autour de twist_axis tel que q_swing * q_twist = +-q."""
    qn = normalize_quat(q)
    a = normalize_vec(twist_axis)
    if float(np.linalg.norm(a)) < 1e-12:
        return qn, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    proj = float(np.dot(qn[:3], a)) * a
    twist_raw = np.array([proj[0], proj[1], proj[2], qn[3]], dtype=np.float64)
    twist_norm = float(np.linalg.norm(twist_raw))

    if twist_norm < 1e-12:
        q_twist = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        q_swing = qn
    else:
        q_twist = twist_raw / twist_norm
        if q_twist[3] < 0.0:
            q_twist = -q_twist
        q_swing = normalize_quat(quat_multiply(qn, quat_conjugate(q_twist)))

    return q_swing, q_twist


def clamp_swing_twist(
    q: ArrayLike,
    twist_axis: ArrayLike,
    twist_bounds_rad: tuple[float, float] | None = None,
    swing_cone_rad: tuple[float, float] | None = None,
) -> FloatArray:
    """Projette un quaternion sur des bornes de twist et un cone elliptique de swing."""
    a = normalize_vec(twist_axis)
    if float(np.linalg.norm(a)) < 1e-12:
        return normalize_quat(q)

    u, b, a = orthonormal_basis_from_axis(a)
    q_swing, q_twist = swing_twist_decompose(q, a)

    if twist_bounds_rad is not None:
        raw_angle = 2.0 * math.atan2(float(np.dot(q_twist[:3], a)), float(q_twist[3]))
        wrapped = math.atan2(math.sin(raw_angle), math.cos(raw_angle))
        clamped_twist = max(twist_bounds_rad[0], min(twist_bounds_rad[1], wrapped))
        q_twist = quat_from_axis_angle(a, clamped_twist)

    if swing_cone_rad is not None:
        rx, ry = float(swing_cone_rad[0]), float(swing_cone_rad[1])
        rotvec_swing = quat_to_rotvec(q_swing)
        ax = float(np.dot(rotvec_swing, u))
        ay = float(np.dot(rotvec_swing, b))

        if rx <= 1e-12:
            ax = 0.0
        if ry <= 1e-12:
            ay = 0.0

        if rx > 1e-12 and ry > 1e-12:
            ellipse_val = (ax / rx) ** 2 + (ay / ry) ** 2
            if ellipse_val > 1.0:
                scale = 1.0 / math.sqrt(ellipse_val)
                ax *= scale
                ay *= scale
        elif rx > 1e-12:
            ax = max(-rx, min(rx, ax))
        elif ry > 1e-12:
            ay = max(-ry, min(ry, ay))

        q_swing = quat_from_rotvec(ax * u + ay * b)

    return normalize_quat(quat_multiply(q_swing, q_twist))
