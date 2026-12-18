"""src/core3d/graph/joints.py — Articulations typees et projection sur les bornes mecaniques."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.core3d.math.transforms import (
    clamp_swing_twist,
    normalize_quat,
    normalize_vec,
    orthonormal_basis_from_axis,
    quat_from_rotvec,
    quat_to_rotvec,
)
from src.schemas.kinematics import JointSpec

FloatArray = NDArray[np.float64]


def joint_dof_axes(spec: JointSpec) -> list[FloatArray]:
    """Retourne les axes locaux de degres de liberte rotationnels d'une articulation."""
    if spec.type in ("FIXED", "PRISMATIC"):
        return []
    if spec.type == "REVOLUTE":
        axis = normalize_vec(spec.axis if spec.axis is not None else (1.0, 0.0, 0.0))
        if float(np.linalg.norm(axis)) < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return [axis]
    if spec.type == "UNIVERSAL":
        a1 = normalize_vec(spec.axis if spec.axis is not None else (1.0, 0.0, 0.0))
        if float(np.linalg.norm(a1)) < 1e-12:
            a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if spec.twist_axis is not None:
            raw_a2 = np.asarray(spec.twist_axis, dtype=np.float64).reshape(3)
            proj = raw_a2 - float(np.dot(raw_a2, a1)) * a1
            a2 = normalize_vec(proj)
            if float(np.linalg.norm(a2)) < 1e-12:
                a2, _, _ = orthonormal_basis_from_axis(a1)
        else:
            a2, _, _ = orthonormal_basis_from_axis(a1)
        return [a1, a2]
    return [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]


def clamp_joint_rotation(spec: JointSpec, local_quat_xyzw: ArrayLike) -> FloatArray:
    """Projette un quaternion local sur les bornes geometriques de l'articulation."""
    qn = normalize_quat(local_quat_xyzw)

    if spec.type in ("FIXED", "PRISMATIC"):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    if spec.type == "REVOLUTE":
        axis = joint_dof_axes(spec)[0]
        return clamp_swing_twist(
            qn,
            twist_axis=axis,
            twist_bounds_rad=spec.angle_bounds_rad,
            swing_cone_rad=(0.0, 0.0),
        )

    if spec.type == "UNIVERSAL":
        a1, a2 = joint_dof_axes(spec)
        rotvec = quat_to_rotvec(qn)
        c1 = float(np.dot(rotvec, a1))
        c2 = float(np.dot(rotvec, a2))
        if spec.axis_1_bounds_rad is not None:
            c1 = max(spec.axis_1_bounds_rad[0], min(spec.axis_1_bounds_rad[1], c1))
        if spec.axis_2_bounds_rad is not None:
            c2 = max(spec.axis_2_bounds_rad[0], min(spec.axis_2_bounds_rad[1], c2))
        return quat_from_rotvec(c1 * a1 + c2 * a2)

    if spec.type == "BALL_SOCKET":
        twist_axis = spec.twist_axis if spec.twist_axis is not None else (0.0, -1.0, 0.0)
        return clamp_swing_twist(
            qn,
            twist_axis=twist_axis,
            twist_bounds_rad=spec.twist_bounds_rad,
            swing_cone_rad=spec.swing_cone_rad,
        )

    return qn


def clamp_joint_translation(spec: JointSpec, delta_translation: ArrayLike) -> FloatArray:
    """Projette une translation locale delta sur les bornes d'une articulation prismatique/libre."""
    t = np.asarray(delta_translation, dtype=np.float64).reshape(3)
    if spec.type == "FREE":
        return t.copy()
    if spec.type == "PRISMATIC":
        axis = normalize_vec(spec.axis if spec.axis is not None else (0.0, 1.0, 0.0))
        if float(np.linalg.norm(axis)) < 1e-12:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        scalar = float(np.dot(t, axis))
        if spec.translation_bounds_m is not None:
            scalar = max(spec.translation_bounds_m[0], min(spec.translation_bounds_m[1], scalar))
        return scalar * axis
    return np.zeros(3, dtype=np.float64)
