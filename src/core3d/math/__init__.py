"""src/core3d/math/__init__.py — Mathematiques 3D deterministes (SE(3), Swing-Twist, projection)."""

from src.core3d.math.projection import (
    compute_projection_matrix,
    compute_view_matrix,
    project_points_3d_to_2d,
)
from src.core3d.math.transforms import (
    clamp_swing_twist,
    compose_se3,
    decompose_se3,
    matrix_to_quat,
    normalize_quat,
    normalize_vec,
    orthonormal_basis_from_axis,
    quat_conjugate,
    quat_from_axis_angle,
    quat_from_rotvec,
    quat_multiply,
    quat_rotate_vec,
    quat_to_matrix,
    quat_to_rotvec,
    swing_twist_decompose,
)

__all__ = [
    "clamp_swing_twist",
    "compose_se3",
    "compute_projection_matrix",
    "compute_view_matrix",
    "decompose_se3",
    "matrix_to_quat",
    "normalize_quat",
    "normalize_vec",
    "orthonormal_basis_from_axis",
    "project_points_3d_to_2d",
    "quat_conjugate",
    "quat_from_axis_angle",
    "quat_from_rotvec",
    "quat_multiply",
    "quat_rotate_vec",
    "quat_to_matrix",
    "quat_to_rotvec",
    "swing_twist_decompose",
]
