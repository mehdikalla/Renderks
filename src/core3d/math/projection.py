"""src/core3d/math/projection.py — Matrices Vue/Projection et projection 3D -> 2D."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.core3d.math.transforms import normalize_vec
from src.schemas.kinematics import Vec3
from src.schemas.scene import CameraSpec

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def compute_view_matrix(
    position: Vec3,
    look_at: Vec3,
    up: Vec3 = (0.0, 1.0, 0.0),
) -> FloatArray:
    """Calcule la matrice Vue 4x4 (repere main droite Y-up, camera regardant vers -Z local)."""
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    target = np.asarray(look_at, dtype=np.float64).reshape(3)
    forward = normalize_vec(target - pos)
    if float(np.linalg.norm(forward)) < 1e-12:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    up_vec = normalize_vec(up)
    if float(np.linalg.norm(up_vec)) < 1e-12 or abs(float(np.dot(forward, up_vec))) > 0.999:
        up_vec = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(forward[1])) > 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )

    right = normalize_vec(np.cross(forward, up_vec))
    true_up = normalize_vec(np.cross(right, forward))

    view = np.eye(4, dtype=np.float64)
    view[0, :3] = right
    view[1, :3] = true_up
    view[2, :3] = -forward
    view[0, 3] = -float(np.dot(right, pos))
    view[1, 3] = -float(np.dot(true_up, pos))
    view[2, 3] = float(np.dot(forward, pos))
    return view


def compute_projection_matrix(
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
) -> FloatArray:
    """Calcule la matrice de projection perspective OpenGL 4x4."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


def project_points_3d_to_2d(
    points_world: ArrayLike,
    camera: CameraSpec,
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Projette des points monde (N, 3) vers les coordonnees pixels (origine haut-gauche)."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    n_pts = pts.shape[0]
    if n_pts == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=bool),
        )

    width, height = camera.resolution
    aspect = float(width) / float(height)
    view = compute_view_matrix(camera.position, camera.look_at)
    proj = compute_projection_matrix(camera.fov_y_deg, aspect, camera.near, camera.far)

    ones = np.ones((n_pts, 1), dtype=np.float64)
    pts_h = np.hstack([pts, ones])
    pts_cam = (view @ pts_h.T).T
    linear_depth = -pts_cam[:, 2]

    pts_clip = (proj @ pts_cam.T).T
    w = pts_clip[:, 3]
    safe_w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    ndc_x = pts_clip[:, 0] / safe_w
    ndc_y = pts_clip[:, 1] / safe_w

    px = (ndc_x * 0.5 + 0.5) * float(width)
    py = (1.0 - (ndc_y * 0.5 + 0.5)) * float(height)
    pixels_xy = np.stack([px, py], axis=-1)

    visible_mask = (
        (linear_depth >= camera.near)
        & (linear_depth <= camera.far)
        & (px >= 0.0)
        & (px < float(width))
        & (py >= 0.0)
        & (py < float(height))
    )
    return pixels_xy, linear_depth, visible_mask
