"""src/core3d/procedural/primitives.py — Construction de primitives geometriques proxy."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, cast

import numpy as np
import trimesh

from src.core3d.math.transforms import normalize_vec
from src.schemas.kinematics import ProxyGeometrySpec, Vec3


def build_tapered_capsule(
    length: float,
    radius_start: float,
    radius_end: float,
    direction: Vec3 = (0.0, -1.0, 0.0),
    sections: int = 16,
    cap_rings: int = 6,
) -> trimesh.Trimesh:
    """Construit une capsule conique fermee orientee selon direction depuis l'origine."""
    safe_len = max(float(length), 1e-4)
    r0 = max(float(radius_start), 1e-4)
    r1 = max(float(radius_end), 1e-4)
    n_sec = max(8, int(sections))
    n_cap = max(3, int(cap_rings))

    rings_r: list[float] = []
    rings_z: list[float] = []

    # Calotte de depart (z <= 0)
    for i in range(1, n_cap):
        theta = -0.5 * math.pi + (0.5 * math.pi) * (i / n_cap)
        rings_r.append(r0 * math.cos(theta))
        rings_z.append(r0 * math.sin(theta))

    # Jonctions cylindre/tronc de cone
    rings_r.append(r0)
    rings_z.append(0.0)
    rings_r.append(r1)
    rings_z.append(safe_len)

    # Calotte d'arrivee (z >= length)
    for i in range(1, n_cap):
        theta = (0.5 * math.pi) * (i / n_cap)
        rings_r.append(r1 * math.cos(theta))
        rings_z.append(safe_len + r1 * math.sin(theta))

    angles = np.linspace(0.0, 2.0 * math.pi, n_sec, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    vertices: list[list[float]] = [[0.0, 0.0, -r0]]
    for r_val, z_val in zip(rings_r, rings_z, strict=True):
        for c_val, s_val in zip(cos_a, sin_a, strict=True):
            vertices.append([r_val * float(c_val), r_val * float(s_val), z_val])
    top_pole_idx = len(vertices)
    vertices.append([0.0, 0.0, safe_len + r1])

    faces: list[list[int]] = []
    # Triangles pole inferieur -> premier anneau
    for j in range(n_sec):
        j_next = (j + 1) % n_sec
        faces.append([0, 1 + j_next, 1 + j])

    # Quads entre anneaux consecutifs
    n_rings = len(rings_r)
    for ring_idx in range(n_rings - 1):
        row_a = 1 + ring_idx * n_sec
        row_b = 1 + (ring_idx + 1) * n_sec
        for j in range(n_sec):
            j_next = (j + 1) % n_sec
            a0, a1 = row_a + j, row_a + j_next
            b0, b1 = row_b + j, row_b + j_next
            faces.append([a0, a1, b1])
            faces.append([a0, b1, b0])

    # Triangles dernier anneau -> pole superieur
    last_row = 1 + (n_rings - 1) * n_sec
    for j in range(n_sec):
        j_next = (j + 1) % n_sec
        faces.append([last_row + j, last_row + j_next, top_pole_idx])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )

    dir_vec = normalize_vec(direction)
    if float(np.linalg.norm(dir_vec)) > 1e-8:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rot = trimesh.geometry.align_vectors(z_axis, dir_vec)
        mesh.apply_transform(rot)

    return mesh


def build_head_landmarks_mesh(
    head_height: float,
    head_width: float,
    head_depth: float,
) -> trimesh.Trimesh:
    """Construit un proxy de tete avec reperes faciaux en relief oriente vers +Z."""
    parts: list[trimesh.Trimesh] = []

    # Boite cranienne (ellipsoide)
    cranium = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    cranium.apply_scale([head_width, head_height * 0.78, head_depth])
    cranium.apply_translation([0.0, head_height * 0.58, -head_depth * 0.03])
    parts.append(cranium)

    # Machoire et menton
    jaw = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    jaw.apply_scale([head_width * 0.74, head_height * 0.52, head_depth * 0.80])
    jaw.apply_translation([0.0, head_height * 0.28, head_depth * 0.07])
    parts.append(jaw)

    # Arete nasale saillante (+Z)
    nose = trimesh.creation.box(
        extents=[head_width * 0.14, head_height * 0.22, head_depth * 0.18]
    )
    nose.apply_translation([0.0, head_height * 0.44, head_depth * 0.48])
    parts.append(nose)

    # Arcade sourciliere pour marquer le plan du regard dans la passe Normal
    brow = trimesh.creation.box(
        extents=[head_width * 0.62, head_height * 0.07, head_depth * 0.10]
    )
    brow.apply_translation([0.0, head_height * 0.57, head_depth * 0.44])
    parts.append(brow)

    # Rebord buccal
    lips = trimesh.creation.box(
        extents=[head_width * 0.26, head_height * 0.06, head_depth * 0.08]
    )
    lips.apply_translation([0.0, head_height * 0.23, head_depth * 0.43])
    parts.append(lips)

    # Oreilles bilaterales
    for side in (-1.0, 1.0):
        ear = trimesh.creation.box(
            extents=[head_width * 0.10, head_height * 0.20, head_depth * 0.14]
        )
        ear.apply_translation([side * head_width * 0.49, head_height * 0.46, 0.0])
        parts.append(ear)

    return cast(trimesh.Trimesh, trimesh.util.concatenate(parts))


def build_hand_mitten_mesh(
    scale: float = 1.0,
    side: Literal["l", "r"] = "r",
) -> trimesh.Trimesh:
    """Construit une moufle articulee (paume + doigts + pouce oriente)."""
    s = max(float(scale), 0.1)
    palm = trimesh.creation.box(extents=[0.075 * s, 0.095 * s, 0.028 * s])
    palm.apply_translation([0.0, -0.048 * s, 0.0])

    fingers = trimesh.creation.box(extents=[0.068 * s, 0.085 * s, 0.022 * s])
    fingers.apply_translation([0.0, -0.130 * s, 0.004 * s])

    medial_x = 0.042 * s if side == "r" else -0.042 * s
    thumb = trimesh.creation.box(extents=[0.022 * s, 0.055 * s, 0.022 * s])
    thumb.apply_translation([medial_x, -0.045 * s, 0.024 * s])

    return cast(trimesh.Trimesh, trimesh.util.concatenate([palm, fingers, thumb]))


def build_proxy_mesh(spec: ProxyGeometrySpec) -> trimesh.Trimesh | None:
    """Instancie le maillage trimesh correspondant a un ProxyGeometrySpec."""
    if spec.kind == "none":
        return None

    params = spec.params
    if spec.kind == "tapered_capsule":
        direction_raw = params.get("direction", (0.0, -1.0, 0.0))
        direction: Vec3 = (
            float(direction_raw[0]),
            float(direction_raw[1]),
            float(direction_raw[2]),
        )
        return build_tapered_capsule(
            length=float(params.get("length", 0.25)),
            radius_start=float(params.get("radius_start", 0.05)),
            radius_end=float(params.get("radius_end", 0.04)),
            direction=direction,
        )

    if spec.kind == "head_landmarks":
        return build_head_landmarks_mesh(
            head_height=float(params.get("head_height", 0.22)),
            head_width=float(params.get("head_width", 0.16)),
            head_depth=float(params.get("head_depth", 0.19)),
        )

    if spec.kind == "hand_mitten":
        side_raw = str(params.get("side", "r"))
        side: Literal["l", "r"] = "l" if side_raw == "l" else "r"
        return build_hand_mitten_mesh(scale=float(params.get("scale", 1.0)), side=side)

    if spec.kind == "box":
        extents = params.get("extents", [0.2, 0.2, 0.2])
        box_mesh = trimesh.creation.box(
            extents=[float(extents[0]), float(extents[1]), float(extents[2])]
        )
        offset = params.get("offset", [0.0, 0.0, 0.0])
        box_mesh.apply_translation([float(offset[0]), float(offset[1]), float(offset[2])])
        return cast(trimesh.Trimesh, box_mesh)

    if spec.kind == "sphere":
        radius = max(float(params.get("radius", 0.1)), 1e-4)
        sphere_mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        offset = params.get("offset", [0.0, 0.0, 0.0])
        sphere_mesh.apply_translation([float(offset[0]), float(offset[1]), float(offset[2])])
        return cast(trimesh.Trimesh, sphere_mesh)

    if spec.kind == "mesh_file":
        raw_path = params.get("path")
        if not raw_path:
            return None
        mesh_path = Path(str(raw_path))
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Fichier maillage proxy introuvable : '{mesh_path}'.")
        loaded = trimesh.load(mesh_path, force="mesh")
        if isinstance(loaded, trimesh.Trimesh):
            return loaded
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            return cast(trimesh.Trimesh, trimesh.util.concatenate(geoms)) if geoms else None
        return None

    return None
