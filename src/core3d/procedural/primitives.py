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


def build_sculpted_loft(
    rings: list[list[float]],
    direction: Vec3 = (0.0, 1.0, 0.0),
    sections: int = 24,
) -> trimesh.Trimesh:
    """Construit un maillage ferme organique par loft elliptique le long de +Y puis alignement."""
    if len(rings) < 2:
        raise ValueError("build_sculpted_loft requiert au moins 2 anneaux.")

    n_sec = max(12, int(sections))
    parsed: list[tuple[float, float, float, float, float]] = []
    for raw in rings:
        y_pos = float(raw[0])
        rx = max(float(raw[1]), 1e-4)
        rz = max(float(raw[2]), 1e-4)
        oz = float(raw[3]) if len(raw) >= 4 else 0.0
        ox = float(raw[4]) if len(raw) >= 5 else 0.0
        parsed.append((y_pos, rx, rz, oz, ox))
    parsed.sort(key=lambda r: r[0])

    angles = np.linspace(0.0, 2.0 * math.pi, n_sec, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    vertices: list[list[float]] = []
    # Pole inferieur
    y0, _, _, oz0, ox0 = parsed[0]
    vertices.append([ox0, y0, oz0])

    for y_pos, rx, rz, oz, ox in parsed:
        for c_val, s_val in zip(cos_a, sin_a, strict=True):
            vertices.append([ox + rx * float(c_val), y_pos, oz + rz * float(s_val)])

    # Pole superieur
    top_pole_idx = len(vertices)
    yn, _, _, ozn, oxn = parsed[-1]
    vertices.append([oxn, yn, ozn])

    faces: list[list[int]] = []
    # Calotte inferieure (normale vers -Y)
    for j in range(n_sec):
        j_next = (j + 1) % n_sec
        faces.append([0, 1 + j, 1 + j_next])

    # Cotes entre anneaux consecutifs (normale vers l'exterieur)
    n_rings = len(parsed)
    for ring_idx in range(n_rings - 1):
        row_a = 1 + ring_idx * n_sec
        row_b = 1 + (ring_idx + 1) * n_sec
        for j in range(n_sec):
            j_next = (j + 1) % n_sec
            a0, a1 = row_a + j, row_a + j_next
            b0, b1 = row_b + j, row_b + j_next
            faces.append([a0, b0, b1])
            faces.append([a0, b1, a1])

    # Calotte superieure (normale vers +Y)
    last_row = 1 + (n_rings - 1) * n_sec
    for j in range(n_sec):
        j_next = (j + 1) % n_sec
        faces.append([top_pole_idx, last_row + j_next, last_row + j])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )

    dir_vec = normalize_vec(direction)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if float(np.linalg.norm(dir_vec)) > 1e-8:
        dot = float(np.dot(y_axis, dir_vec))
        if dot < -1.0 + 1e-6:
            # Rotation de 180 deg autour de Z : preserve +Z avant et orientation droite
            rot_z = np.diag([-1.0, -1.0, 1.0, 1.0])
            mesh.apply_transform(rot_z)
        elif dot < 1.0 - 1e-6:
            rot = trimesh.geometry.align_vectors(y_axis, dir_vec)
            mesh.apply_transform(rot)

    return mesh


def build_head_landmarks_mesh(
    head_height: float,
    head_width: float,
    head_depth: float,
) -> trimesh.Trimesh:
    """Construit un proxy de tete organique avec reperes faciaux lisses oriente vers +Z."""
    parts: list[trimesh.Trimesh] = []

    # Boite cranienne lisse (ellipsoide subdivise)
    cranium = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    cranium.apply_scale([head_width * 0.98, head_height * 0.76, head_depth * 0.98])
    cranium.apply_translation([0.0, head_height * 0.61, -head_depth * 0.04])
    parts.append(cranium)

    # Machoire et menton galbes (loft ovale affine vers le bas)
    jaw = build_sculpted_loft(
        rings=[
            [0.0, head_width * 0.08, head_depth * 0.07, head_depth * 0.25],
            [head_height * 0.08, head_width * 0.24, head_depth * 0.22, head_depth * 0.17],
            [head_height * 0.24, head_width * 0.39, head_depth * 0.34, head_depth * 0.09],
            [head_height * 0.42, head_width * 0.46, head_depth * 0.41, head_depth * 0.02],
            [head_height * 0.56, head_width * 0.44, head_depth * 0.40, -head_depth * 0.02],
        ],
        sections=24,
    )
    parts.append(jaw)

    # Arete nasale douce saillante (+Z)
    nose = build_sculpted_loft(
        rings=[
            [head_height * 0.34, head_width * 0.06, head_depth * 0.08, head_depth * 0.44],
            [head_height * 0.40, head_width * 0.055, head_depth * 0.09, head_depth * 0.47],
            [head_height * 0.53, head_width * 0.04, head_depth * 0.05, head_depth * 0.41],
        ],
        sections=14,
    )
    parts.append(nose)

    # Arcades et pommettes legeres
    for side in (-1.0, 1.0):
        cheek = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        cheek.apply_scale([head_width * 0.28, head_height * 0.17, head_depth * 0.22])
        cheek.apply_translation(
            [side * head_width * 0.22, head_height * 0.42, head_depth * 0.33]
        )
        parts.append(cheek)

    # Rebord labial doux
    lips = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    lips.apply_scale([head_width * 0.26, head_height * 0.07, head_depth * 0.09])
    lips.apply_translation([0.0, head_height * 0.22, head_depth * 0.42])
    parts.append(lips)

    # Oreilles bilaterales arrondies
    for side in (-1.0, 1.0):
        ear = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        ear.apply_scale([head_width * 0.11, head_height * 0.22, head_depth * 0.16])
        ear.apply_translation([side * head_width * 0.47, head_height * 0.45, -head_depth * 0.02])
        parts.append(ear)

    return cast(trimesh.Trimesh, trimesh.util.concatenate(parts))


def build_hand_mitten_mesh(
    scale: float = 1.0,
    side: Literal["l", "r"] = "r",
) -> trimesh.Trimesh:
    """Construit une moufle galbee (paume + doigts effiles + pouce oriente)."""
    s = max(float(scale), 0.1)
    palm = build_sculpted_loft(
        rings=[
            [-0.095 * s, 0.036 * s, 0.014 * s, 0.0],
            [-0.050 * s, 0.041 * s, 0.016 * s, 0.002 * s],
            [-0.008 * s, 0.028 * s, 0.015 * s, 0.0],
            [0.0, 0.022 * s, 0.014 * s, 0.0],
        ],
        sections=16,
    )

    fingers = build_sculpted_loft(
        rings=[
            [-0.178 * s, 0.018 * s, 0.008 * s, 0.009 * s],
            [-0.145 * s, 0.031 * s, 0.011 * s, 0.006 * s],
            [-0.090 * s, 0.035 * s, 0.013 * s, 0.001 * s],
        ],
        sections=16,
    )

    medial_x = 0.040 * s if side == "r" else -0.040 * s
    thumb = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    thumb.apply_scale([0.024 * s, 0.058 * s, 0.022 * s])
    thumb.apply_translation([medial_x, -0.048 * s, 0.020 * s])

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

    if spec.kind == "sculpted_loft":
        rings_raw = params.get("rings", [])
        direction_raw = params.get("direction", (0.0, 1.0, 0.0))
        direction = (
            float(direction_raw[0]),
            float(direction_raw[1]),
            float(direction_raw[2]),
        )
        return build_sculpted_loft(
            rings=[[float(v) for v in r] for r in rings_raw],
            direction=direction,
            sections=int(params.get("sections", 24)),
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
