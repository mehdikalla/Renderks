"""src/core3d/graph/fk.py — Cinematique directe (FK) et calcul du centre de masse."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.math.transforms import compose_se3, normalize_vec, quat_multiply

FloatArray = NDArray[np.float64]


def compute_world_transforms(graph: KinematicGraph) -> dict[str, FloatArray]:
    """Calcule en O(|V|) les matrices monde SE(3) 4x4 de tous les noeuds du graphe."""
    world_transforms: dict[str, FloatArray] = {}
    for node_id in graph.topo_order:
        node = graph.nodes[node_id]
        rest_t = np.asarray(node.joint.rest_translation, dtype=np.float64)
        local_t = rest_t + graph.local_translations[node_id]
        rest_q = np.asarray(node.joint.rest_rotation_xyzw, dtype=np.float64)
        local_q = quat_multiply(rest_q, graph.local_rotations[node_id])
        local_mat = compose_se3(local_t, local_q)

        if node.parent_id is None:
            world_transforms[node_id] = graph.world_root_transform @ local_mat
        else:
            world_transforms[node_id] = world_transforms[node.parent_id] @ local_mat
    return world_transforms


def compute_world_positions(graph: KinematicGraph) -> dict[str, FloatArray]:
    """Retourne les positions monde 3D (x, y, z) de chaque noeud."""
    transforms = compute_world_transforms(graph)
    return {nid: mat[:3, 3].copy() for nid, mat in transforms.items()}


def compute_center_of_mass(
    graph: KinematicGraph,
    world_transforms: dict[str, FloatArray] | None = None,
) -> FloatArray:
    """Calcule le centre de masse pondere par mass_kg en coordonnees monde."""
    transforms = (
        world_transforms if world_transforms is not None else compute_world_transforms(graph)
    )
    total_mass = 0.0
    weighted_sum = np.zeros(3, dtype=np.float64)

    for node_id, node in graph.nodes.items():
        mass = float(node.mass_kg)
        if mass <= 0.0:
            continue
        mat = transforms[node_id]
        pos = mat[:3, 3]
        spec = node.proxy_geometry
        if spec.kind == "tapered_capsule":
            length = float(spec.params.get("length", 0.0))
            direction = normalize_vec(spec.params.get("direction", (0.0, -1.0, 0.0)))
            pos = pos + mat[:3, :3] @ (direction * (0.5 * length))
        elif spec.kind == "sculpted_loft":
            rings = spec.params.get("rings", [])
            if len(rings) >= 2:
                ys = [float(r[0]) for r in rings]
                mid_y = 0.5 * (min(ys) + max(ys))
                direction = normalize_vec(spec.params.get("direction", (0.0, 1.0, 0.0)))
                if float(np.linalg.norm(direction)) > 1e-8:
                    pos = pos + mat[:3, :3] @ (direction * mid_y)
        elif spec.kind == "head_landmarks":
            hh = float(spec.params.get("head_height", 0.22))
            pos = pos + mat[:3, :3] @ np.array([0.0, 0.5 * hh, 0.0], dtype=np.float64)
        elif spec.kind == "hand_mitten":
            scale = float(spec.params.get("scale", 1.0))
            pos = pos + mat[:3, :3] @ np.array([0.0, -0.07 * scale, 0.0], dtype=np.float64)
        weighted_sum += mass * pos
        total_mass += mass

    if total_mass <= 1e-12:
        root_mat = transforms[graph.schema.root_node_id]
        return root_mat[:3, 3].copy()
    return weighted_sum / total_mass
