"""src/core3d/procedural/builder.py — Registre RIG_TEMPLATES et assemblage de maillages poses."""

from __future__ import annotations

from collections.abc import Callable

import trimesh

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.procedural.primitives import build_proxy_mesh
from src.core3d.procedural.templates.humanoid import (
    build_humanoid_anime,
    build_humanoid_cartoon,
    build_humanoid_realistic,
)
from src.core3d.procedural.templates.props import (
    build_decor_stage,
    build_prop_articulated,
    build_prop_rigid,
)
from src.schemas.entity import MorphologicalParams
from src.schemas.kinematics import KinematicGraphSchema

RIG_TEMPLATES: dict[str, Callable[..., KinematicGraphSchema]] = {
    "humanoid_anime": build_humanoid_anime,
    "humanoid_cartoon": build_humanoid_cartoon,
    "humanoid_realistic": build_humanoid_realistic,
    "prop_rigid": build_prop_rigid,
    "prop_articulated": build_prop_articulated,
    "decor_stage": build_decor_stage,
}


def build_rig(
    template_id: str,
    graph_id: str,
    morphology: MorphologicalParams | None = None,
) -> KinematicGraphSchema:
    """Construit un KinematicGraphSchema deterministe a partir d'un template enregistre."""
    if template_id not in RIG_TEMPLATES:
        available = ", ".join(sorted(RIG_TEMPLATES))
        raise KeyError(
            f"Template de rig '{template_id}' introuvable. Disponibles : {available}."
        )
    builder_fn = RIG_TEMPLATES[template_id]
    return builder_fn(graph_id=graph_id, morphology=morphology)


def build_posed_meshes(graph: KinematicGraph) -> dict[str, trimesh.Trimesh]:
    """Genere les maillages proxy transformes en espace monde pour chaque noeud du graphe."""
    world_transforms = compute_world_transforms(graph)
    posed: dict[str, trimesh.Trimesh] = {}
    for node_id in graph.topo_order:
        node = graph.nodes[node_id]
        mesh = build_proxy_mesh(node.proxy_geometry)
        if mesh is None:
            continue
        mesh_copy = mesh.copy()
        mesh_copy.apply_transform(world_transforms[node_id])
        posed[node_id] = mesh_copy
    return posed
