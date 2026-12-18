"""src/core3d/graph/sockets.py — Gestion des sockets d'attachement entre graphes."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.math.transforms import compose_se3, decompose_se3
from src.schemas.entity import EntityCategory
from src.schemas.kinematics import SocketSpec

FloatArray = NDArray[np.float64]


def find_socket(graph: KinematicGraph, socket_id: str) -> tuple[str, SocketSpec]:
    """Recherche un socket par identifiant dans les noeuds du graphe."""
    for node_id, node in graph.nodes.items():
        for socket in node.sockets:
            if socket.socket_id == socket_id:
                return node_id, socket
    raise KeyError(f"Socket '{socket_id}' introuvable dans le graphe '{graph.schema.graph_id}'.")


def compute_socket_world_transform(
    graph: KinematicGraph,
    socket_id: str,
    world_transforms: dict[str, FloatArray] | None = None,
) -> FloatArray:
    """Calcule la matrice SE(3) monde 4x4 d'un socket."""
    node_id, socket = find_socket(graph, socket_id)
    transforms = (
        world_transforms if world_transforms is not None else compute_world_transforms(graph)
    )
    socket_local = compose_se3(socket.local_translation, socket.local_rotation_xyzw)
    return np.asarray(transforms[node_id] @ socket_local, dtype=np.float64)


def validate_socket_attachment(socket: SocketSpec, child_category: EntityCategory) -> None:
    """Verifie qu'une categorie d'entite est autorisee par le socket cible."""
    if child_category not in socket.allowed_categories:
        raise ValueError(
            f"Categorie '{child_category}' refusee par le socket '{socket.socket_id}' "
            f"(autorisees : {socket.allowed_categories})."
        )


def attach_child_graph_to_socket(
    parent_graph: KinematicGraph,
    socket_id: str,
    child_graph: KinematicGraph,
    child_category: EntityCategory = "prop",
) -> FloatArray:
    """Aligne la racine d'un graphe enfant sur le repere monde d'un socket parent."""
    _, socket = find_socket(parent_graph, socket_id)
    validate_socket_attachment(socket, child_category)
    socket_world = compute_socket_world_transform(parent_graph, socket_id)
    t, q = decompose_se3(socket_world)
    child_graph.set_root_transform(t, q)
    return socket_world
