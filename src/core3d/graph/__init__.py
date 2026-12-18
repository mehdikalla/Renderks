"""src/core3d/graph/__init__.py — Graphe cinematique DAG, articulations, FK et sockets."""

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import (
    compute_center_of_mass,
    compute_world_positions,
    compute_world_transforms,
)
from src.core3d.graph.joints import (
    clamp_joint_rotation,
    clamp_joint_translation,
    joint_dof_axes,
)
from src.core3d.graph.sockets import (
    attach_child_graph_to_socket,
    compute_socket_world_transform,
    find_socket,
    validate_socket_attachment,
)

__all__ = [
    "KinematicGraph",
    "attach_child_graph_to_socket",
    "clamp_joint_rotation",
    "clamp_joint_translation",
    "compute_center_of_mass",
    "compute_socket_world_transform",
    "compute_world_positions",
    "compute_world_transforms",
    "find_socket",
    "joint_dof_axes",
    "validate_socket_attachment",
]
