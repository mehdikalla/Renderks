"""src/core3d/__init__.py — Noyau 3D deterministe (cinematique, rigs, IK, heuristiques)."""

from src.core3d.graph import (
    KinematicGraph,
    attach_child_graph_to_socket,
    clamp_joint_rotation,
    clamp_joint_translation,
    compute_center_of_mass,
    compute_socket_world_transform,
    compute_world_positions,
    compute_world_transforms,
)
from src.core3d.heuristics import (
    HEURISTIC_RULES,
    compute_renpy_camera,
    run_heuristics,
)
from src.core3d.ik import IK_SOLVERS, BaseIKSolver, IKConfig
from src.core3d.math import project_points_3d_to_2d
from src.core3d.procedural import RIG_TEMPLATES, build_posed_meshes, build_rig

__all__ = [
    "BaseIKSolver",
    "HEURISTIC_RULES",
    "IKConfig",
    "IK_SOLVERS",
    "KinematicGraph",
    "RIG_TEMPLATES",
    "attach_child_graph_to_socket",
    "build_posed_meshes",
    "build_rig",
    "clamp_joint_rotation",
    "clamp_joint_translation",
    "compute_center_of_mass",
    "compute_renpy_camera",
    "compute_socket_world_transform",
    "compute_world_positions",
    "compute_world_transforms",
    "project_points_3d_to_2d",
    "run_heuristics",
]
