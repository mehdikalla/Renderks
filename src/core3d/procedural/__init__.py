"""src/core3d/procedural/__init__.py — Constructeur procedural de rigs et primitives proxy."""

from src.core3d.procedural.builder import RIG_TEMPLATES, build_posed_meshes, build_rig
from src.core3d.procedural.primitives import (
    build_hand_mitten_mesh,
    build_head_landmarks_mesh,
    build_proxy_mesh,
    build_tapered_capsule,
)

__all__ = [
    "RIG_TEMPLATES",
    "build_hand_mitten_mesh",
    "build_head_landmarks_mesh",
    "build_posed_meshes",
    "build_proxy_mesh",
    "build_rig",
    "build_tapered_capsule",
]
