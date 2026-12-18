"""src/core3d/procedural/templates/__init__.py — Templates de rigs proceduraux."""

from src.core3d.procedural.templates.humanoid import (
    build_humanoid_anime,
    build_humanoid_realistic,
)
from src.core3d.procedural.templates.props import (
    build_decor_stage,
    build_prop_articulated,
    build_prop_rigid,
)

__all__ = [
    "build_decor_stage",
    "build_humanoid_anime",
    "build_humanoid_realistic",
    "build_prop_articulated",
    "build_prop_rigid",
]
