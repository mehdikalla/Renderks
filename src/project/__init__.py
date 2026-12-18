"""src/project/__init__.py — Persistance projet, registre d'entites et dirty tracking."""

from src.project.hashing import (
    canonical_sha256,
    compute_entity_hash,
    compute_scene_hash,
    compute_style_hash,
    file_sha256,
)
from src.project.manager import ProjectManager
from src.project.registry import EntityRegistry
from src.project.scene_store import SceneStore

__all__ = [
    "EntityRegistry",
    "ProjectManager",
    "SceneStore",
    "canonical_sha256",
    "compute_entity_hash",
    "compute_scene_hash",
    "compute_style_hash",
    "file_sha256",
]
