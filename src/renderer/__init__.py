"""src/renderer/__init__.py — Moteur de rendu des passes geometriques alignees."""

from src.renderer.base import (
    BasePassRenderer,
    PosedSceneSnapshot,
    RenderMeshEntry,
    RenderPassBundle,
)
from src.renderer.moderngl_backend import ModernGLPassRenderer
from src.renderer.openpose_pass import render_openpose_pass
from src.renderer.palette import assign_palette

RENDER_BACKENDS: dict[str, type[ModernGLPassRenderer]] = {
    "moderngl": ModernGLPassRenderer,
}

__all__ = [
    "BasePassRenderer",
    "ModernGLPassRenderer",
    "PosedSceneSnapshot",
    "RENDER_BACKENDS",
    "RenderMeshEntry",
    "RenderPassBundle",
    "assign_palette",
    "render_openpose_pass",
]
