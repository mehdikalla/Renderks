"""src/ai/backends/__init__.py — Registre AI_BACKENDS des moteurs de rendu artistique."""

from src.ai.backends.base import BaseArtisticPipeline
from src.ai.backends.diffusers_sdxl import (
    DiffusersSDXLBackend,
    blend_patch_with_feather,
    find_face_bbox_from_segmentation,
)
from src.ai.backends.gemini_image import GeminiImageBackend
from src.ai.backends.mock_backend import MockArtisticBackend
from src.schemas.config import AppConfig

AI_BACKENDS: dict[str, type[BaseArtisticPipeline]] = {
    "diffusers_sdxl": DiffusersSDXLBackend,
    "gemini_image": GeminiImageBackend,
    "mock": MockArtisticBackend,
}


def make_ai_backend(config: AppConfig) -> BaseArtisticPipeline:
    """Instancie le backend artistique configure dans AppConfig."""
    if config.ai_backend == "diffusers_sdxl":
        return DiffusersSDXLBackend(config=config)
    if config.ai_backend == "gemini_image":
        return GeminiImageBackend(config=config)
    return AI_BACKENDS[config.ai_backend]()


__all__ = [
    "AI_BACKENDS",
    "BaseArtisticPipeline",
    "DiffusersSDXLBackend",
    "GeminiImageBackend",
    "MockArtisticBackend",
    "blend_patch_with_feather",
    "find_face_bbox_from_segmentation",
    "make_ai_backend",
]
