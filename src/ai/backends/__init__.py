"""src/ai/backends/__init__.py — Registre AI_BACKENDS des moteurs de rendu artistique."""

from src.ai.backends.base import BaseArtisticPipeline
from src.ai.backends.mock_backend import MockArtisticBackend

AI_BACKENDS: dict[str, type[BaseArtisticPipeline]] = {
    "mock": MockArtisticBackend,
}

__all__ = ["AI_BACKENDS", "BaseArtisticPipeline", "MockArtisticBackend"]
