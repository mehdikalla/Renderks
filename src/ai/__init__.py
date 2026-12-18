"""src/ai/__init__.py — Couche IA artistique (backends, conditionnement, detourage, intention)."""

from src.ai.backends import AI_BACKENDS, BaseArtisticPipeline, MockArtisticBackend

__all__ = ["AI_BACKENDS", "BaseArtisticPipeline", "MockArtisticBackend"]
