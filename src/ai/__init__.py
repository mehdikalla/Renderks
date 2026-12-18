"""src/ai/__init__.py — Couche IA artistique (backends, conditionnement, detourage)."""

from src.ai.backends import (
    AI_BACKENDS,
    BaseArtisticPipeline,
    DiffusersSDXLBackend,
    MockArtisticBackend,
)
from src.ai.conditioning import (
    RegionalConditioningPlan,
    RegionalMaskEntry,
    build_regional_conditioning_plan,
    build_regional_prompts_map,
    compose_concept_request,
    compose_render_request,
)
from src.ai.postprocess import (
    CUTOUT_REFINERS,
    build_trimap_from_alpha,
    refine_alpha_from_3d_mask,
)

__all__ = [
    "AI_BACKENDS",
    "BaseArtisticPipeline",
    "CUTOUT_REFINERS",
    "DiffusersSDXLBackend",
    "MockArtisticBackend",
    "RegionalConditioningPlan",
    "RegionalMaskEntry",
    "build_regional_conditioning_plan",
    "build_regional_prompts_map",
    "build_trimap_from_alpha",
    "compose_concept_request",
    "compose_render_request",
    "refine_alpha_from_3d_mask",
]
