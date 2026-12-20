"""src/ai/__init__.py — Couche IA artistique (backends, conditionnement, detourage)."""

from src.ai.backends import (
    AI_BACKENDS,
    BaseArtisticPipeline,
    DiffusersSDXLBackend,
    GeminiImageBackend,
    MockArtisticBackend,
    find_face_bbox_from_segmentation,
    make_ai_backend,
)
from src.ai.conditioning import (
    RegionalConditioningPlan,
    RegionalMaskEntry,
    build_regional_conditioning_plan,
    build_regional_prompts_map,
    compose_concept_request,
    compose_render_request,
)
from src.ai.intent import (
    INTENT_COMPILERS,
    POSE_PRESETS,
    BaseIntentCompiler,
    IntentContext,
    LLMIntentCompiler,
    RuleIntentCompiler,
    apply_command_batch_to_scene,
    build_intent_context,
    compile_intent,
    expand_pose_preset,
    validate_and_sanitize_batch,
)
from src.ai.postprocess import (
    CUTOUT_REFINERS,
    build_trimap_from_alpha,
    extract_alpha_from_solid_bg,
    refine_alpha_from_3d_mask,
)

__all__ = [
    "AI_BACKENDS",
    "BaseArtisticPipeline",
    "BaseIntentCompiler",
    "CUTOUT_REFINERS",
    "DiffusersSDXLBackend",
    "GeminiImageBackend",
    "INTENT_COMPILERS",
    "IntentContext",
    "LLMIntentCompiler",
    "MockArtisticBackend",
    "POSE_PRESETS",
    "RegionalConditioningPlan",
    "RegionalMaskEntry",
    "RuleIntentCompiler",
    "apply_command_batch_to_scene",
    "build_intent_context",
    "build_regional_conditioning_plan",
    "build_regional_prompts_map",
    "build_trimap_from_alpha",
    "compile_intent",
    "compose_concept_request",
    "compose_render_request",
    "expand_pose_preset",
    "extract_alpha_from_solid_bg",
    "find_face_bbox_from_segmentation",
    "make_ai_backend",
    "refine_alpha_from_3d_mask",
    "validate_and_sanitize_batch",
]
