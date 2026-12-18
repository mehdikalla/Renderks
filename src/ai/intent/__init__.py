"""src/ai/intent/__init__.py — Registre des compilateurs d'intention langage naturel -> 3D."""

from __future__ import annotations

import os

import httpx

from src.ai.intent.applier import apply_command_batch_to_scene
from src.ai.intent.base import (
    POSE_PRESETS,
    BaseIntentCompiler,
    IntentContext,
    build_intent_context,
    expand_pose_preset,
    validate_and_sanitize_batch,
)
from src.ai.intent.llm_compiler import LLMIntentCompiler
from src.ai.intent.rule_compiler import RuleIntentCompiler
from src.schemas import AppConfig, KinematicCommandBatch

INTENT_COMPILERS: dict[str, type[BaseIntentCompiler]] = {
    "rule": RuleIntentCompiler,
    "llm": LLMIntentCompiler,
}


def compile_intent(
    prompt: str,
    context: IntentContext,
    config: AppConfig,
    api_key: str | None = None,
    fallback_to_rule: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> KinematicCommandBatch:
    """Instancie le compilateur configure dans AppConfig et compile le prompt."""
    if config.intent_compiler == "rule":
        return RuleIntentCompiler().compile(prompt, context)

    if config.llm_provider == "gemini":
        model = config.gemini_model
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
    else:
        model = config.llm_model
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")

    compiler = LLMIntentCompiler(
        provider=config.llm_provider,
        model=model,
        api_key=resolved_key,
        base_url=config.llm_base_url,
        timeout_s=config.api_timeout_s,
        fallback_to_rule=fallback_to_rule,
        transport=transport,
    )
    return compiler.compile(prompt, context)


__all__ = [
    "INTENT_COMPILERS",
    "POSE_PRESETS",
    "BaseIntentCompiler",
    "IntentContext",
    "LLMIntentCompiler",
    "RuleIntentCompiler",
    "apply_command_batch_to_scene",
    "build_intent_context",
    "compile_intent",
    "expand_pose_preset",
    "validate_and_sanitize_batch",
]
