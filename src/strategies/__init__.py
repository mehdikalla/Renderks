"""src/strategies/__init__.py — Registre des workflows de haut niveau de Renderks."""

from collections.abc import Callable
from typing import Any

from src.strategies.batch_rerender import run_batch_rerender
from src.strategies.entity_concept import run_concept_generate, run_concept_validate
from src.strategies.pose_scene import run_pose_scene
from src.strategies.project_init import run_init, run_status
from src.strategies.render_export import run_render_scene
from src.strategies.ui_sandbox import run_ui

STRATEGIES: dict[str, Callable[..., Any]] = {
    "init": run_init,
    "status": run_status,
    "concept_generate": run_concept_generate,
    "concept_validate": run_concept_validate,
    "pose": run_pose_scene,
    "render": run_render_scene,
    "batch": run_batch_rerender,
    "ui": run_ui,
}

__all__ = [
    "STRATEGIES",
    "run_batch_rerender",
    "run_concept_generate",
    "run_concept_validate",
    "run_init",
    "run_pose_scene",
    "run_render_scene",
    "run_status",
    "run_ui",
]
