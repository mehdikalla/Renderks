"""src/strategies/__init__.py — Registre des workflows de haut niveau de Renderks."""

from collections.abc import Callable
from typing import Any

from src.strategies.project_init import run_init, run_status
from src.strategies.render_export import run_render_scene
from src.strategies.ui_sandbox import run_ui

STRATEGIES: dict[str, Callable[..., Any]] = {
    "init": run_init,
    "status": run_status,
    "render": run_render_scene,
    "ui": run_ui,
}

__all__ = ["STRATEGIES", "run_init", "run_render_scene", "run_status", "run_ui"]
