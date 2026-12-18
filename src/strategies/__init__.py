"""src/strategies/__init__.py — Registre des workflows de haut niveau de Renderks."""

from collections.abc import Callable
from typing import Any

from src.strategies.project_init import run_init, run_status

STRATEGIES: dict[str, Callable[..., Any]] = {
    "init": run_init,
    "status": run_status,
}

__all__ = ["STRATEGIES", "run_init", "run_status"]
