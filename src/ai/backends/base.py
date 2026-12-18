"""src/ai/backends/base.py — Protocole BaseArtisticPipeline pour le rendu 2D."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.schemas.contracts import RenderRequest, RenderResultMeta


class BaseArtisticPipeline(Protocol):
    """Protocole de pipeline artistique IA (Diffusers ou Mock)."""

    name: str

    def render_scene(
        self,
        request: RenderRequest,
        output_path: Path,
    ) -> RenderResultMeta: ...
