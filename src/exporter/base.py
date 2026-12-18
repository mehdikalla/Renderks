"""src/exporter/base.py — Protocole BaseExporter pour l'export Ren'Py."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.schemas.contracts import ExportManifest, RenderResultMeta
from src.schemas.entity import EntitySchema
from src.schemas.project import ProjectSchema
from src.schemas.scene import SceneStateSchema


class BaseExporter(Protocol):
    """Protocole d'exportateur d'assets 2D et scripts vers un moteur cible."""

    name: str

    def export_scene(
        self,
        render_result: RenderResultMeta,
        scene: SceneStateSchema,
        project: ProjectSchema,
        project_dir: Path,
        entities: list[EntitySchema],
        camera_view_height_m: float | None = None,
    ) -> ExportManifest: ...
