"""src/strategies/project_init.py — Strategies d'initialisation et d'etat de projet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.project.manager import ProjectManager
from src.project.registry import EntityRegistry
from src.project.scene_store import SceneStore
from src.schemas.config import AppConfig
from src.schemas.project import GlobalStyleSchema, ProjectSchema, RenpyTargetConfig
from src.utils.io_utils import setup_run_paths, write_json_atomic
from src.utils.logging_utils import log_info


def run_init(
    config: AppConfig,
    project_id: str,
    name: str | None = None,
    positive_prompt: str | None = None,
    negative_prompt: str | None = None,
    overwrite: bool = False,
) -> ProjectSchema:
    """Initialise un projet Renderks et journalise la configuration d'execution."""
    manager = ProjectManager(config.projects_dir)
    default_style = GlobalStyleSchema(
        default_ai_backend=config.ai_backend,
        default_steps=config.num_inference_steps,
        default_cfg=config.guidance_scale,
    )
    if positive_prompt is not None:
        default_style = default_style.model_copy(update={"positive_prompt": positive_prompt})
    if negative_prompt is not None:
        default_style = default_style.model_copy(update={"negative_prompt": negative_prompt})

    renpy_target = RenpyTargetConfig(
        canvas_width=config.canvas_width,
        canvas_height=config.canvas_height,
        image_format=config.image_format,
        pixels_per_meter=config.pixels_per_meter,
    )

    project = manager.init_project(
        project_id=project_id,
        name=name or project_id,
        global_style=default_style,
        renpy_target=renpy_target,
        overwrite=overwrite,
    )

    run_paths = setup_run_paths(Path(config.runs_dir), project_id, "init")
    write_json_atomic(
        run_paths.logs_dir / "run_config.json",
        {
            "app_config": config.model_dump(mode="json"),
            "project_id": project.project_id,
            "style_hash": project.global_style.style_hash,
        },
    )

    log_info(
        f"Projet '{project.project_id}' initialise dans '{manager.get_project_dir(project_id)}'."
    )
    log_info(
        f"Style v{project.global_style.style_version} | "
        f"hash={project.global_style.style_hash}"
    )
    return project


def run_status(config: AppConfig, project_id: str) -> dict[str, Any]:
    """Inspecte un projet existant, ses entites et ses scenes obsoletes."""
    manager = ProjectManager(config.projects_dir)
    project = manager.load_project(project_id)

    registry = EntityRegistry(manager, project_id)
    entities = registry.list_entities()
    entity_hashes = {e.entity_id: e.entity_hash for e in entities}

    scene_store = SceneStore(manager, project_id)
    scenes = scene_store.list_scenes()
    dirty_scenes = scene_store.find_dirty_scenes(
        current_style_hash=project.global_style.style_hash,
        current_entity_hashes=entity_hashes,
    )

    summary: dict[str, Any] = {
        "project_id": project.project_id,
        "name": project.name,
        "style_version": project.global_style.style_version,
        "style_hash": project.global_style.style_hash,
        "entity_count": len(entities),
        "validated_entities": sum(1 for e in entities if e.status == "validated"),
        "scene_count": len(scenes),
        "dirty_scene_ids": [s.scene_id for s in dirty_scenes],
    }

    log_info(
        f"Projet '{project.project_id}' ({project.name}) | "
        f"Style v{summary['style_version']} ({project.global_style.style_hash[:18]}...)"
    )
    log_info(
        f"Entites : {summary['entity_count']} total ({summary['validated_entities']} validees) | "
        f"Scenes : {summary['scene_count']} total ({len(dirty_scenes)} a re-rendre)"
    )
    return summary
