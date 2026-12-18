"""src/strategies/batch_rerender.py — Re-rendu batch des scenes obsoletes du projet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.project import EntityRegistry, ProjectManager, SceneStore
from src.schemas import AppConfig
from src.strategies.render_export import run_render_scene
from src.utils.io_utils import setup_run_paths, write_json_atomic
from src.utils.logging_utils import log_info


def run_batch_rerender(
    config: AppConfig,
    project_id: str,
    force_all: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-rend les scenes obsoletes (ou toutes si force_all) puis exporte vers Ren'Py."""
    manager = ProjectManager(config.projects_dir)
    project = manager.load_project(project_id)
    registry = EntityRegistry(manager, project_id)
    entity_hashes = registry.get_entity_hashes()
    scene_store = SceneStore(manager, project_id)

    all_scenes = scene_store.list_scenes()
    target_scenes = (
        all_scenes
        if force_all
        else scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
    )
    target_ids = [s.scene_id for s in target_scenes]

    if dry_run:
        log_info(
            f"[Dry-Run] Projet '{project_id}' : {len(target_ids)}/{len(all_scenes)} "
            f"scene(s) a re-rendre : {target_ids}"
        )
        return {
            "project_id": project_id,
            "style_version": project.global_style.style_version,
            "style_hash": project.global_style.style_hash,
            "total_scenes": len(all_scenes),
            "pending_scene_ids": target_ids,
            "rendered_scene_ids": [],
            "skipped_count": len(all_scenes) - len(target_ids),
            "dry_run": True,
        }

    rendered_ids: list[str] = []
    for scene_id in target_ids:
        run_render_scene(config=config, project_id=project_id, scene_id=scene_id)
        rendered_ids.append(scene_id)

    report: dict[str, Any] = {
        "project_id": project_id,
        "style_version": project.global_style.style_version,
        "style_hash": project.global_style.style_hash,
        "total_scenes": len(all_scenes),
        "rendered_scene_ids": rendered_ids,
        "skipped_count": len(all_scenes) - len(rendered_ids),
        "dry_run": False,
    }
    run_paths = setup_run_paths(Path(config.runs_dir), project_id, "batch")
    write_json_atomic(run_paths.logs_dir / "batch_report.json", report)
    log_info(
        f"Batch termine pour '{project_id}' : {len(rendered_ids)} scene(s) rendue(s), "
        f"{report['skipped_count']} deja a jour."
    )
    return report
