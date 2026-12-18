"""tests/test_project_hashing.py — Tests persistance, hashing SHA-256 et CLI Jalon 1."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from main import main
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.schemas import EntitySchema, RenpyExportMeta, SceneEntityInstance, SceneStateSchema


def test_project_manager_lifecycle_and_style_versioning(tmp_path: Path) -> None:
    manager = ProjectManager(tmp_path / "projects")
    project = manager.init_project(project_id="aethel", name="Chronicles of Aethel")

    assert manager.project_exists("aethel")
    assert manager.list_projects() == ["aethel"]
    assert project.global_style.style_version == 1
    assert project.global_style.style_hash.startswith("sha256:")

    with pytest.raises(FileExistsError):
        manager.init_project(project_id="aethel", name="Duplicate")

    # Idempotence : meme valeur -> meme version et meme hash
    same_project = manager.update_style(
        "aethel",
        positive_prompt=project.global_style.positive_prompt,
    )
    assert same_project.global_style.style_version == 1
    assert same_project.global_style.style_hash == project.global_style.style_hash

    # Changement de style -> incrementation de version et nouveau hash
    updated = manager.update_style("aethel", positive_prompt="watercolor illustration, soft ink")
    assert updated.global_style.style_version == 2
    assert updated.global_style.style_hash != project.global_style.style_hash

    loaded = manager.load_project("aethel")
    assert loaded.global_style.style_version == 2


def test_entity_registry_draft_validate_filter_and_delete(tmp_path: Path) -> None:
    manager = ProjectManager(tmp_path / "projects")
    manager.init_project(project_id="aethel", name="Aethel")
    registry = EntityRegistry(manager, "aethel")

    alice = EntitySchema(entity_id="char_alice", display_name="Alice", category="character")
    sword = EntitySchema(entity_id="prop_sword", display_name="Sword", category="prop")

    draft_alice = registry.create_draft(alice)
    assert draft_alice.status == "draft"
    assert draft_alice.entity_hash.startswith("sha256:")

    with pytest.raises(FileExistsError):
        registry.create_draft(alice)

    registry.create_draft(sword)
    validated_alice = registry.validate_entity(
        entity_id="char_alice",
        primary_image="canonical_refs/front.png",
        face_crop_image="canonical_refs/face_crop.png",
        selected_variation_id="var_02",
    )
    assert validated_alice.status == "validated"
    assert validated_alice.entity_hash != draft_alice.entity_hash

    assert [e.entity_id for e in registry.list_entities(category="character")] == ["char_alice"]
    assert [e.entity_id for e in registry.list_entities(status="draft")] == ["prop_sword"]
    assert [e.entity_id for e in registry.list_entities(status="validated")] == ["char_alice"]

    registry.delete_entity("prop_sword")
    assert [e.entity_id for e in registry.list_entities()] == ["char_alice"]
    assert manager.load_project("aethel").entity_ids == ["char_alice"]


def test_scene_store_dirty_tracking(tmp_path: Path) -> None:
    manager = ProjectManager(tmp_path / "projects")
    project = manager.init_project(project_id="aethel", name="Aethel")
    registry = EntityRegistry(manager, "aethel")
    registry.create_draft(EntitySchema(entity_id="char_alice", display_name="Alice"))

    scene_store = SceneStore(manager, "aethel")
    entity_hashes = registry.get_entity_hashes()

    scene = SceneStateSchema(
        scene_id="alice_scene_01",
        project_id="aethel",
        entities=[SceneEntityInstance(instance_id="alice_0", entity_id="char_alice")],
        renpy_export=RenpyExportMeta(image_tag="alice neutral"),
    )
    saved = scene_store.save_scene(scene, entity_hashes=entity_hashes)
    assert saved.scene_hash.startswith("sha256:")

    # Non rendue -> dirty
    dirty = scene_store.find_dirty_scenes(
        current_style_hash=project.global_style.style_hash,
        current_entity_hashes=entity_hashes,
    )
    assert [s.scene_id for s in dirty] == ["alice_scene_01"]

    # Apres rendu -> propre
    scene_store.mark_rendered(
        "alice_scene_01",
        style_hash=project.global_style.style_hash,
        entity_hashes=entity_hashes,
    )
    assert (
        scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
        == []
    )

    # Changement du style global -> dirty
    updated_proj = manager.update_style("aethel", positive_prompt="oil painting, dramatic light")
    dirty_after_style = scene_store.find_dirty_scenes(
        current_style_hash=updated_proj.global_style.style_hash,
        current_entity_hashes=entity_hashes,
    )
    assert [s.scene_id for s in dirty_after_style] == ["alice_scene_01"]

    # Retour au style precedent mais entite modifiee -> dirty
    registry.validate_entity("char_alice", primary_image="canonical_refs/front.png")
    new_entity_hashes = registry.get_entity_hashes()
    dirty_after_entity = scene_store.find_dirty_scenes(
        current_style_hash=project.global_style.style_hash,
        current_entity_hashes=new_entity_hashes,
    )
    assert [s.scene_id for s in dirty_after_entity] == ["alice_scene_01"]


def test_cli_init_and_status_without_importing_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projects_dir = tmp_path / "projects"
    runs_dir = tmp_path / "runs"

    # Garantit la verification d'absence d'import torch si pas encore charge
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    rc_init = main(
        [
            "--mode",
            "init",
            "--project",
            "vn_demo",
            "--name",
            "VN Demo",
            "--projects_dir",
            str(projects_dir),
            "--runs_dir",
            str(runs_dir),
            "--fast_dev_run",
        ]
    )
    assert rc_init == 0
    assert (projects_dir / "vn_demo" / "project.yaml").is_file()

    rc_status = main(
        [
            "--mode",
            "status",
            "--project",
            "vn_demo",
            "--projects_dir",
            str(projects_dir),
            "--runs_dir",
            str(runs_dir),
        ]
    )
    assert rc_status == 0
    assert "torch" not in sys.modules
