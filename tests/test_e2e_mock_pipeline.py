"""tests/test_e2e_mock_pipeline.py — Test bout-en-bout CLI -> 3D -> Mock -> Export Ren'Py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

from main import main
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.schemas import (
    CameraSpec,
    EffectorTarget,
    EntityRigSpec,
    EntitySchema,
    MorphologicalParams,
    RenpyEntityMeta,
    RenpyExportMeta,
    SceneEntityInstance,
    SceneStateSchema,
    SocketAttachment,
)
from src.utils.io_utils import read_json


def test_e2e_mock_pipeline_cli_render_and_renpy_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projects_dir = tmp_path / "projects"
    runs_dir = tmp_path / "runs"

    monkeypatch.delitem(sys.modules, "torch", raising=False)

    # 1. Initialisation du projet via CLI
    rc_init = main(
        [
            "--mode",
            "init",
            "--project",
            "aethel",
            "--name",
            "Chronicles of Aethel",
            "--projects_dir",
            str(projects_dir),
            "--runs_dir",
            str(runs_dir),
            "--fast_dev_run",
        ]
    )
    assert rc_init == 0

    manager = ProjectManager(projects_dir)
    project = manager.load_project("aethel")
    registry = EntityRegistry(manager, "aethel")
    scene_store = SceneStore(manager, "aethel")

    # 2. Enregistrement d'un personnage nu + un accessoire
    alice = EntitySchema(
        entity_id="char_alice",
        display_name="Alice",
        category="character",
        rig_spec=EntityRigSpec(
            template_id="humanoid_anime",
            morphology=MorphologicalParams(
                height_m=1.66,
                outfit_silhouette_preset="none",
            ),
        ),
        renpy_meta=RenpyEntityMeta(character_var="alice", name_color="#4f86c6"),
    )
    katana = EntitySchema(
        entity_id="prop_katana",
        display_name="Katana",
        category="prop",
        rig_spec=EntityRigSpec(
            template_id="prop_rigid",
            morphology=MorphologicalParams(height_m=0.85),
        ),
    )
    registry.create_draft(alice)
    registry.create_draft(katana)
    entity_hashes = registry.get_entity_hashes()

    # 3. Creation d'une scene avec IK + socket attachment + cadrage bust
    scene = SceneStateSchema(
        scene_id="alice_katana_bust",
        project_id="aethel",
        entities=[
            SceneEntityInstance(
                instance_id="alice_0",
                entity_id="char_alice",
                ik_targets=[
                    EffectorTarget(
                        effector_node="hand_r",
                        kind="position",
                        target_position=(-0.14, 1.24, 0.30),
                    ),
                    EffectorTarget(
                        effector_node="head",
                        kind="look_at",
                        target_position=(0.25, 1.50, 1.40),
                    ),
                ],
            ),
            SceneEntityInstance(
                instance_id="katana_0",
                entity_id="prop_katana",
                attachment=SocketAttachment(
                    parent_instance_id="alice_0",
                    socket_id="hand_r_grip",
                ),
            ),
        ],
        camera=CameraSpec(
            framing_preset="bust",
            target_instance_id="alice_0",
            resolution=(512, 512),
        ),
        renpy_export=RenpyExportMeta(
            asset_role="character_sprite",
            image_tag="alice katana",
            anchor_alignment="bottom_center",
        ),
    )
    saved_scene = scene_store.save_scene(scene, entity_hashes=entity_hashes)

    # 4. Execution bout-en-bout via CLI --mode render --fast_dev_run
    rc_render = main(
        [
            "--mode",
            "render",
            "--project",
            "aethel",
            "--scene",
            "alice_katana_bust",
            "--projects_dir",
            str(projects_dir),
            "--runs_dir",
            str(runs_dir),
            "--fast_dev_run",
        ]
    )
    assert rc_render == 0
    assert "torch" not in sys.modules

    # 5. Verification des sorties : passes, sprite Ren'Py, .rpy, manifeste et dirty tracking
    export_root = projects_dir / "aethel" / "exports" / "renpy"
    sprite_path = export_root / "images" / "characters" / "alice_katana_bust.webp"
    assert sprite_path.is_file()
    with Image.open(sprite_path) as exported_img:
        assert exported_img.mode == "RGBA"
        alpha_extrema = exported_img.getchannel("A").getextrema()
        assert alpha_extrema[1] == 255

    chars_rpy = (export_root / "characters.rpy").read_text(encoding="utf-8")
    imgs_rpy = (export_root / "images_renderks.rpy").read_text(encoding="utf-8")
    assert 'define alice = Character("Alice"' in chars_rpy
    assert 'image alice katana = "images/characters/alice_katana_bust.webp"' in imgs_rpy

    manifest = read_json(export_root / "manifest_export.json")
    assert len(manifest["assets"]) == 1
    assert manifest["assets"][0]["scene_hash"] == saved_scene.scene_hash
    assert manifest["assets"][0]["style_hash"] == project.global_style.style_hash

    assert (
        scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
        == []
    )
