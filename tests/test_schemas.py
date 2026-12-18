"""tests/test_schemas.py — Tests unitaires des schemas Pydantic v2 et de la config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.schemas import (
    CameraSpec,
    EntitySchema,
    JointSpec,
    KinematicGraphSchema,
    KinematicNodeSchema,
    RenpyExportMeta,
    SceneEntityInstance,
    SceneStateSchema,
    load_app_config,
)


def _node(node_id: str, parent_id: str | None) -> KinematicNodeSchema:
    return KinematicNodeSchema(
        node_id=node_id,
        parent_id=parent_id,
        semantic_tag=f"part.{node_id}",
    )


def test_load_app_config_yaml_and_cli_overrides(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "seed: 123",
                "render_width: 1024",
                "render_height: 1024",
                "num_inference_steps: 28",
                "unknown_legacy_param: 999",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_app_config(
        yaml_path=cfg_file,
        cli_overrides={"seed": 77, "fast_dev_run": True},
    )
    captured = capsys.readouterr()

    assert "[AVERTISSEMENT]" in captured.out
    assert "unknown_legacy_param" in captured.out
    assert cfg.seed == 77
    assert cfg.fast_dev_run is True
    assert cfg.ai_backend == "mock"
    assert cfg.render_width == 512
    assert cfg.render_height == 512
    assert cfg.num_inference_steps == 4


def test_kinematic_graph_valid_dag() -> None:
    graph = KinematicGraphSchema(
        graph_id="valid_rig",
        root_node_id="pelvis",
        nodes=[
            _node("pelvis", None),
            _node("spine", "pelvis"),
            _node("head", "spine"),
            _node("arm_l", "spine"),
        ],
    )
    assert len(graph.nodes) == 4


def test_kinematic_graph_rejects_root_cycle() -> None:
    with pytest.raises(ValidationError, match="parent_id = None|Cycle|Auto-boucle"):
        KinematicGraphSchema(
            graph_id="root_cycle",
            root_node_id="pelvis",
            nodes=[
                _node("pelvis", "spine"),
                _node("spine", "pelvis"),
            ],
        )


def test_kinematic_graph_rejects_disconnected_cycle() -> None:
    with pytest.raises(ValidationError, match="Cycle detecte"):
        KinematicGraphSchema(
            graph_id="disconnected_cycle",
            root_node_id="pelvis",
            nodes=[
                _node("pelvis", None),
                _node("iso_a", "iso_b"),
                _node("iso_b", "iso_a"),
            ],
        )


def test_kinematic_graph_rejects_missing_parent_and_duplicate_id() -> None:
    with pytest.raises(ValidationError, match="parent inexistant"):
        KinematicGraphSchema(
            graph_id="missing_parent",
            root_node_id="pelvis",
            nodes=[
                _node("pelvis", None),
                _node("hand", "ghost_forearm"),
            ],
        )

    with pytest.raises(ValidationError, match="duplique"):
        KinematicGraphSchema(
            graph_id="dup_node",
            root_node_id="pelvis",
            nodes=[
                _node("pelvis", None),
                _node("pelvis", None),
            ],
        )


def test_joint_spec_rejects_invalid_bounds_and_zero_quaternion() -> None:
    with pytest.raises(ValidationError, match="Bornes invalides"):
        JointSpec(type="REVOLUTE", angle_bounds_rad=(1.0, -1.0))

    with pytest.raises(ValidationError, match="quaternion"):
        JointSpec(type="FREE", rest_rotation_xyzw=(0.0, 0.0, 0.0, 0.0))


def test_camera_spec_rejects_invalid_clip_planes() -> None:
    with pytest.raises(ValidationError, match="far"):
        CameraSpec(near=2.0, far=2.0)

    with pytest.raises(ValidationError, match="far"):
        CameraSpec(near=5.0, far=1.0)


def test_entity_schema_slug_and_unclothed_preset_default() -> None:
    entity = EntitySchema(entity_id="char_alice", display_name="Alice")
    assert entity.rig_spec.morphology.outfit_silhouette_preset == "none"

    with pytest.raises(ValidationError):
        EntitySchema(entity_id="Invalid Slug!", display_name="Bad")


def test_scene_state_json_roundtrip() -> None:
    scene = SceneStateSchema(
        scene_id="alice_bust_01",
        project_id="demo_project",
        entities=[
            SceneEntityInstance(instance_id="alice_0", entity_id="char_alice"),
        ],
        renpy_export=RenpyExportMeta(image_tag="alice neutral"),
    )
    payload: dict[str, Any] = scene.model_dump(mode="json")
    restored = SceneStateSchema.model_validate(payload)
    assert restored == scene
