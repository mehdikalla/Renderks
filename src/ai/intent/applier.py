"""src/ai/intent/applier.py — Application de KinematicCommandBatch a SceneStateSchema."""

from __future__ import annotations

from typing import Literal

from src.ai.intent.base import expand_pose_preset, validate_and_sanitize_batch
from src.core3d import KinematicGraph
from src.schemas import (
    EffectorTarget,
    KinematicCommandBatch,
    SceneEntityInstance,
    SceneStateSchema,
)


def _upsert_effector(targets: list[EffectorTarget], new_target: EffectorTarget) -> None:
    for idx, existing in enumerate(targets):
        if existing.effector_node == new_target.effector_node and existing.kind == new_target.kind:
            targets[idx] = new_target
            return
    targets.append(new_target)


def apply_command_batch_to_scene(
    scene: SceneStateSchema,
    batch: KinematicCommandBatch,
    graph: KinematicGraph,
    height_m: float = 1.68,
    default_instance_id: str | None = None,
) -> tuple[SceneStateSchema, list[str]]:
    """Valide et applique un lot de commandes cinematiques sur une copie de SceneStateSchema."""
    sanitized, warnings = validate_and_sanitize_batch(batch, graph)

    entities = [inst.model_copy(deep=True) for inst in scene.entities]
    entities_by_id: dict[str, SceneEntityInstance] = {
        inst.instance_id: inst for inst in entities
    }
    camera = scene.camera.model_copy(deep=True)
    render_overrides = scene.render_overrides.model_copy(deep=True)

    def _resolve_target(cmd_instance_id: str) -> SceneEntityInstance | None:
        if cmd_instance_id in entities_by_id:
            return entities_by_id[cmd_instance_id]
        if default_instance_id is not None and default_instance_id in entities_by_id:
            return entities_by_id[default_instance_id]
        return entities[0] if entities else None

    for cmd in sanitized.commands:
        target_inst = _resolve_target(cmd.instance_id)

        if cmd.action == "apply_pose_preset":
            if target_inst is None:
                warnings.append("apply_pose_preset ignore : aucune instance dans la scene.")
                continue
            preset_name = str(cmd.preset_name)
            if preset_name == "neutral":
                target_inst.ik_targets = []
                target_inst.fk_overrides = {}
            else:
                expanded = expand_pose_preset(preset_name, height_m, target_inst.instance_id)
                for sub_cmd in expanded:
                    if sub_cmd.node_id is None or sub_cmd.node_id not in graph.nodes:
                        continue
                    if sub_cmd.target_position is None:
                        continue
                    eff_kind: Literal["position", "look_at"] = (
                        "look_at" if sub_cmd.action == "set_look_at" else "position"
                    )
                    _upsert_effector(
                        target_inst.ik_targets,
                        EffectorTarget(
                            effector_node=sub_cmd.node_id,
                            kind=eff_kind,
                            target_position=sub_cmd.target_position,
                            pole_vector=sub_cmd.pole_vector,
                            weight=0.8 if eff_kind == "look_at" else 1.0,
                        ),
                    )

        elif cmd.action == "set_ik_target":
            if target_inst is None or cmd.node_id is None or cmd.target_position is None:
                continue
            _upsert_effector(
                target_inst.ik_targets,
                EffectorTarget(
                    effector_node=cmd.node_id,
                    kind="position",
                    target_position=cmd.target_position,
                    pole_vector=cmd.pole_vector,
                    weight=1.0,
                ),
            )

        elif cmd.action == "set_look_at":
            if target_inst is None or cmd.node_id is None or cmd.target_position is None:
                continue
            _upsert_effector(
                target_inst.ik_targets,
                EffectorTarget(
                    effector_node=cmd.node_id,
                    kind="look_at",
                    target_position=cmd.target_position,
                    weight=0.8,
                ),
            )

        elif cmd.action == "set_fk_rotation":
            if (
                target_inst is None
                or cmd.node_id is None
                or cmd.target_rotation_xyzw is None
            ):
                continue
            target_inst.fk_overrides[cmd.node_id] = cmd.target_rotation_xyzw

        elif cmd.action == "set_framing":
            if cmd.framing_preset is not None:
                camera = camera.model_copy(update={"framing_preset": cmd.framing_preset})

        elif cmd.action == "set_expression":
            if target_inst is None or cmd.expression_tag is None:
                continue
            tag = cmd.expression_tag.strip().lower()
            target_inst.expression_tag = tag
            delta = render_overrides.scene_prompt_delta.strip()
            tag_token = f"{tag} expression"
            if tag not in delta.lower():
                updated_delta = f"{delta}, {tag_token}" if delta else tag_token
                render_overrides = render_overrides.model_copy(
                    update={"scene_prompt_delta": updated_delta}
                )

        elif cmd.action == "attach_socket":
            if target_inst is None or cmd.socket_id is None:
                continue
            has_child = any(
                other.attachment is not None
                and other.attachment.parent_instance_id == target_inst.instance_id
                and other.attachment.socket_id == cmd.socket_id
                for other in entities
            )
            if not has_child:
                warnings.append(
                    f"Socket '{cmd.socket_id}' valide sur '{target_inst.instance_id}', "
                    "mais aucun accessoire du registre n'est attache au niveau scene."
                )

    updated = scene.model_copy(
        update={
            "entities": entities,
            "camera": camera,
            "render_overrides": render_overrides,
        }
    )
    return updated, warnings
