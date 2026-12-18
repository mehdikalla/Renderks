"""src/strategies/pose_scene.py — Creation et validation deterministe d'etat de scene."""

from __future__ import annotations

from typing import Literal

from src.ai.intent import (
    apply_command_batch_to_scene,
    build_intent_context,
    compile_intent,
)
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.schemas import (
    AppConfig,
    CameraSpec,
    FramingPreset,
    RenderOverrides,
    RenpyExportMeta,
    SceneEntityInstance,
    SceneStateSchema,
    SocketAttachment,
)
from src.strategies.render_export import _load_entity_graph, pose_scene_graphs
from src.utils.logging_utils import log_info, log_warning


def run_pose_scene(
    config: AppConfig,
    project_id: str,
    scene_id: str,
    entity_id: str,
    image_tag: str | None = None,
    framing: FramingPreset = "bust",
    attach_prop_id: str | None = None,
    prompt_delta: str = "",
    render_seed: int | None = None,
    pose_prompt: str | None = None,
) -> SceneStateSchema:
    """Cree ou met a jour un SceneStateSchema valide par le noyau 3D deterministe."""
    manager = ProjectManager(config.projects_dir)
    manager.load_project(project_id)
    registry = EntityRegistry(manager, project_id)
    entity = registry.get_entity(entity_id)

    main_inst_id = f"{entity_id}_0"
    instances: list[SceneEntityInstance] = [
        SceneEntityInstance(instance_id=main_inst_id, entity_id=entity_id)
    ]

    if attach_prop_id is not None:
        registry.get_entity(attach_prop_id)
        instances.append(
            SceneEntityInstance(
                instance_id=f"{attach_prop_id}_0",
                entity_id=attach_prop_id,
                attachment=SocketAttachment(
                    parent_instance_id=main_inst_id,
                    socket_id="hand_r_grip",
                ),
            )
        )

    asset_role: Literal["character_sprite", "prop_sprite", "background"] = (
        "character_sprite"
        if entity.category == "character"
        else ("prop_sprite" if entity.category == "prop" else "background")
    )
    default_tag = f"{entity.renpy_meta.character_var or entity_id} {framing}".replace("-", "_")

    scene = SceneStateSchema(
        scene_id=scene_id,
        project_id=project_id,
        render_seed=config.seed if render_seed is None else render_seed,
        entities=instances,
        camera=CameraSpec(
            framing_preset=framing,
            target_instance_id=main_inst_id,
            resolution=(config.render_width, config.render_height),
        ),
        render_overrides=RenderOverrides(
            scene_prompt_delta=prompt_delta,
            cutout_mode=config.cutout_mode,
        ),
        renpy_export=RenpyExportMeta(
            asset_role=asset_role,
            image_tag=image_tag or default_tag,
            anchor_alignment=config.anchor_alignment,
        ),
    )

    if pose_prompt is not None and pose_prompt.strip():
        graph = _load_entity_graph(entity, registry)
        intent_ctx = build_intent_context(
            graph=graph,
            instance_id=main_inst_id,
            template_id=entity.rig_spec.template_id,
            height_m=entity.rig_spec.morphology.height_m,
            active_framing=framing,
        )
        batch = compile_intent(pose_prompt, intent_ctx, config)
        scene, intent_warnings = apply_command_batch_to_scene(
            scene=scene,
            batch=batch,
            graph=graph,
            height_m=entity.rig_spec.morphology.height_m,
            default_instance_id=main_inst_id,
        )
        for warn in intent_warnings:
            log_warning(f"[IntentCompiler] {warn}")

    # Validation deterministe immediate par core3d (IK + heuristiques + sockets)
    pose_scene_graphs(scene=scene, registry=registry, solver_name=config.ik_solver)

    scene_store = SceneStore(manager, project_id)
    saved = scene_store.save_scene(scene, entity_hashes=registry.get_entity_hashes())
    log_info(
        f"Scene '{saved.scene_id}' enregistree (cadrage={saved.camera.framing_preset}, "
        f"hash={saved.scene_hash[:18]}...)."
    )
    return saved
