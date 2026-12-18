"""src/strategies/render_export.py — Pipeline complet Pose 3D -> Passes -> IA -> Export Ren'Py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.ai.backends import AI_BACKENDS
from src.core3d import (
    IK_SOLVERS,
    IKConfig,
    KinematicGraph,
    attach_child_graph_to_socket,
    build_posed_meshes,
    build_rig,
    compute_renpy_camera,
    run_heuristics,
)
from src.exporter import EXPORTERS
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.renderer import RENDER_BACKENDS, PosedSceneSnapshot, RenderMeshEntry
from src.schemas import (
    AppConfig,
    CameraSpec,
    EntitySchema,
    ExportManifest,
    IKSolverType,
    KinematicGraphSchema,
    RenderRequest,
    RenderResultMeta,
    SceneStateSchema,
)
from src.utils.io_utils import read_json, setup_run_paths, write_json_atomic
from src.utils.logging_utils import log_info, log_warning
from src.utils.memory_profiler import make_profiler


def _load_entity_graph(entity: EntitySchema, registry: EntityRegistry) -> KinematicGraph:
    graph_file = registry.get_entity_dir(entity.entity_id) / entity.rig_spec.graph_path
    if graph_file.is_file():
        schema = KinematicGraphSchema.model_validate(read_json(graph_file))
    else:
        schema = build_rig(
            entity.rig_spec.template_id,
            f"{entity.entity_id}_rig",
            entity.rig_spec.morphology,
        )
    return KinematicGraph(schema)


def pose_scene_graphs(
    scene: SceneStateSchema,
    registry: EntityRegistry,
    solver_name: IKSolverType = "dls",
) -> tuple[dict[str, KinematicGraph], dict[str, EntitySchema], CameraSpec, list[RenderMeshEntry]]:
    """Instancie, pose (FK/IK + heuristiques + sockets) et extrait les maillages monde."""
    graphs: dict[str, KinematicGraph] = {}
    entities_by_inst: dict[str, EntitySchema] = {}
    solver = IK_SOLVERS[solver_name]()

    for inst in scene.entities:
        entity = registry.get_entity(inst.entity_id)
        entities_by_inst[inst.instance_id] = entity
        graph = _load_entity_graph(entity, registry)

        if inst.attachment is None:
            graph.set_root_transform(inst.world_root_translation, inst.world_root_rotation_xyzw)

        for node_id, quat_xyzw in inst.fk_overrides.items():
            graph.set_joint_rotation(node_id, quat_xyzw, clamp=True)

        if inst.ik_targets:
            cfg = IKConfig(
                damping=graph.schema.heuristics.ik_damping,
                max_iters=graph.schema.heuristics.ik_max_iters,
                nullspace_gain=graph.schema.heuristics.ik_nullspace_gain,
            )
            solver.solve(graph, inst.ik_targets, config=cfg)

        if inst.attachment is None:
            report = run_heuristics(graph)
            for issue in report.issues:
                if issue.severity in ("warning", "error"):
                    log_warning(f"[{inst.instance_id}] {issue.rule_name}: {issue.message}")

        graphs[inst.instance_id] = graph

    # Attachement des instances enfants dans leurs sockets parents
    for inst in scene.entities:
        if inst.attachment is None:
            continue
        parent_graph = graphs[inst.attachment.parent_instance_id]
        child_graph = graphs[inst.instance_id]
        attach_child_graph_to_socket(
            parent_graph,
            inst.attachment.socket_id,
            child_graph,
            child_category=entities_by_inst[inst.instance_id].category,
        )

    camera = scene.camera
    if (
        camera.framing_preset != "custom"
        and camera.target_instance_id is not None
        and camera.target_instance_id in graphs
    ):
        camera = compute_renpy_camera(
            graphs[camera.target_instance_id],
            preset=camera.framing_preset,
            resolution=camera.resolution,
            fov_y_deg=camera.fov_y_deg,
            target_instance_id=camera.target_instance_id,
        )

    meshes: list[RenderMeshEntry] = []
    for inst in scene.entities:
        graph = graphs[inst.instance_id]
        posed = build_posed_meshes(graph)
        for node_id, mesh in posed.items():
            meshes.append(
                RenderMeshEntry(
                    key=f"{inst.instance_id}.{node_id}",
                    semantic_tag=graph.nodes[node_id].semantic_tag,
                    mesh=mesh,
                )
            )

    return graphs, entities_by_inst, camera, meshes


def run_render_scene(
    config: AppConfig,
    project_id: str,
    scene_id: str,
) -> tuple[RenderResultMeta, ExportManifest]:
    """Execute le pipeline complet pour une scene : 3D -> Passes -> IA -> Export Ren'Py."""
    if config.ai_backend not in AI_BACKENDS:
        raise NotImplementedError(
            f"Le backend IA '{config.ai_backend}' sera implemente au Jalon 4. "
            "Utilisez --fast_dev_run ou --ai_backend mock."
        )

    manager = ProjectManager(config.projects_dir)
    project = manager.load_project(project_id)
    project_dir = manager.get_project_dir(project_id)
    registry = EntityRegistry(manager, project_id)
    scene_store = SceneStore(manager, project_id)
    scene = scene_store.load_scene(scene_id)
    all_entities = registry.list_entities()
    entity_hashes = {e.entity_id: e.entity_hash for e in all_entities}

    run_paths = setup_run_paths(Path(config.runs_dir), project_id, f"render_{scene_id}")

    with make_profiler(
        run_paths.logs_dir,
        tag=f"render_{scene_id}",
        device=config.device,
        enabled=config.profiler,
    ):
        graphs, entities_by_inst, camera, meshes = pose_scene_graphs(
            scene=scene,
            registry=registry,
            solver_name=config.ik_solver,
        )
        if config.fast_dev_run:
            camera = camera.model_copy(
                update={
                    "resolution": (
                        min(camera.resolution[0], config.render_width),
                        min(camera.resolution[1], config.render_height),
                    )
                }
            )

        snapshot = PosedSceneSnapshot(
            scene_id=scene.scene_id,
            meshes=meshes,
            graphs=graphs,
            camera=camera,
        )
        with RENDER_BACKENDS[config.render_backend](
            headless_backend=config.headless_backend
        ) as renderer:
            bundle = renderer.render(snapshot, passes=config.passes)
        pass_paths = bundle.save_to_dir(run_paths.passes_dir)
        log_info(
            f"Passes 3D enregistrees dans '{run_paths.passes_dir}' ({len(pass_paths)} passes)."
        )

        prompt_parts = [project.global_style.positive_prompt]
        for ent in entities_by_inst.values():
            if ent.concept.prompt:
                prompt_parts.append(ent.concept.prompt)
        if scene.render_overrides.scene_prompt_delta:
            prompt_parts.append(scene.render_overrides.scene_prompt_delta)

        identity_refs: list[str] = []
        for ent in entities_by_inst.values():
            if ent.canonical_refs.primary_image:
                ent_dir = registry.get_entity_dir(ent.entity_id)
                candidate = ent_dir / ent.canonical_refs.primary_image
                if candidate.is_file():
                    identity_refs.append(str(candidate))

        style_refs = [
            str(project_dir / rel)
            for rel in project.global_style.style_ref_images
            if (project_dir / rel).is_file()
        ]

        render_req = RenderRequest(
            scene_id=scene.scene_id,
            positive_prompt=", ".join(p for p in prompt_parts if p),
            negative_prompt=project.global_style.negative_prompt,
            steps=config.num_inference_steps,
            guidance_scale=config.guidance_scale,
            seed=scene.render_seed,
            width=camera.resolution[0],
            height=camera.resolution[1],
            controlnet_weights=scene.render_overrides.controlnet_weights,
            style_ref_paths=style_refs,
            identity_ref_paths=identity_refs,
            ip_adapter_style_weight=project.global_style.ip_adapter_style_weight,
            pass_paths={k: str(v) for k, v in pass_paths.items()},
        )

        raw_rgba_path = run_paths.outputs_dir / f"{scene.scene_id}_rgba.png"
        ai_pipeline = AI_BACKENDS[config.ai_backend]()
        render_result = ai_pipeline.render_scene(render_req, output_path=raw_rgba_path)

        cam_dist = float(np.linalg.norm(np.array(camera.position) - np.array(camera.look_at)))
        view_height_m = 2.0 * cam_dist * math.tan(math.radians(camera.fov_y_deg) * 0.5)

        exporter = EXPORTERS["renpy"]()
        manifest = exporter.export_scene(
            render_result=render_result,
            scene=scene,
            project=project,
            project_dir=project_dir,
            entities=all_entities,
            camera_view_height_m=view_height_m,
        )

        scene_store.mark_rendered(
            scene_id=scene.scene_id,
            style_hash=project.global_style.style_hash,
            entity_hashes=entity_hashes,
        )

    write_json_atomic(
        run_paths.logs_dir / "run_config.json",
        {
            "app_config": config.model_dump(mode="json"),
            "project_id": project_id,
            "scene_id": scene_id,
            "render_result": render_result.model_dump(mode="json"),
        },
    )
    log_info(
        f"Scene '{scene_id}' rendue ({render_result.backend_name}) et exportee vers "
        f"'{project_dir / project.renpy_target.output_dir}'."
    )
    return render_result, manifest
