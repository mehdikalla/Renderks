"""src/strategies/entity_concept.py — Creation d'entite : panel de variations et validation."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from src.ai.backends import AI_BACKENDS, BaseArtisticPipeline, DiffusersSDXLBackend
from src.ai.conditioning import compose_concept_request
from src.core3d import (
    KinematicGraph,
    build_posed_meshes,
    build_rig,
    compute_renpy_camera,
    compute_world_transforms,
    project_points_3d_to_2d,
)
from src.project import EntityRegistry, ProjectManager
from src.renderer import RENDER_BACKENDS, PosedSceneSnapshot, RenderMeshEntry
from src.schemas import (
    AppConfig,
    ConceptCandidate,
    EntityCategory,
    EntityConceptSpec,
    EntityRigSpec,
    EntitySchema,
    KinematicGraphSchema,
    MorphologicalParams,
    RenpyEntityMeta,
)
from src.utils.io_utils import ensure_dir, read_json, setup_run_paths, write_json_atomic
from src.utils.logging_utils import log_info


def _make_ai_backend(config: AppConfig) -> BaseArtisticPipeline:
    if config.ai_backend == "diffusers_sdxl":
        return DiffusersSDXLBackend(config=config)
    return AI_BACKENDS[config.ai_backend]()


def run_concept_generate(
    config: AppConfig,
    project_id: str,
    entity_id: str,
    display_name: str | None = None,
    category: EntityCategory = "character",
    template_id: str = "humanoid_anime",
    prompt: str = "",
    num_variations: int = 4,
    morphology: MorphologicalParams | None = None,
    input_ref_images: list[str] | None = None,
) -> tuple[EntitySchema, list[ConceptCandidate]]:
    """Enregistre un brouillon d'entite, genere ses passes neutres et son panel de styles."""
    manager = ProjectManager(config.projects_dir)
    project = manager.load_project(project_id)
    project_dir = manager.get_project_dir(project_id)
    registry = EntityRegistry(manager, project_id)

    morph = morphology or MorphologicalParams()
    char_var = entity_id.replace("-", "_") if category == "character" else None

    entity = EntitySchema(
        entity_id=entity_id,
        display_name=display_name or entity_id.replace("_", " ").title(),
        category=category,
        concept=EntityConceptSpec(
            prompt=prompt,
            input_ref_images=input_ref_images or [],
            concept_seed=config.seed,
        ),
        rig_spec=EntityRigSpec(
            template_id=template_id,
            graph_path="rig/graph.json",
            morphology=morph,
        ),
        renpy_meta=RenpyEntityMeta(character_var=char_var),
    )
    draft = registry.create_draft(entity)
    entity_dir = registry.get_entity_dir(entity_id)

    rig_schema = build_rig(template_id, f"{entity_id}_rig", morph)
    write_json_atomic(entity_dir / "rig" / "graph.json", rig_schema.model_dump(mode="json"))

    graph = KinematicGraph(rig_schema)
    resolution = (config.render_width, config.render_height)
    camera = compute_renpy_camera(graph, preset="full_body", resolution=resolution)
    posed = build_posed_meshes(graph)
    mesh_entries = [
        RenderMeshEntry(
            key=f"{entity_id}.{nid}",
            semantic_tag=graph.nodes[nid].semantic_tag,
            mesh=mesh,
        )
        for nid, mesh in posed.items()
    ]

    run_paths = setup_run_paths(Path(config.runs_dir), project_id, f"concept_{entity_id}")
    snapshot = PosedSceneSnapshot(
        scene_id=f"{entity_id}_concept",
        meshes=mesh_entries,
        graphs={entity_id: graph},
        camera=camera,
    )
    with RENDER_BACKENDS[config.render_backend](
        headless_backend=config.headless_backend
    ) as renderer:
        bundle = renderer.render(snapshot, passes=config.passes)
    pass_paths = bundle.save_to_dir(run_paths.passes_dir)

    concept_req = compose_concept_request(
        config=config,
        project=project,
        project_dir=project_dir,
        entity=draft,
        entity_dir=entity_dir,
        pass_paths=pass_paths,
        num_variations=num_variations,
        width=resolution[0],
        height=resolution[1],
    )
    ai_backend = _make_ai_backend(config)
    candidates = ai_backend.generate_variations(
        concept_req,
        output_dir=entity_dir / "concept_panel",
    )

    write_json_atomic(
        run_paths.logs_dir / "run_config.json",
        {
            "project_id": project_id,
            "entity_id": entity_id,
            "template_id": template_id,
            "candidates": [c.model_dump(mode="json") for c in candidates],
        },
    )
    log_info(
        f"Entite '{entity_id}' creee en brouillon avec {len(candidates)} variations dans "
        f"'{entity_dir / 'concept_panel'}'."
    )
    return draft, candidates


def run_concept_validate(
    config: AppConfig,
    project_id: str,
    entity_id: str,
    variation_id: str,
) -> EntitySchema:
    """Valide une variation du panel et enregistre la reference 2D canonique + decoupe visage."""
    manager = ProjectManager(config.projects_dir)
    registry = EntityRegistry(manager, project_id)
    entity = registry.get_entity(entity_id)
    entity_dir = registry.get_entity_dir(entity_id)

    src_var = entity_dir / "concept_panel" / f"{variation_id}.png"
    if not src_var.is_file():
        raise FileNotFoundError(
            f"Variation '{variation_id}' introuvable : '{src_var}'."
        )

    refs_dir = ensure_dir(entity_dir / "canonical_refs")
    front_path = refs_dir / "front.png"
    shutil.copy2(src_var, front_path)

    face_rel: str | None = None
    graph_file = entity_dir / entity.rig_spec.graph_path
    if entity.category == "character" and graph_file.is_file():
        rig_schema = KinematicGraphSchema.model_validate(read_json(graph_file))
        graph = KinematicGraph(rig_schema)
        if "head" in graph.nodes:
            with Image.open(front_path) as front_img:
                w, h = front_img.size
                cam = compute_renpy_camera(graph, preset="full_body", resolution=(w, h))
                head_mat = compute_world_transforms(graph)["head"]
                hh = float(graph.nodes["head"].proxy_geometry.params.get("head_height", 0.22))
                head_pts = np.asarray(
                    [
                        head_mat[:3, 3],
                        (head_mat @ np.array([0.0, hh, 0.0, 1.0], dtype=np.float64))[:3],
                    ],
                    dtype=np.float64,
                )
                pixels, _, _ = project_points_3d_to_2d(head_pts, cam)
                cx = int(round(float(0.5 * (pixels[0, 0] + pixels[1, 0]))))
                cy = int(round(float(0.5 * (pixels[0, 1] + pixels[1, 1]))))
                head_px_h = max(48, int(round(abs(float(pixels[0, 1] - pixels[1, 1])) * 1.8)))
                half = max(32, head_px_h // 2)
                x0 = max(0, cx - half)
                y0 = max(0, cy - half)
                x1 = min(w, cx + half)
                y1 = min(h, cy + half)
                if x1 > x0 + 8 and y1 > y0 + 8:
                    face_crop = front_img.crop((x0, y0, x1, y1))
                    face_path = refs_dir / "face_crop.png"
                    face_crop.save(face_path)
                    face_rel = "canonical_refs/face_crop.png"

    validated = registry.validate_entity(
        entity_id=entity_id,
        primary_image="canonical_refs/front.png",
        face_crop_image=face_rel,
        selected_variation_id=variation_id,
    )
    log_info(
        f"Entite '{entity_id}' validee avec '{variation_id}' -> "
        f"canonical_refs/front.png (face_crop={face_rel})."
    )
    return validated
