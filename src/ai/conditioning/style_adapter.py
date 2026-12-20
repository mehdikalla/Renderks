"""src/ai/conditioning/style_adapter.py — Composition des requetes de rendu et concept."""

from __future__ import annotations

from pathlib import Path

from src.project.registry import EntityRegistry
from src.renderer.base import RenderMeshEntry
from src.schemas.config import AppConfig, PassType
from src.schemas.contracts import ConceptRequest, LoraEntry, RenderRequest
from src.schemas.entity import EntitySchema
from src.schemas.project import ProjectSchema
from src.schemas.scene import SceneStateSchema


def _resolve_part_prompt_for_tag(
    semantic_tag: str,
    part_prompts: dict[str, str],
) -> str | None:
    if semantic_tag in part_prompts and part_prompts[semantic_tag].strip():
        return part_prompts[semantic_tag].strip()
    best_text: str | None = None
    best_len = -1
    for part_key, text in part_prompts.items():
        clean = text.strip()
        if not clean:
            continue
        if semantic_tag.startswith(part_key) or part_key.startswith(semantic_tag):
            if len(part_key) > best_len:
                best_len = len(part_key)
                best_text = clean
    return best_text


def build_regional_prompts_map(
    meshes: list[RenderMeshEntry],
    entities_by_inst: dict[str, EntitySchema],
) -> dict[str, str]:
    """Associe chaque cle de maillage (ex: alice_0.head) a son prompt semantique."""
    mapping: dict[str, str] = {}
    for entry in meshes:
        inst_id = entry.key.split(".", 1)[0]
        entity = entities_by_inst.get(inst_id)
        if entity is None or not entity.semantic_part_prompts:
            continue
        matched = _resolve_part_prompt_for_tag(entry.semantic_tag, entity.semantic_part_prompts)
        if matched:
            mapping[entry.key] = matched
    return mapping


def compose_render_request(
    config: AppConfig,
    project: ProjectSchema,
    project_dir: Path,
    scene: SceneStateSchema,
    entities_by_inst: dict[str, EntitySchema],
    registry: EntityRegistry,
    pass_paths: dict[PassType, Path],
    segmentation_palette: dict[str, tuple[int, int, int]],
    regional_prompts: dict[str, str],
    width: int,
    height: int,
) -> RenderRequest:
    """Fusionne style projet, identite des entites et passes 3D en RenderRequest immuable."""
    prompt_parts = [project.global_style.positive_prompt]
    for ent in entities_by_inst.values():
        if ent.concept.prompt:
            prompt_parts.append(ent.concept.prompt)
    if scene.render_overrides.scene_prompt_delta:
        prompt_parts.append(scene.render_overrides.scene_prompt_delta)

    identity_refs: list[str] = []
    identity_weights: list[float] = []
    extra_loras: list[LoraEntry] = []
    for ent in entities_by_inst.values():
        ent_dir = registry.get_entity_dir(ent.entity_id)
        for rel_ref in (ent.canonical_refs.primary_image, ent.canonical_refs.face_crop_image):
            if rel_ref:
                candidate = ent_dir / rel_ref
                if candidate.is_file():
                    identity_refs.append(str(candidate))
                    identity_weights.append(ent.canonical_refs.ip_adapter_identity_weight)
        if ent.canonical_refs.identity_lora_path:
            raw_lora = ent.canonical_refs.identity_lora_path
            cand_ent = ent_dir / raw_lora
            cand_proj = project_dir / raw_lora
            if cand_ent.is_file():
                resolved_lora = str(cand_ent)
            elif cand_proj.is_file():
                resolved_lora = str(cand_proj)
            else:
                resolved_lora = raw_lora
            extra_loras.append(
                LoraEntry(
                    path=resolved_lora,
                    weight=ent.canonical_refs.identity_lora_weight,
                    adapter_name=f"id_{ent.entity_id}",
                )
            )

    style_refs = [
        str(project_dir / rel)
        for rel in project.global_style.style_ref_images
        if (project_dir / rel).is_file()
    ]

    lora_full: str | None = None
    if project.global_style.lora_path:
        candidate_lora = project_dir / project.global_style.lora_path
        lora_full = (
            str(candidate_lora)
            if candidate_lora.is_file()
            else project.global_style.lora_path
        )

    steps = (
        config.num_inference_steps
        if config.fast_dev_run
        else project.global_style.default_steps
    )
    cfg_scale = project.global_style.default_cfg
    id_weight = max(identity_weights) if identity_weights else 0.75

    return RenderRequest(
        scene_id=scene.scene_id,
        positive_prompt=", ".join(p.strip() for p in prompt_parts if p.strip()),
        negative_prompt=project.global_style.negative_prompt,
        steps=steps,
        guidance_scale=cfg_scale,
        seed=scene.render_seed,
        width=width,
        height=height,
        controlnet_weights=scene.render_overrides.controlnet_weights,
        style_ref_paths=style_refs,
        identity_ref_paths=identity_refs,
        ip_adapter_style_weight=project.global_style.ip_adapter_style_weight,
        ip_adapter_identity_weight=id_weight,
        pass_paths={k: str(v) for k, v in pass_paths.items()},
        lora_path=lora_full,
        lora_weight=project.global_style.lora_weight,
        extra_loras=extra_loras,
        cutout_mode=scene.render_overrides.cutout_mode,
        trimap_erode_px=config.trimap_erode_px,
        trimap_dilate_px=config.trimap_dilate_px,
        regional_prompts=regional_prompts,
        segmentation_palette=segmentation_palette,
    )


def compose_concept_request(
    config: AppConfig,
    project: ProjectSchema,
    project_dir: Path,
    entity: EntitySchema,
    entity_dir: Path,
    pass_paths: dict[PassType, Path],
    num_variations: int,
    width: int,
    height: int,
) -> ConceptRequest:
    """Construit une ConceptRequest pour generer le panel de variations d'une entite."""
    prompt_parts = [project.global_style.positive_prompt]
    if entity.concept.prompt:
        prompt_parts.append(entity.concept.prompt)
    for part_desc in entity.semantic_part_prompts.values():
        if part_desc.strip():
            prompt_parts.append(part_desc.strip())

    style_refs = [
        str(project_dir / rel)
        for rel in project.global_style.style_ref_images
        if (project_dir / rel).is_file()
    ]
    input_refs: list[str] = []
    for raw_ref in entity.concept.input_ref_images:
        p = Path(raw_ref)
        if p.is_file():
            input_refs.append(str(p))
        elif (entity_dir / raw_ref).is_file():
            input_refs.append(str(entity_dir / raw_ref))
        elif (project_dir / raw_ref).is_file():
            input_refs.append(str(project_dir / raw_ref))

    lora_full: str | None = None
    if project.global_style.lora_path:
        candidate_lora = project_dir / project.global_style.lora_path
        lora_full = (
            str(candidate_lora)
            if candidate_lora.is_file()
            else project.global_style.lora_path
        )

    steps = (
        config.num_inference_steps
        if config.fast_dev_run
        else project.global_style.default_steps
    )

    return ConceptRequest(
        entity_id=entity.entity_id,
        positive_prompt=", ".join(p.strip() for p in prompt_parts if p.strip()),
        negative_prompt=project.global_style.negative_prompt,
        num_variations=num_variations,
        base_seed=entity.concept.concept_seed,
        steps=steps,
        guidance_scale=project.global_style.default_cfg,
        width=width,
        height=height,
        style_ref_paths=style_refs,
        input_ref_paths=input_refs,
        ip_adapter_style_weight=project.global_style.ip_adapter_style_weight,
        lora_path=lora_full,
        lora_weight=project.global_style.lora_weight,
        pass_paths={k: str(v) for k, v in pass_paths.items()},
        controlnet_weights={"depth": 0.70, "normal": 0.50, "openpose": 0.55},
        cutout_mode=config.cutout_mode,
        trimap_erode_px=config.trimap_erode_px,
        trimap_dilate_px=config.trimap_dilate_px,
    )
