"""src/ui/workspace_bridge.py — Passerelle UI entre Viewport 3D et pipelines Projet/IA/Ren'Py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.core3d import KinematicGraph, build_rig, compute_renpy_camera
from src.core3d.math.transforms import decompose_se3
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.renderer import (
    RENDER_BACKENDS,
    PosedSceneSnapshot,
    RenderMeshEntry,
    RenderPassBundle,
)
from src.schemas import (
    AIBackendType,
    AppConfig,
    CameraSpec,
    ConceptCandidate,
    CutoutModeType,
    EffectorTarget,
    EntityCategory,
    EntityRigSpec,
    EntitySchema,
    ExportManifest,
    FramingPreset,
    GlobalStyleSchema,
    KinematicGraphSchema,
    MorphologicalParams,
    ProjectSchema,
    QuatXYZW,
    RenderOverrides,
    RenderResultMeta,
    RenpyEntityMeta,
    RenpyExportMeta,
    RenpyTargetConfig,
    SceneEntityInstance,
    SceneStateSchema,
    SocketAttachment,
)
from src.strategies.batch_rerender import run_batch_rerender
from src.strategies.entity_concept import run_concept_generate, run_concept_validate
from src.strategies.render_export import run_render_scene
from src.ui.controller import PhysicsSandboxController, ViewportSnapshot
from src.ui.preview_utils import (
    compose_concept_panel_grid,
    compose_passes_contact_sheet,
    composite_rgba_on_checkerboard,
)
from src.utils.io_utils import read_json, write_json_atomic

UInt8Array = NDArray[np.uint8]


def _category_for_template(template_id: str) -> EntityCategory:
    if template_id.startswith("prop"):
        return "prop"
    if template_id.startswith("decor"):
        return "decor"
    return "character"


class WorkspaceBridge:
    """Connecte le viewport Viser aux workflows Projet, Concept, Rendu IA et Batch."""

    def __init__(self, config: AppConfig, controller: PhysicsSandboxController) -> None:
        self.config = config
        self.controller = controller
        self.manager = ProjectManager(config.projects_dir)
        self.active_project_id: str | None = (
            config.active_project
            if config.active_project and self.manager.project_exists(config.active_project)
            else None
        )
        self.active_entity_id: str | None = None
        self.active_scene_id: str | None = None
        self.active_framing: FramingPreset = "bust"

    def _effective_config(
        self,
        ai_backend: AIBackendType | None = None,
        cutout_mode: CutoutModeType | None = None,
        fast_dev_run: bool | None = None,
    ) -> AppConfig:
        updates: dict[str, Any] = {}
        if ai_backend is not None:
            updates["ai_backend"] = ai_backend
        if cutout_mode is not None:
            updates["cutout_mode"] = cutout_mode
        if fast_dev_run is not None:
            updates["fast_dev_run"] = fast_dev_run
        cfg = self.config.model_copy(update=updates)
        if cfg.fast_dev_run and ai_backend != "gemini_image":
            cfg = cfg.model_copy(
                update={
                    "ai_backend": "mock",
                    "render_width": min(cfg.render_width, 512),
                    "render_height": min(cfg.render_height, 512),
                    "num_inference_steps": min(cfg.num_inference_steps, 4),
                }
            )
        return cfg

    def list_projects(self) -> list[str]:
        """Liste les identifiants des projets presents dans projects_dir."""
        return self.manager.list_projects()

    def get_active_project(self) -> ProjectSchema | None:
        """Retourne le projet actif s'il existe sur disque."""
        if not self.active_project_id or not self.manager.project_exists(self.active_project_id):
            return None
        return self.manager.load_project(self.active_project_id)

    def _ensure_active_project(self) -> ProjectSchema:
        proj = self.get_active_project()
        if proj is not None:
            return proj
        return self.create_or_load_project("sandbox_demo", name="Sandbox Demo")

    def create_or_load_project(
        self,
        project_id: str,
        name: str | None = None,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
    ) -> ProjectSchema:
        """Charge un projet existant ou l'initialise s'il n'existe pas encore."""
        clean_id = project_id.strip()
        if self.manager.project_exists(clean_id):
            project = self.manager.load_project(clean_id)
        else:
            style = GlobalStyleSchema(
                default_ai_backend=self.config.ai_backend,
                default_steps=self.config.num_inference_steps,
                default_cfg=self.config.guidance_scale,
            )
            if positive_prompt is not None and positive_prompt.strip():
                style = style.model_copy(update={"positive_prompt": positive_prompt.strip()})
            if negative_prompt is not None and negative_prompt.strip():
                style = style.model_copy(update={"negative_prompt": negative_prompt.strip()})
            renpy_target = RenpyTargetConfig(
                canvas_width=self.config.canvas_width,
                canvas_height=self.config.canvas_height,
                image_format=self.config.image_format,
                pixels_per_meter=self.config.pixels_per_meter,
            )
            project = self.manager.init_project(
                project_id=clean_id,
                name=(name.strip() if name and name.strip() else clean_id),
                global_style=style,
                renpy_target=renpy_target,
            )
        self.active_project_id = project.project_id
        self.active_entity_id = project.entity_ids[0] if project.entity_ids else None
        self.active_scene_id = None
        return project

    def update_project_style(
        self,
        positive_prompt: str,
        negative_prompt: str,
    ) -> ProjectSchema:
        """Met a jour le style global du projet actif et recalcule son hash."""
        project = self._ensure_active_project()
        updated = self.manager.update_style(
            project.project_id,
            positive_prompt=positive_prompt.strip(),
            negative_prompt=negative_prompt.strip(),
        )
        return updated

    def list_entities(self) -> list[EntitySchema]:
        """Retourne les entites enregistrees dans le projet actif."""
        project = self.get_active_project()
        if project is None:
            return []
        return EntityRegistry(self.manager, project.project_id).list_entities()

    def generate_entity_concept(
        self,
        entity_id: str,
        display_name: str,
        category: EntityCategory,
        prompt: str,
        num_variations: int = 4,
        ai_backend: AIBackendType | None = None,
        fast_dev_run: bool = True,
    ) -> tuple[EntitySchema, list[ConceptCandidate], UInt8Array]:
        """Genere un panel de variations de style pour une entite depuis le proxy courant."""
        project = self._ensure_active_project()
        clean_eid = entity_id.strip()
        registry = EntityRegistry(self.manager, project.project_id)
        if any(e.entity_id == clean_eid for e in registry.list_entities()):
            registry.delete_entity(clean_eid)

        eff_cfg = self._effective_config(ai_backend=ai_backend, fast_dev_run=fast_dev_run)
        draft, candidates = run_concept_generate(
            config=eff_cfg,
            project_id=project.project_id,
            entity_id=clean_eid,
            display_name=display_name.strip() or clean_eid,
            category=category,
            template_id=self.controller.template_id,
            prompt=prompt.strip(),
            num_variations=num_variations,
            morphology=self.controller.morphology,
        )
        self.active_entity_id = draft.entity_id
        grid_rgb = compose_concept_panel_grid(
            [(c.variation_id, Path(c.image_path)) for c in candidates]
        )
        return draft, candidates, grid_rgb

    def validate_entity_concept(
        self,
        entity_id: str,
        variation_id: str,
    ) -> tuple[EntitySchema, UInt8Array | None]:
        """Valide une variation et renvoie un apercu RGB du face_crop / ref canonique."""
        project = self._ensure_active_project()
        validated = run_concept_validate(
            config=self.config,
            project_id=project.project_id,
            entity_id=entity_id.strip(),
            variation_id=variation_id.strip(),
        )
        self.active_entity_id = validated.entity_id
        registry = EntityRegistry(self.manager, project.project_id)
        entity_dir = registry.get_entity_dir(validated.entity_id)

        preview_rel = (
            validated.canonical_refs.face_crop_image or validated.canonical_refs.primary_image
        )
        preview_rgb: UInt8Array | None = None
        if preview_rel and (entity_dir / preview_rel).is_file():
            with Image.open(entity_dir / preview_rel) as img:
                preview_rgb = composite_rgba_on_checkerboard(img, max_size=260, cell_px=10)
        return validated, preview_rgb

    def load_entity_into_viewport(self, entity_id: str) -> ViewportSnapshot:
        """Charge le rig d'une entite du projet dans le viewport 3D interactif."""
        project = self._ensure_active_project()
        registry = EntityRegistry(self.manager, project.project_id)
        entity = registry.get_entity(entity_id.strip())
        snap = self.controller.load_template(
            template_id=entity.rig_spec.template_id,
            morphology=entity.rig_spec.morphology,
        )
        graph_file = registry.get_entity_dir(entity.entity_id) / entity.rig_spec.graph_path
        if graph_file.is_file():
            schema = KinematicGraphSchema.model_validate(read_json(graph_file))
            self.controller.graph = KinematicGraph(schema)
            self.controller._init_default_effectors()
            self.controller._run_active_heuristics()
            snap = self.controller.build_snapshot()
        self.active_entity_id = entity.entity_id
        return snap

    def list_scenes(self) -> list[SceneStateSchema]:
        """Liste les scenes JSON enregistrees dans le projet actif."""
        project = self.get_active_project()
        if project is None:
            return []
        return SceneStore(self.manager, project.project_id).list_scenes()

    def _ensure_entity_for_viewport(
        self,
        project: ProjectSchema,
        registry: EntityRegistry,
    ) -> EntitySchema:
        if self.active_entity_id and any(
            e.entity_id == self.active_entity_id for e in registry.list_entities()
        ):
            return registry.get_entity(self.active_entity_id)

        default_eid = "char_sandbox"
        if any(e.entity_id == default_eid for e in registry.list_entities()):
            self.active_entity_id = default_eid
            return registry.get_entity(default_eid)

        cat = _category_for_template(self.controller.template_id)
        entity = EntitySchema(
            entity_id=default_eid,
            display_name="Sandbox Character",
            category=cat,
            rig_spec=EntityRigSpec(
                template_id=self.controller.template_id,
                graph_path="rig/graph.json",
                morphology=self.controller.morphology,
            ),
            renpy_meta=RenpyEntityMeta(character_var="sandbox" if cat == "character" else None),
        )
        created = registry.create_draft(entity)
        ent_dir = registry.get_entity_dir(created.entity_id)
        write_json_atomic(
            ent_dir / "rig" / "graph.json",
            self.controller.graph.schema.model_dump(mode="json"),
        )
        self.active_entity_id = created.entity_id
        return created

    def save_viewport_as_scene(
        self,
        scene_id: str,
        image_tag: str,
        framing: FramingPreset,
        prompt_delta: str = "",
        cutout_mode: CutoutModeType = "trimap_matting",
        render_seed: int | None = None,
    ) -> SceneStateSchema:
        """Sauvegarde la pose exacte du viewport 3D dans scenes/<scene_id>.json."""
        project = self._ensure_active_project()
        registry = EntityRegistry(self.manager, project.project_id)
        main_entity = self._ensure_entity_for_viewport(project, registry)

        root_t, root_q = decompose_se3(self.controller.graph.world_root_transform)
        fk_overrides: dict[str, QuatXYZW] = {}
        for nid, q in self.controller.graph.local_rotations.items():
            if float(np.linalg.norm(q[:3])) > 1e-5 or abs(1.0 - abs(float(q[3]))) > 1e-6:
                fk_overrides[nid] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

        ik_targets: list[EffectorTarget] = []
        for eff in self.controller.effectors.values():
            if not eff.enabled:
                continue
            pole: tuple[float, float, float] | None = None
            if eff.node_id == "hand_r":
                pole = (-0.35, 1.0, -0.15)
            elif eff.node_id == "hand_l":
                pole = (0.35, 1.0, -0.15)
            ik_targets.append(
                EffectorTarget(
                    effector_node=eff.node_id,
                    kind=eff.kind,
                    target_position=eff.target_position,
                    pole_vector=pole,
                    weight=0.8 if eff.kind == "look_at" else 1.0,
                )
            )

        main_inst_id = f"{main_entity.entity_id}_0"
        instances: list[SceneEntityInstance] = [
            SceneEntityInstance(
                instance_id=main_inst_id,
                entity_id=main_entity.entity_id,
                world_root_translation=(float(root_t[0]), float(root_t[1]), float(root_t[2])),
                world_root_rotation_xyzw=(
                    float(root_q[0]),
                    float(root_q[1]),
                    float(root_q[2]),
                    float(root_q[3]),
                ),
                fk_overrides=fk_overrides,
                ik_targets=ik_targets,
            )
        ]

        if self.controller.attach_prop_enabled and self.controller._has_socket("hand_r_grip"):
            prop_eid = "prop_sandbox"
            if not any(e.entity_id == prop_eid for e in registry.list_entities()):
                prop_entity = EntitySchema(
                    entity_id=prop_eid,
                    display_name="Sandbox Prop",
                    category="prop",
                    rig_spec=EntityRigSpec(
                        template_id="prop_rigid",
                        graph_path="rig/graph.json",
                        morphology=MorphologicalParams(height_m=0.85),
                    ),
                )
                registry.create_draft(prop_entity)
                prop_dir = registry.get_entity_dir(prop_eid)
                write_json_atomic(
                    prop_dir / "rig" / "graph.json",
                    build_rig("prop_rigid", f"{prop_eid}_rig").model_dump(mode="json"),
                )
            instances.append(
                SceneEntityInstance(
                    instance_id="prop_sandbox_0",
                    entity_id=prop_eid,
                    attachment=SocketAttachment(
                        parent_instance_id=main_inst_id,
                        socket_id="hand_r_grip",
                    ),
                )
            )

        role: Literal["character_sprite", "prop_sprite", "background"] = (
            "character_sprite"
            if main_entity.category == "character"
            else ("prop_sprite" if main_entity.category == "prop" else "background")
        )
        clean_sid = scene_id.strip()
        tag = image_tag.strip() or f"{main_entity.entity_id} {framing}"

        scene = SceneStateSchema(
            scene_id=clean_sid,
            project_id=project.project_id,
            render_seed=self.config.seed if render_seed is None else render_seed,
            entities=instances,
            camera=CameraSpec(
                framing_preset=framing,
                target_instance_id=main_inst_id,
                resolution=(self.config.render_width, self.config.render_height),
            ),
            render_overrides=RenderOverrides(
                scene_prompt_delta=prompt_delta.strip(),
                cutout_mode=cutout_mode,
            ),
            renpy_export=RenpyExportMeta(
                asset_role=role,
                image_tag=tag,
                anchor_alignment=self.config.anchor_alignment,
            ),
        )
        saved = SceneStore(self.manager, project.project_id).save_scene(
            scene,
            entity_hashes=registry.get_entity_hashes(),
        )
        self.active_scene_id = saved.scene_id
        self.active_framing = framing
        return saved

    def load_scene_into_viewport(self, scene_id: str) -> ViewportSnapshot:
        """Recharge une scene JSON sauvegardee dans le viewport 3D."""
        project = self._ensure_active_project()
        scene = SceneStore(self.manager, project.project_id).load_scene(scene_id.strip())
        if not scene.entities:
            raise ValueError(f"La scene '{scene_id}' ne contient aucune entite.")

        primary = next((e for e in scene.entities if e.attachment is None), scene.entities[0])
        self.load_entity_into_viewport(primary.entity_id)

        self.controller.graph.reset_pose()
        self.controller.graph.set_root_transform(
            primary.world_root_translation,
            primary.world_root_rotation_xyzw,
        )
        for nid, quat_xyzw in primary.fk_overrides.items():
            if nid in self.controller.graph.nodes:
                self.controller.graph.set_joint_rotation(nid, quat_xyzw, clamp=True)

        self.controller._init_default_effectors()
        for tgt in primary.ik_targets:
            if tgt.effector_node in self.controller.effectors:
                eff = self.controller.effectors[tgt.effector_node]
                eff.enabled = True
                eff.target_position = tgt.target_position

        has_prop = any(
            e.attachment is not None and e.attachment.socket_id == "hand_r_grip"
            for e in scene.entities
        )
        self.controller.attach_prop_enabled = has_prop
        self.controller.attached_prop = (
            KinematicGraph(build_rig("prop_rigid", "sandbox_prop")) if has_prop else None
        )

        self.controller._solve_enabled_effectors()
        self.controller._run_active_heuristics()
        self.active_scene_id = scene.scene_id
        self.active_framing = scene.camera.framing_preset
        return self.controller.build_snapshot()

    def render_live_passes_preview(
        self,
        framing: FramingPreset | None = None,
        resolution: tuple[int, int] = (256, 256),
    ) -> tuple[RenderPassBundle, UInt8Array]:
        """Rend a la volee les 6 passes ModernGL de la pose courante et retourne la planche."""
        used_framing = framing or self.active_framing
        self.active_framing = used_framing
        snap = self.controller.build_snapshot()

        entries: list[RenderMeshEntry] = []
        for nid, (mesh, _) in snap.meshes.items():
            entries.append(
                RenderMeshEntry(
                    key=f"viewport.{nid}",
                    semantic_tag=self.controller.graph.nodes[nid].semantic_tag,
                    mesh=mesh,
                )
            )
        for pid, (pmesh, _) in snap.attached_prop_meshes.items():
            entries.append(
                RenderMeshEntry(
                    key=f"viewport.{pid}",
                    semantic_tag="prop.attached",
                    mesh=pmesh,
                )
            )

        graphs: dict[str, KinematicGraph] = {"viewport": self.controller.graph}
        if self.controller.attach_prop_enabled and self.controller.attached_prop is not None:
            graphs["viewport_prop"] = self.controller.attached_prop

        cam = compute_renpy_camera(
            self.controller.graph,
            preset=used_framing,
            resolution=resolution,
        )
        posed_snap = PosedSceneSnapshot(
            scene_id="viewport_live",
            meshes=entries,
            graphs=graphs,
            camera=cam,
        )
        with RENDER_BACKENDS[self.config.render_backend](
            headless_backend=self.config.headless_backend
        ) as renderer:
            bundle = renderer.render(
                posed_snap,
                passes=("depth", "normal", "segmentation", "alpha", "openpose", "crease"),
            )
        sheet = compose_passes_contact_sheet(bundle)
        return bundle, sheet

    def render_and_export_current_scene(
        self,
        scene_id: str,
        image_tag: str,
        framing: FramingPreset,
        prompt_delta: str = "",
        ai_backend: AIBackendType = "mock",
        cutout_mode: CutoutModeType = "trimap_matting",
        fast_dev_run: bool = True,
    ) -> tuple[RenderResultMeta, ExportManifest, UInt8Array, str]:
        """Sauvegarde la pose, lance le rendu 2D + detourage + export Ren'Py complet."""
        saved_scene = self.save_viewport_as_scene(
            scene_id=scene_id,
            image_tag=image_tag,
            framing=framing,
            prompt_delta=prompt_delta,
            cutout_mode=cutout_mode,
        )
        eff_cfg = self._effective_config(
            ai_backend=ai_backend,
            cutout_mode=cutout_mode,
            fast_dev_run=fast_dev_run,
        )
        render_res, manifest = run_render_scene(
            config=eff_cfg,
            project_id=saved_scene.project_id,
            scene_id=saved_scene.scene_id,
        )

        project = self.manager.load_project(saved_scene.project_id)
        project_dir = self.manager.get_project_dir(saved_scene.project_id)
        export_root = project_dir / project.renpy_target.output_dir

        sprite_entry = next(
            (a for a in manifest.assets if a.scene_id == saved_scene.scene_id),
            None,
        )
        sprite_path = (
            export_root / sprite_entry.sprite_rel_path
            if sprite_entry is not None
            else Path(render_res.output_rgba_path)
        )
        with Image.open(sprite_path) as img:
            preview_rgb = composite_rgba_on_checkerboard(img, max_size=360, cell_px=12)

        rpy_path = export_root / "images_renderks.rpy"
        rpy_text = rpy_path.read_text(encoding="utf-8") if rpy_path.is_file() else ""
        return render_res, manifest, preview_rgb, rpy_text

    def run_project_batch_rerender(
        self,
        ai_backend: AIBackendType = "mock",
        cutout_mode: CutoutModeType = "trimap_matting",
        fast_dev_run: bool = True,
        force_all: bool = False,
    ) -> dict[str, Any]:
        """Re-rend en batch les scenes obsoletes du projet actif."""
        project = self._ensure_active_project()
        eff_cfg = self._effective_config(
            ai_backend=ai_backend,
            cutout_mode=cutout_mode,
            fast_dev_run=fast_dev_run,
        )
        return run_batch_rerender(
            config=eff_cfg,
            project_id=project.project_id,
            force_all=force_all,
            dry_run=False,
        )

    def get_project_status_markdown(self) -> str:
        """Genere un resume Markdown de l'etat du projet actif et des scenes obsoletes."""
        project = self.get_active_project()
        if project is None:
            return (
                "**Aucun projet actif.** Utilisez *Creer / Charger projet* "
                "(un projet `sandbox_demo` sera cree automatiquement au besoin)."
            )

        registry = EntityRegistry(self.manager, project.project_id)
        entities = registry.list_entities()
        entity_hashes = {e.entity_id: e.entity_hash for e in entities}
        validated_count = sum(1 for e in entities if e.status == "validated")

        scene_store = SceneStore(self.manager, project.project_id)
        scenes = scene_store.list_scenes()
        dirty = scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
        dirty_ids = [s.scene_id for s in dirty]

        return "\n\n".join(
            [
                (
                    f"**Projet actif** : `{project.project_id}` ({project.name}) | "
                    f"**Style v{project.global_style.style_version}** "
                    f"(`{project.global_style.style_hash[:16]}...`)"
                ),
                (
                    f"**Entites** : {len(entities)} ({validated_count} validees) | "
                    f"**Scenes** : {len(scenes)} | **A re-rendre** : {len(dirty_ids)}"
                ),
                (
                    f"**Scenes obsoletes** : `{', '.join(dirty_ids)}`"
                    if dirty_ids
                    else "**Scenes obsoletes** : aucune."
                ),
            ]
        )
