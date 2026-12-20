"""src/api/studio_service.py — Orchestrateur thread-safe du studio web Renderks."""

from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.ai.intent import build_intent_context, compile_intent
from src.api.schemas import (
    BatchRerenderRequest,
    ChatMessage,
    ChatPromptRequest,
    ChatPromptResponse,
    ConceptGenerationResponse,
    CreateEntityConceptRequest,
    CreateProjectRequest,
    FileTreeNode,
    PassesPreviewRequest,
    PassesPreviewResponse,
    ProjectSummary,
    RenderSceneRequest,
    RenderSceneResponse,
    SaveSceneRequest,
    TestLLMRequest,
    UpdateEntityLoraRequest,
    UpdateStyleRequest,
    ValidateConceptResponse,
    ViewportCameraDTO,
    ViewportEffectorDTO,
    ViewportMeshDTO,
    ViewportSocketDTO,
    ViewportStateDTO,
)
from src.api.settings_store import (
    AppSettingsUpdate,
    AppSettingsView,
    ConnectionTestResult,
    SettingsStore,
)
from src.api.tree_service import build_project_tree, resolve_safe_project_file
from src.core3d.math.transforms import decompose_se3
from src.project import EntityRegistry, SceneStore
from src.schemas import (
    AppConfig,
    EntitySchema,
    FramingPreset,
    ProjectSchema,
    SceneStateSchema,
)
from src.strategies.entity_concept import run_concept_generate
from src.ui.controller import (
    BalanceMode,
    PhysicsSandboxController,
    SolverName,
    ViewportSnapshot,
)
from src.ui.preview_utils import compose_concept_panel_grid
from src.ui.workspace_bridge import WorkspaceBridge

UInt8Array = NDArray[np.uint8]

_VALID_FRAMINGS: tuple[FramingPreset, ...] = (
    "custom",
    "closeup",
    "bust",
    "waist",
    "full_body",
    "three_quarter",
)


def _rgb_array_to_data_url(rgb: UInt8Array) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class StudioService:
    """Facade thread-safe unifiant projets, concepts, scenes, 3D, chat et reglages."""

    def __init__(
        self,
        config: AppConfig | None = None,
        config_path: Path = Path("config.yaml"),
        env_path: Path = Path(".env"),
        initial_template: str = "humanoid_anime",
    ) -> None:
        self._lock = threading.RLock()
        self.settings_store = SettingsStore(config_path=config_path, env_path=env_path)
        self.settings_store.load_env(override=False)

        active_cfg = config or self.settings_store.load_config()
        self.controller = PhysicsSandboxController(template_id=initial_template)
        self.controller.solver_name = active_cfg.ik_solver
        self.controller.set_heuristics_flags(
            grounding=active_cfg.grounding_enabled,
            balance=active_cfg.balance_enabled,
            collision=active_cfg.collision_enabled,
        )
        self.bridge = WorkspaceBridge(config=active_cfg, controller=self.controller)
        self._chat_histories: dict[str, list[ChatMessage]] = {}

    # ------------------------------------------------------------------
    # Reglages API & Configuration
    # ------------------------------------------------------------------
    def get_settings_view(self) -> AppSettingsView:
        """Retourne les parametres non-sensibles et l'etat masque des secrets."""
        with self._lock:
            return self.settings_store.get_settings_view(self.bridge.config)

    def update_settings(self, patch: AppSettingsUpdate) -> AppSettingsView:
        """Met a jour config.yaml / .env et synchronise bridge & controleur 3D."""
        with self._lock:
            new_cfg, view = self.settings_store.update_settings(patch)
            self.bridge.config = new_cfg
            self.controller.solver_name = new_cfg.ik_solver
            self.controller.set_heuristics_flags(
                grounding=new_cfg.grounding_enabled,
                balance=new_cfg.balance_enabled,
                collision=new_cfg.collision_enabled,
            )
            return view

    def test_llm_connection(
        self,
        req: TestLLMRequest | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> ConnectionTestResult:
        """Teste la connexion vers le fournisseur LLM configure."""
        with self._lock:
            return self.settings_store.test_llm_connection(
                provider=req.provider if req else None,
                model=req.model if req else None,
                base_url=req.base_url if req else None,
                transport=transport,
            )

    # ------------------------------------------------------------------
    # Projets, Style & Arborescence
    # ------------------------------------------------------------------
    def _build_project_summary(self, project_id: str) -> ProjectSummary:
        project = self.bridge.manager.load_project(project_id)
        registry = EntityRegistry(self.bridge.manager, project_id)
        entities = registry.list_entities()
        entity_hashes = {e.entity_id: e.entity_hash for e in entities}
        validated_count = sum(1 for e in entities if e.status == "validated")

        scene_store = SceneStore(self.bridge.manager, project_id)
        scenes = scene_store.list_scenes()
        dirty = scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
        return ProjectSummary(
            project_id=project.project_id,
            name=project.name,
            style_version=project.global_style.style_version,
            style_hash=project.global_style.style_hash,
            entity_count=len(entities),
            validated_entity_count=validated_count,
            scene_count=len(scenes),
            dirty_scene_ids=[s.scene_id for s in dirty],
            active=project.project_id == self.bridge.active_project_id,
        )

    def list_project_summaries(self) -> list[ProjectSummary]:
        """Liste tous les projets disponibles avec compteurs et statut dirty."""
        with self._lock:
            return [
                self._build_project_summary(pid)
                for pid in self.bridge.list_projects()
            ]

    def create_project(self, req: CreateProjectRequest) -> ProjectSchema:
        """Cree un nouveau projet (ou echoue avec FileExistsError si deja present)."""
        with self._lock:
            clean_id = req.project_id.strip()
            if self.bridge.manager.project_exists(clean_id) and not req.overwrite:
                raise FileExistsError(f"Le projet '{clean_id}' existe deja.")
            if self.bridge.manager.project_exists(clean_id) and req.overwrite:
                self.bridge.manager.delete_project(clean_id)
            return self.bridge.create_or_load_project(
                project_id=clean_id,
                name=req.name or clean_id,
                positive_prompt=req.positive_prompt,
                negative_prompt=req.negative_prompt,
            )

    def open_project(self, project_id: str) -> tuple[ProjectSchema, ViewportStateDTO]:
        """Ouvre un projet existant comme projet actif et charge sa premiere entite si presente."""
        with self._lock:
            project = self.bridge.manager.load_project(project_id)
            self.bridge.active_project_id = project.project_id
            self.bridge.active_entity_id = project.entity_ids[0] if project.entity_ids else None
            self.bridge.active_scene_id = None
            if self.bridge.active_entity_id is not None:
                snap = self.bridge.load_entity_into_viewport(self.bridge.active_entity_id)
                return project, self.serialize_viewport_state(snap)
            return project, self.serialize_viewport_state()

    def get_project(self, project_id: str) -> ProjectSchema:
        """Retourne le schema complet d'un projet."""
        with self._lock:
            return self.bridge.manager.load_project(project_id)

    def update_project_style(self, project_id: str, req: UpdateStyleRequest) -> ProjectSchema:
        """Met a jour le style global du projet cible et incremente style_version."""
        with self._lock:
            updates = req.model_dump(exclude_none=True)
            if "lora_path" in req.model_fields_set:
                updates["lora_path"] = req.lora_path.strip() if req.lora_path else None
            if "positive_prompt" in updates:
                updates["positive_prompt"] = str(updates["positive_prompt"]).strip()
            if "negative_prompt" in updates:
                updates["negative_prompt"] = str(updates["negative_prompt"]).strip()
            if not updates:
                return self.bridge.manager.load_project(project_id)
            return self.bridge.manager.update_style(project_id, **updates)

    def delete_project(self, project_id: str) -> None:
        """Supprime un projet et nettoie la selection active s'il etait ouvert."""
        with self._lock:
            self.bridge.manager.delete_project(project_id)
            if self.bridge.active_project_id == project_id:
                self.bridge.active_project_id = None
                self.bridge.active_entity_id = None
                self.bridge.active_scene_id = None
            self._chat_histories.pop(project_id, None)

    def get_project_tree(self, project_id: str) -> FileTreeNode:
        """Construit l'arborescence fichiers complete du projet."""
        with self._lock:
            return build_project_tree(self.bridge.manager, project_id)

    def resolve_project_file(self, project_id: str, rel_path: str) -> Path:
        """Resout de maniere securisee un fichier dans le dossier du projet."""
        with self._lock:
            return resolve_safe_project_file(self.bridge.manager, project_id, rel_path)

    # ------------------------------------------------------------------
    # Entites & Concepts
    # ------------------------------------------------------------------
    def _activate_project(self, project_id: str) -> None:
        self.bridge.manager.load_project(project_id)
        if self.bridge.active_project_id != project_id:
            self.bridge.active_project_id = project_id
            self.bridge.active_entity_id = None
            self.bridge.active_scene_id = None

    def list_entities(self, project_id: str) -> list[EntitySchema]:
        """Liste toutes les entites du projet donne."""
        with self._lock:
            self.bridge.manager.load_project(project_id)
            return EntityRegistry(self.bridge.manager, project_id).list_entities()

    def generate_entity_concept(
        self,
        project_id: str,
        req: CreateEntityConceptRequest,
    ) -> ConceptGenerationResponse:
        """Genere le panel de concepts 2D d'une entite et retourne la grille encodee."""
        with self._lock:
            self._activate_project(project_id)
            if req.template_id is not None and req.template_id != self.controller.template_id:
                self.controller.load_template(req.template_id)

            registry = EntityRegistry(self.bridge.manager, project_id)
            clean_eid = req.entity_id.strip()
            if any(e.entity_id == clean_eid for e in registry.list_entities()):
                registry.delete_entity(clean_eid)

            eff_cfg = self.bridge._effective_config(
                ai_backend=req.ai_backend,
                fast_dev_run=req.fast_dev_run,
            )
            template_id = req.template_id or self.controller.template_id
            draft, candidates = run_concept_generate(
                config=eff_cfg,
                project_id=project_id,
                entity_id=clean_eid,
                display_name=req.display_name.strip() or clean_eid,
                category=req.category,
                template_id=template_id,
                prompt=req.prompt.strip(),
                num_variations=req.num_variations,
                morphology=self.controller.morphology,
            )
            self.bridge.active_entity_id = draft.entity_id
            grid_rgb = compose_concept_panel_grid(
                [(c.variation_id, Path(c.image_path)) for c in candidates]
            )
            return ConceptGenerationResponse(
                entity=draft,
                candidates=candidates,
                grid_data_url=_rgb_array_to_data_url(grid_rgb),
            )

    def validate_entity_concept(
        self,
        project_id: str,
        entity_id: str,
        variation_id: str,
    ) -> ValidateConceptResponse:
        """Valide une variation canonique et retourne l'apercu face_crop."""
        with self._lock:
            self._activate_project(project_id)
            validated, preview_rgb = self.bridge.validate_entity_concept(
                entity_id=entity_id,
                variation_id=variation_id,
            )
            preview_url = _rgb_array_to_data_url(preview_rgb) if preview_rgb is not None else None
            return ValidateConceptResponse(entity=validated, face_preview_data_url=preview_url)

    def load_entity(self, project_id: str, entity_id: str) -> ViewportStateDTO:
        """Charge une entite dans le viewport 3D et retourne le nouvel etat."""
        with self._lock:
            self._activate_project(project_id)
            snap = self.bridge.load_entity_into_viewport(entity_id)
            return self.serialize_viewport_state(snap)

    def delete_entity(self, project_id: str, entity_id: str) -> None:
        """Supprime une entite du registre projet."""
        with self._lock:
            EntityRegistry(self.bridge.manager, project_id).delete_entity(entity_id)
            if self.bridge.active_entity_id == entity_id:
                self.bridge.active_entity_id = None

    def update_entity_lora(
        self,
        project_id: str,
        entity_id: str,
        req: UpdateEntityLoraRequest,
    ) -> EntitySchema:
        """Met a jour le LoRA d'identite d'une entite et recalcule son entity_hash."""
        with self._lock:
            registry = EntityRegistry(self.bridge.manager, project_id)
            entity = registry.get_entity(entity_id)
            clean_path = (
                req.identity_lora_path.strip()
                if req.identity_lora_path is not None and req.identity_lora_path.strip()
                else None
            )
            new_refs = entity.canonical_refs.model_copy(
                update={
                    "identity_lora_path": clean_path,
                    "identity_lora_weight": req.identity_lora_weight,
                }
            )
            updated = entity.model_copy(update={"canonical_refs": new_refs})
            return registry.save_entity(updated)

    # ------------------------------------------------------------------
    # Scenes, Passes ModernGL, Rendu IA & Batch
    # ------------------------------------------------------------------
    def list_scenes(self, project_id: str) -> list[SceneStateSchema]:
        """Liste les scenes JSON d'un projet."""
        with self._lock:
            self.bridge.manager.load_project(project_id)
            return SceneStore(self.bridge.manager, project_id).list_scenes()

    def save_scene(self, project_id: str, req: SaveSceneRequest) -> SceneStateSchema:
        """Sauvegarde la pose courante du viewport dans scenes/<scene_id>.json."""
        with self._lock:
            self._activate_project(project_id)
            return self.bridge.save_viewport_as_scene(
                scene_id=req.scene_id,
                image_tag=req.image_tag,
                framing=req.framing,
                prompt_delta=req.prompt_delta,
                cutout_mode=req.cutout_mode,
                render_seed=req.render_seed,
            )

    def load_scene(self, project_id: str, scene_id: str) -> ViewportStateDTO:
        """Recharge une scene JSON sauvegardee dans le viewport 3D."""
        with self._lock:
            self._activate_project(project_id)
            snap = self.bridge.load_scene_into_viewport(scene_id)
            return self.serialize_viewport_state(snap)

    def delete_scene(self, project_id: str, scene_id: str) -> None:
        """Supprime une scene JSON du disque."""
        with self._lock:
            SceneStore(self.bridge.manager, project_id).delete_scene(scene_id)
            if self.bridge.active_scene_id == scene_id:
                self.bridge.active_scene_id = None

    def preview_live_passes(self, req: PassesPreviewRequest) -> PassesPreviewResponse:
        """Rend les 6 passes geometriques ModernGL de la pose courante."""
        with self._lock:
            bundle, sheet = self.bridge.render_live_passes_preview(
                framing=req.framing,
                resolution=req.resolution,
            )
            return PassesPreviewResponse(
                width=bundle.meta.width,
                height=bundle.meta.height,
                passes_present=bundle.meta.passes_present,
                segmentation_palette=bundle.meta.segmentation_palette,
                sheet_data_url=_rgb_array_to_data_url(sheet),
            )

    def render_and_export(
        self,
        project_id: str,
        req: RenderSceneRequest,
    ) -> RenderSceneResponse:
        """Sauvegarde la scene, rend le sprite 2D et genere les scripts Ren'Py."""
        with self._lock:
            self._activate_project(project_id)
            backend = req.ai_backend or self.bridge.config.ai_backend
            cutout = req.cutout_mode or self.bridge.config.cutout_mode
            fast_dev = (
                self.bridge.config.fast_dev_run if req.fast_dev_run is None else req.fast_dev_run
            )
            res, manifest, preview_rgb, rpy_text = self.bridge.render_and_export_current_scene(
                scene_id=req.scene_id,
                image_tag=req.image_tag,
                framing=req.framing,
                prompt_delta=req.prompt_delta,
                ai_backend=backend,
                cutout_mode=cutout,
                fast_dev_run=fast_dev,
            )
            return RenderSceneResponse(
                render_result=res,
                manifest=manifest,
                preview_data_url=_rgb_array_to_data_url(preview_rgb),
                rpy_text=rpy_text,
            )

    def run_batch_rerender(self, project_id: str, req: BatchRerenderRequest) -> dict[str, Any]:
        """Re-rend en batch les scenes obsoletes d'un projet."""
        with self._lock:
            self._activate_project(project_id)
            backend = req.ai_backend or self.bridge.config.ai_backend
            cutout = req.cutout_mode or self.bridge.config.cutout_mode
            fast_dev = (
                self.bridge.config.fast_dev_run if req.fast_dev_run is None else req.fast_dev_run
            )
            return self.bridge.run_project_batch_rerender(
                ai_backend=backend,
                cutout_mode=cutout,
                fast_dev_run=fast_dev,
                force_all=req.force_all,
            )

    # ------------------------------------------------------------------
    # Viewport 3D (REST + WebSocket)
    # ------------------------------------------------------------------
    def get_viewport_state(self) -> ViewportStateDTO:
        """Retourne l'etat 3D complet courant serialise pour Three.js."""
        with self._lock:
            return self.serialize_viewport_state()

    def serialize_viewport_state(
        self, snapshot: ViewportSnapshot | None = None
    ) -> ViewportStateDTO:
        """Convertit un ViewportSnapshot en DTO plat pret pour WebGL/Three.js."""
        with self._lock:
            snap = snapshot or self.controller.build_snapshot()
            meshes: list[ViewportMeshDTO] = []

            for nid, (mesh, color) in snap.meshes.items():
                verts = (
                    np.round(np.asarray(mesh.vertices, dtype=np.float32), 4).reshape(-1).tolist()
                )
                faces = np.asarray(mesh.faces, dtype=np.int32).reshape(-1).tolist()
                meshes.append(ViewportMeshDTO(name=nid, vertices=verts, faces=faces, color=color))

            for pid, (pmesh, pcolor) in snap.attached_prop_meshes.items():
                verts = (
                    np.round(np.asarray(pmesh.vertices, dtype=np.float32), 4).reshape(-1).tolist()
                )
                faces = np.asarray(pmesh.faces, dtype=np.int32).reshape(-1).tolist()
                meshes.append(
                    ViewportMeshDTO(name=pid, vertices=verts, faces=faces, color=pcolor)
                )

            skel_pts = (
                np.round(np.asarray(snap.skeleton_segments, dtype=np.float32), 4)
                .reshape(-1)
                .tolist()
                if len(snap.skeleton_segments) > 0
                else []
            )
            supp_pts = (
                np.round(np.asarray(snap.support_segments, dtype=np.float32), 4)
                .reshape(-1)
                .tolist()
                if len(snap.support_segments) > 0
                else []
            )

            sockets: list[ViewportSocketDTO] = []
            for sid, mat in snap.socket_transforms.items():
                t, q_xyzw = decompose_se3(mat)
                sockets.append(
                    ViewportSocketDTO(
                        socket_id=sid,
                        position=(
                            round(float(t[0]), 4),
                            round(float(t[1]), 4),
                            round(float(t[2]), 4),
                        ),
                        rotation_xyzw=(
                            round(float(q_xyzw[0]), 5),
                            round(float(q_xyzw[1]), 5),
                            round(float(q_xyzw[2]), 5),
                            round(float(q_xyzw[3]), 5),
                        ),
                    )
                )

            effectors = [
                ViewportEffectorDTO(
                    key=key,
                    node_id=eff.node_id,
                    kind=eff.kind,
                    enabled=eff.enabled,
                    target_position=(
                        round(float(eff.target_position[0]), 4),
                        round(float(eff.target_position[1]), 4),
                        round(float(eff.target_position[2]), 4),
                    ),
                )
                for key, eff in self.controller.effectors.items()
            ]

            movable = [
                nid
                for nid in self.controller.graph.topo_order
                if self.controller.graph.nodes[nid].joint.type not in ("FIXED", "FREE")
            ] or list(self.controller.graph.topo_order)

            cam_spec = self.controller.compute_camera_for_preset(self.bridge.active_framing)
            cam_dto = ViewportCameraDTO(
                framing_preset=cam_spec.framing_preset,
                position=cam_spec.position,
                look_at=cam_spec.look_at,
                fov_y_deg=cam_spec.fov_y_deg,
                near=cam_spec.near,
                far=cam_spec.far,
                aspect=float(cam_spec.resolution[0]) / float(max(1, cam_spec.resolution[1])),
            )

            return ViewportStateDTO(
                template_id=snap.template_id,
                morphology=self.controller.morphology,
                solver_name=self.controller.solver_name,
                grounding_enabled=self.controller.grounding_enabled,
                balance_enabled=self.controller.balance_enabled,
                balance_mode=self.controller.balance_mode,
                collision_enabled=self.controller.collision_enabled,
                attach_prop_enabled=self.controller.attach_prop_enabled,
                active_project_id=self.bridge.active_project_id,
                active_entity_id=self.bridge.active_entity_id,
                active_scene_id=self.bridge.active_scene_id,
                active_framing=self.bridge.active_framing,
                meshes=meshes,
                skeleton_segments=skel_pts,
                com_world=(
                    round(float(snap.com_world[0]), 4),
                    round(float(snap.com_world[1]), 4),
                    round(float(snap.com_world[2]), 4),
                ),
                com_floor=(
                    round(float(snap.com_floor[0]), 4),
                    round(float(snap.com_floor[1]), 4),
                    round(float(snap.com_floor[2]), 4),
                ),
                is_balanced=snap.is_balanced,
                support_segments=supp_pts,
                sockets=sockets,
                effectors=effectors,
                movable_nodes=movable,
                camera=cam_dto,
                diagnostic_markdown=self.controller.format_diagnostic_markdown(),
                issues=snap.heuristic_report.issues,
                can_undo=len(self.controller._undo_stack) > 0,
                can_redo=len(self.controller._redo_stack) > 0,
            )

    def apply_viewport_action(self, action: str, payload: dict[str, Any]) -> ViewportStateDTO:
        """Execute une commande 3D sur PhysicsSandboxController et retourne le nouvel etat."""
        with self._lock:
            snap: ViewportSnapshot
            if action == "get_state":
                return self.serialize_viewport_state()
            if action == "load_template":
                snap = self.controller.load_template(str(payload["template_id"]))
            elif action == "update_morphology":
                snap = self.controller.update_morphology(
                    height_m=(float(payload["height_m"]) if "height_m" in payload else None),
                    outfit_silhouette_preset=(
                        str(payload["outfit_silhouette_preset"])
                        if "outfit_silhouette_preset" in payload
                        else None
                    ),
                    hair_volume_preset=(
                        str(payload["hair_volume_preset"])
                        if "hair_volume_preset" in payload
                        else None
                    ),
                )
            elif action == "set_effector":
                raw_pos = payload.get("target_position")
                pos_tuple: tuple[float, float, float] | None = None
                if raw_pos is not None:
                    if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 3:
                        raise ValueError("target_position doit etre une liste [x, y, z].")
                    pos_tuple = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
                snap = self.controller.set_effector(
                    key=str(payload["key"]),
                    enabled=(bool(payload["enabled"]) if "enabled" in payload else None),
                    target_position=pos_tuple,
                    record_undo=bool(payload.get("record_undo", True)),
                )
            elif action == "record_undo":
                self.controller.record_undo_snapshot()
                snap = self.controller.build_snapshot()
            elif action == "set_fk":
                snap = self.controller.set_fk_euler_deg(
                    node_id=str(payload["node_id"]),
                    rx_deg=float(payload.get("rx_deg", 0.0)),
                    ry_deg=float(payload.get("ry_deg", 0.0)),
                    rz_deg=float(payload.get("rz_deg", 0.0)),
                    clamp=bool(payload.get("clamp", True)),
                )
            elif action == "set_solver":
                raw_solver = str(payload["solver_name"])
                if raw_solver not in ("dls", "fabrik", "ccd"):
                    raise ValueError(f"Solveur IK inconnu : '{raw_solver}'.")
                snap = self.controller.set_solver(cast(SolverName, raw_solver))
            elif action == "set_heuristics":
                raw_mode = payload.get("balance_mode")
                bal_mode: BalanceMode | None = None
                if raw_mode is not None:
                    if raw_mode not in ("warn", "warn_and_project"):
                        raise ValueError(f"Mode d'equilibre inconnu : '{raw_mode}'.")
                    bal_mode = cast(BalanceMode, raw_mode)
                snap = self.controller.set_heuristics_flags(
                    grounding=(bool(payload["grounding"]) if "grounding" in payload else None),
                    balance=(bool(payload["balance"]) if "balance" in payload else None),
                    balance_mode=bal_mode,
                    collision=(bool(payload["collision"]) if "collision" in payload else None),
                )
            elif action == "set_attach_prop":
                snap = self.controller.set_attach_prop(bool(payload["enabled"]))
            elif action == "reset_pose":
                snap = self.controller.reset_pose()
            elif action == "undo":
                snap = self.controller.undo()
            elif action == "redo":
                snap = self.controller.redo()
            elif action == "trigger_scenario":
                scenario = str(payload["scenario"])
                if scenario == "grounding":
                    snap = self.controller.trigger_grounding_test()
                elif scenario == "balance":
                    snap = self.controller.trigger_balance_test()
                elif scenario == "collision":
                    snap = self.controller.trigger_collision_test()
                elif scenario == "two_hands":
                    snap = self.controller.trigger_two_hands_test()
                else:
                    raise ValueError(f"Scenario inconnu : '{scenario}'.")
            elif action == "set_framing":
                raw_framing = str(payload["framing"])
                if raw_framing not in _VALID_FRAMINGS:
                    raise ValueError(f"Cadrage inconnu : '{raw_framing}'.")
                self.bridge.active_framing = cast(FramingPreset, raw_framing)
                snap = self.controller.build_snapshot()
            else:
                raise ValueError(f"Action viewport inconnue : '{action}'.")

            return self.serialize_viewport_state(snap)

    # ------------------------------------------------------------------
    # Chat d'intention 3D
    # ------------------------------------------------------------------
    def _history_bucket(self, project_id: str | None = None) -> str:
        return project_id or self.bridge.active_project_id or "_global"

    def get_chat_history(self, project_id: str | None = None) -> list[ChatMessage]:
        """Retourne l'historique du chat pour le projet cible (ou global)."""
        with self._lock:
            return list(self._chat_histories.get(self._history_bucket(project_id), []))

    def clear_chat_history(self, project_id: str | None = None) -> None:
        """Efface l'historique du chat pour le projet cible."""
        with self._lock:
            self._chat_histories.pop(self._history_bucket(project_id), None)

    def handle_chat_prompt(
        self,
        req: ChatPromptRequest,
        project_id: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> ChatPromptResponse:
        """Compile un prompt utilisateur via IntentCompiler et l'applique au viewport 3D."""
        with self._lock:
            if project_id is not None:
                self._activate_project(project_id)

            bucket = self._history_bucket(project_id)
            history = self._chat_histories.setdefault(bucket, [])

            cfg = self.settings_store.load_config()
            self.bridge.config = cfg
            instance_id = f"{self.bridge.active_entity_id or 'sandbox'}_0"
            ctx = build_intent_context(
                graph=self.controller.graph,
                instance_id=instance_id,
                template_id=self.controller.template_id,
                height_m=self.controller.morphology.height_m,
                active_framing=self.bridge.active_framing,
            )

            secret_key = (
                self.settings_store.get_secret("GEMINI_API_KEY")
                if cfg.llm_provider == "gemini"
                else self.settings_store.get_secret("OPENAI_API_KEY")
            )
            batch = compile_intent(
                prompt=req.prompt,
                context=ctx,
                config=cfg,
                api_key=secret_key,
                fallback_to_rule=req.fallback_to_rule,
                transport=transport,
            )

            snap, warnings = self.controller.apply_command_batch(batch)
            for cmd in batch.commands:
                if cmd.action == "set_framing" and cmd.framing_preset is not None:
                    self.bridge.active_framing = cmd.framing_preset

            vp_state = self.serialize_viewport_state(snap)

            summary_parts: list[str] = [
                f"Source : `{batch.source}` | {len(batch.commands)} commande(s) appliquee(s)."
            ]
            if batch.commands:
                actions_list = ", ".join(cmd.action for cmd in batch.commands)
                summary_parts.append(f"Actions : {actions_list}.")
            if warnings:
                summary_parts.append(f"Avertissements : {len(warnings)}.")

            user_msg = ChatMessage(
                id=uuid.uuid4().hex[:12],
                role="user",
                content=req.prompt.strip(),
                timestamp=_now_iso(),
            )
            assistant_msg = ChatMessage(
                id=uuid.uuid4().hex[:12],
                role="assistant",
                content=" ".join(summary_parts),
                timestamp=_now_iso(),
                commands_count=len(batch.commands),
                warnings=warnings,
            )
            history.extend([user_msg, assistant_msg])

            return ChatPromptResponse(
                user_message=user_msg,
                assistant_message=assistant_msg,
                batch=batch,
                warnings=warnings,
                active_framing=self.bridge.active_framing,
                viewport_state=vp_state,
            )
