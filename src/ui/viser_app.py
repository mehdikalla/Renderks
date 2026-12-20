"""src/ui/viser_app.py — Studio WebGL 3 onglets Viser (Physique, Concept, Rendu & Ren'Py)."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import viser

from src.core3d.math.transforms import decompose_se3, matrix_to_quat, normalize_vec
from src.schemas import (
    AIBackendType,
    AppConfig,
    CameraSpec,
    CutoutModeType,
    EntityCategory,
    FramingPreset,
)
from src.ui.controller import (
    BalanceMode,
    PhysicsSandboxController,
    SolverName,
    ViewportSnapshot,
    xyzw_to_wxyz,
)
from src.ui.preview_utils import make_placeholder_image
from src.ui.workspace_bridge import WorkspaceBridge
from src.utils.logging_utils import log_info


def _set_gui_value(handle: Any, value: Any) -> None:
    handle.value = value


def _camera_spec_to_wxyz(camera: CameraSpec) -> tuple[float, float, float, float]:
    """Calcule le quaternion Viser (w, x, y, z) OpenCV (+Z avant, +X droite, +Y bas)."""
    pos = np.asarray(camera.position, dtype=np.float64)
    tgt = np.asarray(camera.look_at, dtype=np.float64)
    forward = normalize_vec(tgt - pos)
    if float(np.linalg.norm(forward)) < 1e-12:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(forward, up_world))) > 0.999:
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    right = normalize_vec(np.cross(forward, up_world))
    down = normalize_vec(np.cross(forward, right))
    rot_cam_to_world = np.column_stack([right, down, forward])
    return xyzw_to_wxyz(matrix_to_quat(rot_cam_to_world))


class ViserPhysicsApp:
    """Studio interactif Viser a 3 onglets pour tester tout le pipeline Renderks."""

    TEMPLATE_OPTIONS: tuple[str, ...] = (
        "humanoid_anime",
        "humanoid_cartoon",
        "humanoid_realistic",
        "prop_articulated",
        "prop_rigid",
        "decor_stage",
    )
    FRAMING_OPTIONS: tuple[FramingPreset, ...] = (
        "closeup",
        "bust",
        "waist",
        "full_body",
        "three_quarter",
    )

    def __init__(
        self,
        controller: PhysicsSandboxController,
        host: str = "0.0.0.0",
        port: int = 8080,
        bridge: WorkspaceBridge | None = None,
    ) -> None:
        self.controller = controller
        self.bridge = bridge or WorkspaceBridge(AppConfig(fast_dev_run=True), controller)
        self.host = host
        self.port = port
        self.server = viser.ViserServer(
            host=host,
            port=port,
            label="Renderks - Studio 3D & Ren'Py",
        )

        self._syncing_gui: bool = False
        self._lock = threading.RLock()
        self._drag_undo_recorded: set[str] = set()
        self._show_meshes: bool = True
        self._show_wireframe: bool = False
        self._show_skeleton: bool = True
        self._show_com: bool = True
        self._show_sockets: bool = True
        self._show_frustum: bool = True
        self._fk_clamp: bool = True

        self._active_mesh_names: set[str] = set()
        self._active_socket_names: set[str] = set()
        self._effector_checkboxes: dict[str, viser.GuiCheckboxHandle] = {}
        self._gizmo_handles: dict[str, viser.TransformControlsHandle] = {}

        self._setup_environment()
        self._build_gui()
        self._rebuild_template_controls()
        self._refresh_workspace_lists()
        self.sync_scene(self.controller.build_snapshot())

    def _setup_environment(self) -> None:
        self.server.scene.set_up_direction("+y")
        self.server.scene.add_grid(
            "/floor",
            width=6.0,
            height=6.0,
            plane="xz",
            cell_size=0.25,
            section_size=1.0,
            infinite_grid=True,
        )

        @self.server.on_client_connect
        def _on_connect(client: viser.ClientHandle) -> None:
            with self._lock:
                cam = self.controller.compute_camera_for_preset("full_body")
                client.camera.position = cam.position
                client.camera.look_at = cam.look_at
                client.camera.fov = math.radians(cam.fov_y_deg)
                client.camera.near = cam.near
                client.camera.far = cam.far

    def _apply_camera_preset(self, preset: FramingPreset) -> None:
        with self._lock:
            self.bridge.active_framing = preset
            self._syncing_gui = True
            try:
                _set_gui_value(self._render_framing_dd, preset)
            finally:
                self._syncing_gui = False

            cam = self.controller.compute_camera_for_preset(preset)
            for client in self.server.get_clients().values():
                client.camera.position = cam.position
                client.camera.look_at = cam.look_at
                client.camera.fov = math.radians(cam.fov_y_deg)
                client.camera.near = cam.near
                client.camera.far = cam.far
            self._sync_camera_frustum(cam)

    def _sync_camera_frustum(self, cam: CameraSpec | None = None) -> None:
        with self._lock:
            if not self._show_frustum:
                self.server.scene.remove_by_name("/camera/renpy_frustum")
                return
            spec = cam or self.controller.compute_camera_for_preset(self.bridge.active_framing)
            aspect = float(spec.resolution[0]) / float(max(1, spec.resolution[1]))
            self.server.scene.add_camera_frustum(
                "/camera/renpy_frustum",
                fov=math.radians(spec.fov_y_deg),
                aspect=aspect,
                scale=0.25,
                thickness=0.008,
                color=(90, 210, 255),
                position=spec.position,
                wxyz=_camera_spec_to_wxyz(spec),
            )

    def _build_gui(self) -> None:
        tabs = self.server.gui.add_tab_group()
        with tabs.add_tab("Physique 3D"):
            self._build_physics_tab(self.server.gui)
        with tabs.add_tab("Projet & Concept"):
            self._build_project_concept_tab(self.server.gui)
        with tabs.add_tab("Rendu & Ren'Py"):
            self._build_render_export_tab(self.server.gui)
        self._wire_callbacks()

    def _build_physics_tab(self, gui: viser.GuiApi) -> None:
        with gui.add_folder("1. Template & Morphologie"):
            self._template_dd = gui.add_dropdown(
                "Template",
                options=self.TEMPLATE_OPTIONS,
                initial_value=self.controller.template_id,
            )
            self._height_slider = gui.add_slider(
                "Taille (m)",
                min=0.80,
                max=2.20,
                step=0.02,
                initial_value=self.controller.morphology.height_m,
            )
            self._outfit_dd = gui.add_dropdown(
                "Tenue",
                options=("none", "trench_coat", "skirt"),
                initial_value=self.controller.morphology.outfit_silhouette_preset,
            )
            self._hair_dd = gui.add_dropdown(
                "Coiffure",
                options=("short_layered", "bob_short", "long_back", "none"),
                initial_value=self.controller.morphology.hair_volume_preset,
            )
            self._prop_cb = gui.add_checkbox(
                "Attacher accessoire (hand_r_grip)",
                initial_value=self.controller.attach_prop_enabled,
            )

        with gui.add_folder("2. Solveur IK & Gizmos"):
            self._solver_dd = gui.add_dropdown(
                "Solveur IK",
                options=("dls", "fabrik", "ccd"),
                initial_value=self.controller.solver_name,
            )
            self._ik_effectors_folder = gui.add_folder("Effecteurs actifs")
            self._reset_btn = gui.add_button("Reinitialiser pose")

        with gui.add_folder("3. Physique & Scenarios de test"):
            self._grounding_cb = gui.add_checkbox(
                "Contact sol (grounding)",
                initial_value=self.controller.grounding_enabled,
            )
            self._balance_cb = gui.add_checkbox(
                "Equilibre (balance)",
                initial_value=self.controller.balance_enabled,
            )
            self._balance_mode_dd = gui.add_dropdown(
                "Mode equilibre",
                options=("warn_and_project", "warn"),
                initial_value=self.controller.balance_mode,
            )
            self._collision_cb = gui.add_checkbox(
                "Auto-collision (collision)",
                initial_value=self.controller.collision_enabled,
            )
            self._btn_test_ground = gui.add_button("Test Sol (+0.40 m)")
            self._btn_test_balance = gui.add_button("Test Equilibre (80 deg)")
            self._btn_test_collision = gui.add_button("Test Collision")
            self._btn_test_two_hands = gui.add_button("Test 2 Mains + Regard")
            self._btn_undo = gui.add_button("Annuler (Undo)")
            self._btn_redo = gui.add_button("Retablir (Redo)")

        with gui.add_folder("4. Articulation manuelle (FK)", expand_by_default=False):
            self._fk_node_dd = gui.add_dropdown(
                "Noeud",
                options=("pelvis",),
                initial_value="pelvis",
            )
            self._fk_rx = gui.add_slider(
                "Rot X (deg)", min=-180.0, max=180.0, step=1.0, initial_value=0.0
            )
            self._fk_ry = gui.add_slider(
                "Rot Y (deg)", min=-180.0, max=180.0, step=1.0, initial_value=0.0
            )
            self._fk_rz = gui.add_slider(
                "Rot Z (deg)", min=-180.0, max=180.0, step=1.0, initial_value=0.0
            )
            self._fk_clamp_cb = gui.add_checkbox("Respecter bornes", initial_value=True)

        with gui.add_folder("5. Affichage & Cadrages Ren'Py"):
            self._show_meshes_cb = gui.add_checkbox("Maillages", initial_value=True)
            self._wireframe_cb = gui.add_checkbox("Wireframe", initial_value=False)
            self._show_skel_cb = gui.add_checkbox("Squelette", initial_value=True)
            self._show_com_cb = gui.add_checkbox("Centre de masse (CoM)", initial_value=True)
            self._show_sockets_cb = gui.add_checkbox("Sockets", initial_value=True)
            self._show_frustum_cb = gui.add_checkbox("Frustum camera Ren'Py", initial_value=True)
            self._cam_buttons: dict[FramingPreset, viser.GuiButtonHandle] = {
                "closeup": gui.add_button("Cadrage Closeup"),
                "bust": gui.add_button("Cadrage Bust"),
                "waist": gui.add_button("Cadrage Waist"),
                "full_body": gui.add_button("Cadrage Full Body"),
                "three_quarter": gui.add_button("Cadrage 3/4"),
            }

        with gui.add_folder("6. Diagnostic Physique"):
            self._diag_md = gui.add_markdown(self.controller.format_diagnostic_markdown())

    def _build_project_concept_tab(self, gui: viser.GuiApi) -> None:
        active_proj = self.bridge.get_active_project()
        init_pid = active_proj.project_id if active_proj else "sandbox_demo"
        init_pname = active_proj.name if active_proj else "Sandbox Demo"
        init_pos = (
            active_proj.global_style.positive_prompt
            if active_proj
            else "clean anime cel shading, crisp dark ink lineart, soft studio lighting"
        )
        init_neg = (
            active_proj.global_style.negative_prompt
            if active_proj
            else "3d render, photorealistic, blurry, deformed hands, watermark"
        )

        with gui.add_folder("1. Projet & Style Global"):
            self._proj_select_dd = gui.add_dropdown(
                "Projets existants",
                options=("(aucun)",),
                initial_value="(aucun)",
            )
            self._proj_id_txt = gui.add_text("ID Projet (slug)", initial_value=init_pid)
            self._proj_name_txt = gui.add_text("Nom Projet", initial_value=init_pname)
            self._proj_load_btn = gui.add_button("Creer / Charger projet")
            self._style_pos_txt = gui.add_text(
                "Style positif",
                initial_value=init_pos,
                multiline=True,
            )
            self._style_neg_txt = gui.add_text(
                "Style negatif",
                initial_value=init_neg,
                multiline=True,
            )
            self._style_save_btn = gui.add_button("Appliquer style global")

        with gui.add_folder("2. Concept d'Entite & Validation"):
            self._ent_id_txt = gui.add_text("ID Entite (slug)", initial_value="char_alice")
            self._ent_name_txt = gui.add_text("Nom Entite", initial_value="Alice")
            self._ent_cat_dd = gui.add_dropdown(
                "Categorie",
                options=("character", "prop", "decor"),
                initial_value="character",
            )
            self._ent_prompt_txt = gui.add_text(
                "Prompt concept",
                initial_value="young detective, short navy bob hair, amber eyes",
                multiline=True,
            )
            self._ent_vars_slider = gui.add_slider(
                "Nb variations",
                min=1,
                max=6,
                step=1,
                initial_value=4,
            )
            self._ent_gen_btn = gui.add_button("Generer panel de concepts")
            self._concept_grid_img = gui.add_image(
                make_placeholder_image("Panel de concepts (non genere)"),
                label="Panel de variations",
            )
            self._var_select_dd = gui.add_dropdown(
                "Variation",
                options=("var_01", "var_02", "var_03", "var_04"),
                initial_value="var_01",
            )
            self._ent_validate_btn = gui.add_button("Valider entite")
            self._face_crop_img = gui.add_image(
                make_placeholder_image("Ref canonique / Face crop", height=110),
                label="Reference canonique",
            )

        with gui.add_folder("3. Registre & Etat Projet"):
            self._ent_load_dd = gui.add_dropdown(
                "Entite du projet",
                options=("(aucune)",),
                initial_value="(aucune)",
            )
            self._ent_load_btn = gui.add_button("Charger entite dans viewport")
            self._project_status_md = gui.add_markdown(self.bridge.get_project_status_markdown())

    def _build_render_export_tab(self, gui: viser.GuiApi) -> None:
        with gui.add_folder("1. Passes 3D (ModernGL)"):
            self._render_framing_dd = gui.add_dropdown(
                "Cadrage rendu",
                options=self.FRAMING_OPTIONS,
                initial_value=self.bridge.active_framing,
            )
            self._preview_passes_btn = gui.add_button("Previsualiser 6 passes (ModernGL)")
            self._passes_sheet_img = gui.add_image(
                make_placeholder_image("Passes 3D (Depth, Normal, Seg, Alpha, Pose, Crease)"),
                label="Planche 6 passes",
            )

        with gui.add_folder("2. Etat de Scene JSON"):
            self._scene_id_txt = gui.add_text("ID Scene (slug)", initial_value="scene_01")
            self._scene_tag_txt = gui.add_text("Image tag Ren'Py", initial_value="alice neutral")
            self._scene_delta_txt = gui.add_text(
                "Prompt delta scene",
                initial_value="",
                multiline=True,
            )
            self._scene_save_btn = gui.add_button("Sauvegarder scene JSON")
            self._scene_load_dd = gui.add_dropdown(
                "Scenes du projet",
                options=("(aucune)",),
                initial_value="(aucune)",
            )
            self._scene_load_btn = gui.add_button("Charger scene dans viewport")

        with gui.add_folder("3. Rendu IA, Export Ren'Py & Batch"):
            self._ai_backend_dd = gui.add_dropdown(
                "Backend IA",
                options=("mock", "gemini_image", "diffusers_sdxl"),
                initial_value="mock",
            )
            self._cutout_mode_dd = gui.add_dropdown(
                "Detourage",
                options=("solid_bg_matting", "trimap_matting", "alpha_3d_strict"),
                initial_value=self.bridge.config.cutout_mode,
            )
            self._fast_dev_cb = gui.add_checkbox(
                "Mode rapide CPU (fast_dev_run)",
                initial_value=True,
            )
            self._render_export_btn = gui.add_button("Rendre & Exporter Ren'Py")
            self._render_result_img = gui.add_image(
                make_placeholder_image("Rendu final RGBA sur damier"),
                label="Apercu Sprite Ren'Py",
            )
            self._batch_btn = gui.add_button("Re-rendre scenes obsoletes (Batch)")
            self._export_status_md = gui.add_markdown(
                "Pret pour previsualisation et export Ren'Py."
            )

    def _wire_callbacks(self) -> None:
        self._wire_physics_callbacks()
        self._wire_project_concept_callbacks()
        self._wire_render_export_callbacks()

    def _wire_physics_callbacks(self) -> None:
        @self._template_dd.on_update
        def _on_template(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.load_template(str(self._template_dd.value))
                self._rebuild_template_controls()
                self.sync_scene(snap)
                self._apply_camera_preset("full_body")

        @self._height_slider.on_update
        def _on_height(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.update_morphology(height_m=float(self._height_slider.value))
                self._rebuild_template_controls()
                self.sync_scene(snap)

        @self._outfit_dd.on_update
        def _on_outfit(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.update_morphology(
                    outfit_silhouette_preset=str(self._outfit_dd.value)
                )
                self._rebuild_template_controls()
                self.sync_scene(snap)

        @self._hair_dd.on_update
        def _on_hair(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.update_morphology(
                    hair_volume_preset=str(self._hair_dd.value)
                )
                self._rebuild_template_controls()
                self.sync_scene(snap)

        @self._prop_cb.on_update
        def _on_prop(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.set_attach_prop(bool(self._prop_cb.value))
                self.sync_scene(snap)

        @self._solver_dd.on_update
        def _on_solver(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                val = str(self._solver_dd.value)
                solver: SolverName = (
                    "fabrik" if val == "fabrik" else ("ccd" if val == "ccd" else "dls")
                )
                self.sync_scene(self.controller.set_solver(solver))

        @self._reset_btn.on_click
        def _on_reset(_: Any) -> None:
            with self._lock:
                snap = self.controller.reset_pose()
                self._reset_fk_sliders()
                self.sync_scene(snap)

        @self._grounding_cb.on_update
        def _on_grounding(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                self.sync_scene(
                    self.controller.set_heuristics_flags(grounding=bool(self._grounding_cb.value))
                )

        @self._balance_cb.on_update
        def _on_balance(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                self.sync_scene(
                    self.controller.set_heuristics_flags(balance=bool(self._balance_cb.value))
                )

        @self._balance_mode_dd.on_update
        def _on_balance_mode(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                mode: BalanceMode = (
                    "warn" if str(self._balance_mode_dd.value) == "warn" else "warn_and_project"
                )
                self.sync_scene(self.controller.set_heuristics_flags(balance_mode=mode))

        @self._collision_cb.on_update
        def _on_collision(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                self.sync_scene(
                    self.controller.set_heuristics_flags(collision=bool(self._collision_cb.value))
                )

        @self._btn_test_ground.on_click
        def _on_test_ground(_: Any) -> None:
            with self._lock:
                snap = self.controller.trigger_grounding_test()
                self._rebuild_if_template_switched(snap.template_id)
                self.sync_scene(snap)

        @self._btn_test_balance.on_click
        def _on_test_balance(_: Any) -> None:
            with self._lock:
                snap = self.controller.trigger_balance_test()
                self._rebuild_if_template_switched(snap.template_id)
                self.sync_scene(snap)

        @self._btn_test_collision.on_click
        def _on_test_collision(_: Any) -> None:
            with self._lock:
                snap = self.controller.trigger_collision_test()
                self._rebuild_if_template_switched(snap.template_id)
                self.sync_scene(snap)

        @self._btn_test_two_hands.on_click
        def _on_test_two_hands(_: Any) -> None:
            with self._lock:
                snap = self.controller.trigger_two_hands_test()
                self._rebuild_if_template_switched(snap.template_id)
                self.sync_scene(snap)

        @self._btn_undo.on_click
        def _on_undo(_: Any) -> None:
            with self._lock:
                self.sync_scene(self.controller.undo())

        @self._btn_redo.on_click
        def _on_redo(_: Any) -> None:
            with self._lock:
                self.sync_scene(self.controller.redo())

        def _apply_fk(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                snap = self.controller.set_fk_euler_deg(
                    node_id=str(self._fk_node_dd.value),
                    rx_deg=float(self._fk_rx.value),
                    ry_deg=float(self._fk_ry.value),
                    rz_deg=float(self._fk_rz.value),
                    clamp=bool(self._fk_clamp_cb.value),
                )
                self.sync_scene(snap)

        self._fk_rx.on_update(_apply_fk)
        self._fk_ry.on_update(_apply_fk)
        self._fk_rz.on_update(_apply_fk)
        self._fk_clamp_cb.on_update(_apply_fk)

        @self._fk_node_dd.on_update
        def _on_fk_node(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                self._reset_fk_sliders()

        @self._show_meshes_cb.on_update
        def _on_show_meshes(_: Any) -> None:
            with self._lock:
                self._show_meshes = bool(self._show_meshes_cb.value)
                self.sync_scene(self.controller.build_snapshot())

        @self._wireframe_cb.on_update
        def _on_wireframe(_: Any) -> None:
            with self._lock:
                self._show_wireframe = bool(self._wireframe_cb.value)
                self.sync_scene(self.controller.build_snapshot())

        @self._show_skel_cb.on_update
        def _on_show_skel(_: Any) -> None:
            with self._lock:
                self._show_skeleton = bool(self._show_skel_cb.value)
                self.sync_scene(self.controller.build_snapshot())

        @self._show_com_cb.on_update
        def _on_show_com(_: Any) -> None:
            with self._lock:
                self._show_com = bool(self._show_com_cb.value)
                self.sync_scene(self.controller.build_snapshot())

        @self._show_sockets_cb.on_update
        def _on_show_sockets(_: Any) -> None:
            with self._lock:
                self._show_sockets = bool(self._show_sockets_cb.value)
                self.sync_scene(self.controller.build_snapshot())

        @self._show_frustum_cb.on_update
        def _on_show_frustum(_: Any) -> None:
            with self._lock:
                self._show_frustum = bool(self._show_frustum_cb.value)
                self._sync_camera_frustum()

        for preset_name, btn in self._cam_buttons.items():
            self._bind_camera_btn(btn, preset_name)

    def _wire_project_concept_callbacks(self) -> None:
        @self._proj_select_dd.on_update
        def _on_proj_select(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                val = str(self._proj_select_dd.value)
                if val == "(aucun)":
                    return
                try:
                    proj = self.bridge.create_or_load_project(val)
                    self._sync_project_fields(proj)
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

        @self._proj_load_btn.on_click
        def _on_proj_load(_: Any) -> None:
            with self._lock:
                try:
                    proj = self.bridge.create_or_load_project(
                        project_id=str(self._proj_id_txt.value),
                        name=str(self._proj_name_txt.value),
                        positive_prompt=str(self._style_pos_txt.value),
                        negative_prompt=str(self._style_neg_txt.value),
                    )
                    self._sync_project_fields(proj)
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

        @self._style_save_btn.on_click
        def _on_style_save(_: Any) -> None:
            with self._lock:
                try:
                    proj = self.bridge.update_project_style(
                        positive_prompt=str(self._style_pos_txt.value),
                        negative_prompt=str(self._style_neg_txt.value),
                    )
                    self._sync_project_fields(proj)
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

        @self._ent_gen_btn.on_click
        def _on_ent_gen(_: Any) -> None:
            with self._lock:
                try:
                    cat_raw = str(self._ent_cat_dd.value)
                    cat: EntityCategory = (
                        "prop"
                        if cat_raw == "prop"
                        else ("decor" if cat_raw == "decor" else "character")
                    )
                    backend = self._selected_ai_backend()
                    fast_dev = bool(self._fast_dev_cb.value)
                    _, cands, grid_rgb = self.bridge.generate_entity_concept(
                        entity_id=str(self._ent_id_txt.value),
                        display_name=str(self._ent_name_txt.value),
                        category=cat,
                        prompt=str(self._ent_prompt_txt.value),
                        num_variations=int(self._ent_vars_slider.value),
                        ai_backend=backend,
                        fast_dev_run=fast_dev,
                    )
                    self._concept_grid_img.image = grid_rgb
                    var_opts = tuple(c.variation_id for c in cands)
                    self._syncing_gui = True
                    try:
                        self._var_select_dd.options = var_opts
                        _set_gui_value(self._var_select_dd, var_opts[0])
                    finally:
                        self._syncing_gui = False
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

        @self._ent_validate_btn.on_click
        def _on_ent_validate(_: Any) -> None:
            with self._lock:
                try:
                    _, face_rgb = self.bridge.validate_entity_concept(
                        entity_id=str(self._ent_id_txt.value),
                        variation_id=str(self._var_select_dd.value),
                    )
                    if face_rgb is not None:
                        self._face_crop_img.image = face_rgb
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

        @self._ent_load_btn.on_click
        def _on_ent_load(_: Any) -> None:
            with self._lock:
                val = str(self._ent_load_dd.value)
                if val == "(aucune)":
                    return
                try:
                    snap = self.bridge.load_entity_into_viewport(val)
                    self._rebuild_if_template_switched(snap.template_id)
                    self._rebuild_template_controls()
                    self.sync_scene(snap)
                    self._refresh_workspace_lists()
                except Exception as exc:
                    self._project_status_md.content = f"**[ERREUR]** {exc}"

    def _wire_render_export_callbacks(self) -> None:
        @self._render_framing_dd.on_update
        def _on_render_framing(_: Any) -> None:
            with self._lock:
                if self._syncing_gui:
                    return
                framing = self._selected_framing()
                self._apply_camera_preset(framing)

        @self._preview_passes_btn.on_click
        def _on_preview_passes(_: Any) -> None:
            with self._lock:
                try:
                    bundle, sheet = self.bridge.render_live_passes_preview(
                        framing=self._selected_framing(),
                        resolution=(256, 256),
                    )
                    self._passes_sheet_img.image = sheet
                    self._export_status_md.content = (
                        f"Passes 3D previsualisees ({bundle.meta.width}x{bundle.meta.height}, "
                        f"{len(bundle.meta.segmentation_palette)} segments Color ID)."
                    )
                except Exception as exc:
                    self._export_status_md.content = f"**[ERREUR]** {exc}"

        @self._scene_save_btn.on_click
        def _on_scene_save(_: Any) -> None:
            with self._lock:
                try:
                    saved = self.bridge.save_viewport_as_scene(
                        scene_id=str(self._scene_id_txt.value),
                        image_tag=str(self._scene_tag_txt.value),
                        framing=self._selected_framing(),
                        prompt_delta=str(self._scene_delta_txt.value),
                        cutout_mode=self._selected_cutout_mode(),
                    )
                    self._refresh_workspace_lists()
                    self._export_status_md.content = (
                        f"Scene `{saved.scene_id}` sauvegardee (`{saved.scene_hash[:18]}...`)."
                    )
                except Exception as exc:
                    self._export_status_md.content = f"**[ERREUR]** {exc}"

        @self._scene_load_btn.on_click
        def _on_scene_load(_: Any) -> None:
            with self._lock:
                val = str(self._scene_load_dd.value)
                if val == "(aucune)":
                    return
                try:
                    snap = self.bridge.load_scene_into_viewport(val)
                    self._rebuild_if_template_switched(snap.template_id)
                    self._rebuild_template_controls()
                    self.sync_scene(snap)
                    self._apply_camera_preset(self.bridge.active_framing)
                    self._refresh_workspace_lists()
                    self._export_status_md.content = f"Scene `{val}` chargee dans le viewport."
                except Exception as exc:
                    self._export_status_md.content = f"**[ERREUR]** {exc}"

        @self._render_export_btn.on_click
        def _on_render_export(_: Any) -> None:
            with self._lock:
                try:
                    res, manifest, preview_rgb, rpy_text = (
                        self.bridge.render_and_export_current_scene(
                            scene_id=str(self._scene_id_txt.value),
                            image_tag=str(self._scene_tag_txt.value),
                            framing=self._selected_framing(),
                            prompt_delta=str(self._scene_delta_txt.value),
                            ai_backend=self._selected_ai_backend(),
                            cutout_mode=self._selected_cutout_mode(),
                            fast_dev_run=bool(self._fast_dev_cb.value),
                        )
                    )
                    self._render_result_img.image = preview_rgb
                    self._refresh_workspace_lists()
                    excerpt = "\n".join(rpy_text.splitlines()[-6:])
                    self._export_status_md.content = (
                        f"**Rendu `{res.backend_name}` termine en {res.duration_sec:.2f}s** | "
                        f"Assets exportes : {len(manifest.assets)}\n\n```rpy\n{excerpt}\n```"
                    )
                except Exception as exc:
                    self._export_status_md.content = f"**[ERREUR]** {exc}"

        @self._batch_btn.on_click
        def _on_batch(_: Any) -> None:
            with self._lock:
                try:
                    report = self.bridge.run_project_batch_rerender(
                        ai_backend=self._selected_ai_backend(),
                        cutout_mode=self._selected_cutout_mode(),
                        fast_dev_run=bool(self._fast_dev_cb.value),
                    )
                    self._refresh_workspace_lists()
                    self._export_status_md.content = (
                        f"**Batch termine (Style v{report['style_version']})** : "
                        f"{len(report['rendered_scene_ids'])} scene(s) re-rendue(s), "
                        f"{report['skipped_count']} deja a jour."
                    )
                except Exception as exc:
                    self._export_status_md.content = f"**[ERREUR]** {exc}"

    def _selected_framing(self) -> FramingPreset:
        raw = str(self._render_framing_dd.value)
        for opt in self.FRAMING_OPTIONS:
            if opt == raw:
                return opt
        return "bust"

    def _selected_ai_backend(self) -> AIBackendType:
        val = str(self._ai_backend_dd.value)
        if val == "diffusers_sdxl":
            return "diffusers_sdxl"
        if val == "gemini_image":
            return "gemini_image"
        return "mock"

    def _selected_cutout_mode(self) -> CutoutModeType:
        val = str(self._cutout_mode_dd.value)
        if val == "alpha_3d_strict":
            return "alpha_3d_strict"
        if val == "solid_bg_matting":
            return "solid_bg_matting"
        return "trimap_matting"

    def _sync_project_fields(self, project: Any) -> None:
        with self._lock:
            self._syncing_gui = True
            try:
                _set_gui_value(self._proj_id_txt, project.project_id)
                _set_gui_value(self._proj_name_txt, project.name)
                _set_gui_value(self._style_pos_txt, project.global_style.positive_prompt)
                _set_gui_value(self._style_neg_txt, project.global_style.negative_prompt)
            finally:
                self._syncing_gui = False

    def _refresh_workspace_lists(self) -> None:
        with self._lock:
            projects = self.bridge.list_projects()
            proj_opts = tuple(projects) if projects else ("(aucun)",)
            active_pid = (
                self.bridge.active_project_id
                if self.bridge.active_project_id in projects
                else proj_opts[0]
            )

            entities = self.bridge.list_entities()
            ent_opts = tuple(e.entity_id for e in entities) if entities else ("(aucune)",)
            active_eid = (
                self.bridge.active_entity_id
                if self.bridge.active_entity_id in ent_opts
                else ent_opts[0]
            )

            scenes = self.bridge.list_scenes()
            scene_opts = tuple(s.scene_id for s in scenes) if scenes else ("(aucune)",)
            active_sid = (
                self.bridge.active_scene_id
                if self.bridge.active_scene_id in scene_opts
                else scene_opts[0]
            )

            self._syncing_gui = True
            try:
                self._proj_select_dd.options = proj_opts
                _set_gui_value(self._proj_select_dd, active_pid)
                self._ent_load_dd.options = ent_opts
                _set_gui_value(self._ent_load_dd, active_eid)
                self._scene_load_dd.options = scene_opts
                _set_gui_value(self._scene_load_dd, active_sid)
                self._project_status_md.content = self.bridge.get_project_status_markdown()
            finally:
                self._syncing_gui = False

    def _bind_camera_btn(self, btn: viser.GuiButtonHandle, preset: FramingPreset) -> None:
        @btn.on_click
        def _on_cam(_: Any) -> None:
            with self._lock:
                self._apply_camera_preset(preset)

    def _reset_fk_sliders(self) -> None:
        with self._lock:
            self._syncing_gui = True
            try:
                _set_gui_value(self._fk_rx, 0.0)
                _set_gui_value(self._fk_ry, 0.0)
                _set_gui_value(self._fk_rz, 0.0)
            finally:
                self._syncing_gui = False

    def _rebuild_if_template_switched(self, template_id: str) -> None:
        with self._lock:
            if str(self._template_dd.value) != template_id:
                self._syncing_gui = True
                try:
                    _set_gui_value(self._template_dd, template_id)
                finally:
                    self._syncing_gui = False
                self._rebuild_template_controls()

    def _rebuild_template_controls(self) -> None:
        with self._lock:
            self._drag_undo_recorded.clear()

            for cb in self._effector_checkboxes.values():
                cb.remove()
            self._effector_checkboxes.clear()

            for gizmo in self._gizmo_handles.values():
                gizmo.remove()
            self._gizmo_handles.clear()

            movable = [
                nid
                for nid in self.controller.graph.topo_order
                if self.controller.graph.nodes[nid].joint.type not in ("FIXED", "FREE")
            ]
            if not movable:
                movable = list(self.controller.graph.topo_order)

            self._syncing_gui = True
            try:
                self._fk_node_dd.options = tuple(movable)
                _set_gui_value(self._fk_node_dd, movable[0])
                _set_gui_value(self._fk_rx, 0.0)
                _set_gui_value(self._fk_ry, 0.0)
                _set_gui_value(self._fk_rz, 0.0)
            finally:
                self._syncing_gui = False

            with self._ik_effectors_folder:
                for key, eff in self.controller.effectors.items():
                    label = f"{key} ({eff.kind})"
                    cb = self.server.gui.add_checkbox(label, initial_value=eff.enabled)
                    self._effector_checkboxes[key] = cb
                    gizmo = self.server.scene.add_transform_controls(
                        f"/ik_gizmos/{key}",
                        scale=0.22,
                        disable_rotations=True,
                        position=eff.target_position,
                        visible=eff.enabled,
                    )
                    self._gizmo_handles[key] = gizmo
                    self._bind_effector_widgets(key, cb, gizmo)

    def _bind_effector_widgets(
        self,
        key: str,
        cb: viser.GuiCheckboxHandle,
        gizmo: viser.TransformControlsHandle,
    ) -> None:
        @cb.on_update
        def _on_cb(_: Any) -> None:
            with self._lock:
                if self._syncing_gui or key not in self.controller.effectors:
                    return
                snap = self.controller.set_effector(key, enabled=bool(cb.value))
                self.sync_scene(snap)

        @gizmo.on_update
        def _on_gizmo(event: viser.TransformControlsEvent) -> None:
            with self._lock:
                if self._syncing_gui or key not in self.controller.effectors:
                    return
                eff = self.controller.effectors[key]
                phase = getattr(event, "phase", "update")
                pos = gizmo.position
                target_pos = (float(pos[0]), float(pos[1]), float(pos[2]))

                if phase == "start":
                    if key not in self._drag_undo_recorded:
                        self.controller.record_undo_snapshot()
                        self._drag_undo_recorded.add(key)
                    return

                if phase == "end":
                    self._drag_undo_recorded.discard(key)
                    if eff.enabled and np.allclose(target_pos, eff.target_position, atol=1e-4):
                        return
                    snap = self.controller.set_effector(
                        key,
                        enabled=True,
                        target_position=target_pos,
                        record_undo=False,
                    )
                    self.sync_scene(snap, skip_gizmo_key=key)
                    return

                # Coalescence : si un thread precedent a deja traite la derniere position, ignorer
                if eff.enabled and np.allclose(target_pos, eff.target_position, atol=1e-4):
                    return
                if key not in self._drag_undo_recorded:
                    self.controller.record_undo_snapshot()
                    self._drag_undo_recorded.add(key)
                snap = self.controller.set_effector(
                    key,
                    enabled=True,
                    target_position=target_pos,
                    record_undo=False,
                )
                self.sync_scene(snap, skip_gizmo_key=key)

    def sync_scene(
        self,
        snapshot: ViewportSnapshot,
        skip_gizmo_key: str | None = None,
    ) -> None:
        """Synchronise maillages, squelette, CoM, sockets, frustum, gizmos et diagnostics."""
        with self._lock:
            desired_meshes: dict[str, tuple[Any, tuple[int, int, int]]] = {}
            for nid, pair in snapshot.meshes.items():
                desired_meshes[f"/rig/{nid}"] = pair
            for pid, pair in snapshot.attached_prop_meshes.items():
                desired_meshes[f"/rig/{pid}"] = pair

            with self.server.atomic():
                for stale_name in self._active_mesh_names - set(desired_meshes.keys()):
                    self.server.scene.remove_by_name(stale_name)

                for scene_name, (mesh, color) in desired_meshes.items():
                    self.server.scene.add_mesh_simple(
                        scene_name,
                        vertices=np.asarray(mesh.vertices, dtype=np.float32),
                        faces=np.asarray(mesh.faces, dtype=np.int32),
                        color=color,
                        wireframe=self._show_wireframe,
                        material="toon3",
                        visible=self._show_meshes,
                    )
                self._active_mesh_names = set(desired_meshes.keys())

                if self._show_skeleton and len(snapshot.skeleton_segments) > 0:
                    self.server.scene.add_line_segments(
                        "/skeleton/bones",
                        points=snapshot.skeleton_segments,
                        colors=(255, 215, 60),
                        thickness=0.008,
                        visible=True,
                    )
                else:
                    self.server.scene.remove_by_name("/skeleton/bones")

                if self._show_com:
                    com_color = (40, 200, 90) if snapshot.is_balanced else (235, 65, 65)
                    self.server.scene.add_icosphere(
                        "/physics/com_sphere",
                        radius=0.045,
                        color=com_color,
                        position=snapshot.com_world,
                    )
                    self.server.scene.add_icosphere(
                        "/physics/com_floor",
                        radius=0.035,
                        color=com_color,
                        position=snapshot.com_floor,
                    )
                    drop_line = np.asarray(
                        [[snapshot.com_world.tolist(), snapshot.com_floor.tolist()]],
                        dtype=np.float32,
                    )
                    self.server.scene.add_line_segments(
                        "/physics/com_drop",
                        points=drop_line,
                        colors=com_color,
                        thickness=0.006,
                    )
                    if len(snapshot.support_segments) > 0:
                        self.server.scene.add_line_segments(
                            "/physics/support_polygon",
                            points=snapshot.support_segments,
                            colors=(40, 200, 90),
                            thickness=0.010,
                        )
                    else:
                        self.server.scene.remove_by_name("/physics/support_polygon")
                else:
                    for phys_name in (
                        "/physics/com_sphere",
                        "/physics/com_floor",
                        "/physics/com_drop",
                        "/physics/support_polygon",
                    ):
                        self.server.scene.remove_by_name(phys_name)

                desired_sockets = (
                    {f"/sockets/{sid}": mat for sid, mat in snapshot.socket_transforms.items()}
                    if self._show_sockets
                    else {}
                )
                for stale_sock in self._active_socket_names - set(desired_sockets.keys()):
                    self.server.scene.remove_by_name(stale_sock)
                for sock_name, mat in desired_sockets.items():
                    t, q_xyzw = decompose_se3(mat)
                    self.server.scene.add_frame(
                        sock_name,
                        axes_length=0.10,
                        axes_radius=0.006,
                        position=(float(t[0]), float(t[1]), float(t[2])),
                        wxyz=xyzw_to_wxyz(q_xyzw),
                    )
                self._active_socket_names = set(desired_sockets.keys())

                self._sync_camera_frustum()

                self._syncing_gui = True
                try:
                    _set_gui_value(self._prop_cb, self.controller.attach_prop_enabled)
                    for key, eff in self.controller.effectors.items():
                        if key in self._effector_checkboxes:
                            _set_gui_value(self._effector_checkboxes[key], eff.enabled)
                        if key in self._gizmo_handles:
                            g_handle = self._gizmo_handles[key]
                            if g_handle.visible != eff.enabled:
                                g_handle.visible = eff.enabled
                            if key != skip_gizmo_key and not np.allclose(
                                g_handle.position, eff.target_position, atol=1e-4
                            ):
                                g_handle.position = eff.target_position
                    self._diag_md.content = self.controller.format_diagnostic_markdown()
                finally:
                    self._syncing_gui = False

    def run_forever(self) -> None:
        """Demarre la boucle bloquante du serveur Viser."""
        log_info(
            f"Studio Viser actif sur http://localhost:{self.port} "
            f"(bind {self.host}:{self.port})."
        )
        log_info(
            "Si execute sur Vast.ai, ouvrir un tunnel SSH : "
            f"ssh -p <PORT> -L {self.port}:localhost:{self.port} root@<IP>"
        )
        self.server.sleep_forever()

    def stop(self) -> None:
        """Arrete proprement le serveur Viser."""
        self.server.stop()
