"""src/ui/viser_app.py — Viewport 3D interactif Viser pour visualiser la physique."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import viser

from src.core3d.math.transforms import decompose_se3
from src.schemas import FramingPreset
from src.ui.controller import (
    BalanceMode,
    PhysicsSandboxController,
    SolverName,
    ViewportSnapshot,
    xyzw_to_wxyz,
)
from src.utils.logging_utils import log_info


def _set_gui_value(handle: Any, value: Any) -> None:
    handle.value = value


class ViserPhysicsApp:
    """Serveur WebGL Viser pilote en Python pour tester cinematique et physique 3D."""

    TEMPLATE_OPTIONS: tuple[str, ...] = (
        "humanoid_anime",
        "humanoid_realistic",
        "prop_articulated",
        "prop_rigid",
        "decor_stage",
    )

    def __init__(
        self,
        controller: PhysicsSandboxController,
        host: str = "0.0.0.0",
        port: int = 8080,
    ) -> None:
        self.controller = controller
        self.host = host
        self.port = port
        self.server = viser.ViserServer(
            host=host,
            port=port,
            label="Renderks - Bac a sable physique 3D",
        )

        self._syncing_gui: bool = False
        self._show_meshes: bool = True
        self._show_wireframe: bool = False
        self._show_skeleton: bool = True
        self._show_com: bool = True
        self._show_sockets: bool = True
        self._fk_clamp: bool = True

        self._active_mesh_names: set[str] = set()
        self._active_socket_names: set[str] = set()
        self._effector_checkboxes: dict[str, viser.GuiCheckboxHandle] = {}
        self._gizmo_handles: dict[str, viser.TransformControlsHandle] = {}

        self._setup_environment()
        self._build_gui()
        self._rebuild_template_controls()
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
            cam = self.controller.compute_camera_for_preset("full_body")
            client.camera.position = cam.position
            client.camera.look_at = cam.look_at
            client.camera.fov = math.radians(cam.fov_y_deg)
            client.camera.near = cam.near
            client.camera.far = cam.far

    def _apply_camera_preset(self, preset: FramingPreset) -> None:
        cam = self.controller.compute_camera_for_preset(preset)
        for client in self.server.get_clients().values():
            client.camera.position = cam.position
            client.camera.look_at = cam.look_at
            client.camera.fov = math.radians(cam.fov_y_deg)
            client.camera.near = cam.near
            client.camera.far = cam.far

    def _build_gui(self) -> None:
        gui = self.server.gui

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
            self._cam_buttons: dict[FramingPreset, viser.GuiButtonHandle] = {
                "closeup": gui.add_button("Cadrage Closeup"),
                "bust": gui.add_button("Cadrage Bust"),
                "waist": gui.add_button("Cadrage Waist"),
                "full_body": gui.add_button("Cadrage Full Body"),
                "three_quarter": gui.add_button("Cadrage 3/4"),
            }

        with gui.add_folder("6. Diagnostic Physique"):
            self._diag_md = gui.add_markdown(self.controller.format_diagnostic_markdown())

        self._wire_callbacks()

    def _wire_callbacks(self) -> None:
        @self._template_dd.on_update
        def _on_template(_: Any) -> None:
            if self._syncing_gui:
                return
            snap = self.controller.load_template(str(self._template_dd.value))
            self._rebuild_template_controls()
            self.sync_scene(snap)
            self._apply_camera_preset("full_body")

        @self._height_slider.on_update
        def _on_height(_: Any) -> None:
            if self._syncing_gui:
                return
            snap = self.controller.update_morphology(height_m=float(self._height_slider.value))
            self._rebuild_template_controls()
            self.sync_scene(snap)

        @self._outfit_dd.on_update
        def _on_outfit(_: Any) -> None:
            if self._syncing_gui:
                return
            snap = self.controller.update_morphology(
                outfit_silhouette_preset=str(self._outfit_dd.value)
            )
            self._rebuild_template_controls()
            self.sync_scene(snap)

        @self._hair_dd.on_update
        def _on_hair(_: Any) -> None:
            if self._syncing_gui:
                return
            snap = self.controller.update_morphology(hair_volume_preset=str(self._hair_dd.value))
            self._rebuild_template_controls()
            self.sync_scene(snap)

        @self._prop_cb.on_update
        def _on_prop(_: Any) -> None:
            if self._syncing_gui:
                return
            snap = self.controller.set_attach_prop(bool(self._prop_cb.value))
            self.sync_scene(snap)

        @self._solver_dd.on_update
        def _on_solver(_: Any) -> None:
            if self._syncing_gui:
                return
            val = str(self._solver_dd.value)
            solver: SolverName = "fabrik" if val == "fabrik" else ("ccd" if val == "ccd" else "dls")
            self.sync_scene(self.controller.set_solver(solver))

        @self._reset_btn.on_click
        def _on_reset(_: Any) -> None:
            snap = self.controller.reset_pose()
            self._reset_fk_sliders()
            self.sync_scene(snap)

        @self._grounding_cb.on_update
        def _on_grounding(_: Any) -> None:
            if self._syncing_gui:
                return
            self.sync_scene(
                self.controller.set_heuristics_flags(grounding=bool(self._grounding_cb.value))
            )

        @self._balance_cb.on_update
        def _on_balance(_: Any) -> None:
            if self._syncing_gui:
                return
            self.sync_scene(
                self.controller.set_heuristics_flags(balance=bool(self._balance_cb.value))
            )

        @self._balance_mode_dd.on_update
        def _on_balance_mode(_: Any) -> None:
            if self._syncing_gui:
                return
            mode: BalanceMode = (
                "warn" if str(self._balance_mode_dd.value) == "warn" else "warn_and_project"
            )
            self.sync_scene(self.controller.set_heuristics_flags(balance_mode=mode))

        @self._collision_cb.on_update
        def _on_collision(_: Any) -> None:
            if self._syncing_gui:
                return
            self.sync_scene(
                self.controller.set_heuristics_flags(collision=bool(self._collision_cb.value))
            )

        @self._btn_test_ground.on_click
        def _on_test_ground(_: Any) -> None:
            snap = self.controller.trigger_grounding_test()
            self._rebuild_if_template_switched(snap.template_id)
            self.sync_scene(snap)

        @self._btn_test_balance.on_click
        def _on_test_balance(_: Any) -> None:
            snap = self.controller.trigger_balance_test()
            self._rebuild_if_template_switched(snap.template_id)
            self.sync_scene(snap)

        @self._btn_test_collision.on_click
        def _on_test_collision(_: Any) -> None:
            snap = self.controller.trigger_collision_test()
            self._rebuild_if_template_switched(snap.template_id)
            self.sync_scene(snap)

        @self._btn_test_two_hands.on_click
        def _on_test_two_hands(_: Any) -> None:
            snap = self.controller.trigger_two_hands_test()
            self._rebuild_if_template_switched(snap.template_id)
            self.sync_scene(snap)

        @self._btn_undo.on_click
        def _on_undo(_: Any) -> None:
            self.sync_scene(self.controller.undo())

        @self._btn_redo.on_click
        def _on_redo(_: Any) -> None:
            self.sync_scene(self.controller.redo())

        def _apply_fk(_: Any) -> None:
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
            if self._syncing_gui:
                return
            self._reset_fk_sliders()

        @self._show_meshes_cb.on_update
        def _on_show_meshes(_: Any) -> None:
            self._show_meshes = bool(self._show_meshes_cb.value)
            self.sync_scene(self.controller.build_snapshot())

        @self._wireframe_cb.on_update
        def _on_wireframe(_: Any) -> None:
            self._show_wireframe = bool(self._wireframe_cb.value)
            self.sync_scene(self.controller.build_snapshot())

        @self._show_skel_cb.on_update
        def _on_show_skel(_: Any) -> None:
            self._show_skeleton = bool(self._show_skel_cb.value)
            self.sync_scene(self.controller.build_snapshot())

        @self._show_com_cb.on_update
        def _on_show_com(_: Any) -> None:
            self._show_com = bool(self._show_com_cb.value)
            self.sync_scene(self.controller.build_snapshot())

        @self._show_sockets_cb.on_update
        def _on_show_sockets(_: Any) -> None:
            self._show_sockets = bool(self._show_sockets_cb.value)
            self.sync_scene(self.controller.build_snapshot())

        for preset_name, btn in self._cam_buttons.items():
            self._bind_camera_btn(btn, preset_name)

    def _bind_camera_btn(self, btn: viser.GuiButtonHandle, preset: FramingPreset) -> None:
        @btn.on_click
        def _on_cam(_: Any) -> None:
            self._apply_camera_preset(preset)

    def _reset_fk_sliders(self) -> None:
        self._syncing_gui = True
        try:
            _set_gui_value(self._fk_rx, 0.0)
            _set_gui_value(self._fk_ry, 0.0)
            _set_gui_value(self._fk_rz, 0.0)
        finally:
            self._syncing_gui = False

    def _rebuild_if_template_switched(self, template_id: str) -> None:
        if str(self._template_dd.value) != template_id:
            self._syncing_gui = True
            try:
                _set_gui_value(self._template_dd, template_id)
            finally:
                self._syncing_gui = False
            self._rebuild_template_controls()

    def _rebuild_template_controls(self) -> None:
        for cb in self._effector_checkboxes.values():
            cb.remove()
        self._effector_checkboxes.clear()

        for gizmo in self._gizmo_handles.values():
            gizmo.remove()
        self._gizmo_handles.clear()

        # Met a jour la liste des noeuds mobiles dans le menu FK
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

        # Reconstruit les cases et gizmos IK pour chaque effecteur du template actif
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
            if self._syncing_gui:
                return
            snap = self.controller.set_effector(key, enabled=bool(cb.value))
            self.sync_scene(snap)

        @gizmo.on_update
        def _on_gizmo(_: Any) -> None:
            if self._syncing_gui:
                return
            pos = gizmo.position
            snap = self.controller.set_effector(
                key,
                enabled=True,
                target_position=(float(pos[0]), float(pos[1]), float(pos[2])),
            )
            self.sync_scene(snap)

    def sync_scene(self, snapshot: ViewportSnapshot) -> None:
        """Synchronise maillages, squelette, CoM, sockets, gizmos et diagnostics dans Viser."""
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

            # Squelette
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

            # Centre de masse et polygone d'appui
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

            # Sockets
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

            # Synchronisation GUI sans re-declencher de callbacks
            self._syncing_gui = True
            try:
                _set_gui_value(self._prop_cb, self.controller.attach_prop_enabled)
                for key, eff in self.controller.effectors.items():
                    if key in self._effector_checkboxes:
                        _set_gui_value(self._effector_checkboxes[key], eff.enabled)
                    if key in self._gizmo_handles:
                        self._gizmo_handles[key].visible = eff.enabled
                        self._gizmo_handles[key].position = eff.target_position
                self._diag_md.content = self.controller.format_diagnostic_markdown()
            finally:
                self._syncing_gui = False

    def run_forever(self) -> None:
        """Demarre la boucle bloquante du serveur Viser."""
        log_info(
            f"Viewport physique Viser actif sur http://localhost:{self.port} "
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
