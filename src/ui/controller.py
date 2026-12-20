"""src/ui/controller.py — Controleur decouple du bac a sable physique 3D (core3d <-> UI)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from src.ai.intent.base import expand_pose_preset, validate_and_sanitize_batch
from src.core3d import (
    IK_SOLVERS,
    IKConfig,
    KinematicGraph,
    attach_child_graph_to_socket,
    build_posed_meshes,
    build_rig,
    compute_center_of_mass,
    compute_renpy_camera,
    compute_socket_world_transform,
    compute_world_positions,
    compute_world_transforms,
    run_heuristics,
)
from src.core3d.heuristics.balance import BalanceHeuristic
from src.core3d.math.transforms import quat_from_axis_angle
from src.schemas import (
    CameraSpec,
    FramingPreset,
    HeuristicReport,
    KinematicCommandBatch,
    MorphologicalParams,
    SolveReport,
)
from src.schemas.scene import EffectorTarget

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
RGBColor = tuple[int, int, int]
SolverName = Literal["dls", "fabrik", "ccd"]
BalanceMode = Literal["warn", "warn_and_project"]

COLLISION_RED: RGBColor = (235, 55, 55)


def xyzw_to_wxyz(q: ArrayLike) -> tuple[float, float, float, float]:
    """Convertit un quaternion core3d (x, y, z, w) vers Viser (w, x, y, z)."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    return (float(arr[3]), float(arr[0]), float(arr[1]), float(arr[2]))


def wxyz_to_xyzw(q: ArrayLike) -> tuple[float, float, float, float]:
    """Convertit un quaternion Viser (w, x, y, z) vers core3d (x, y, z, w)."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    return (float(arr[1]), float(arr[2]), float(arr[3]), float(arr[0]))


def semantic_color_for_tag(tag: str) -> RGBColor:
    """Retourne une couleur RGB deterministe et lisible par region semantique."""
    if tag.startswith("head.hair"):
        return (55, 75, 130)
    if tag.startswith("head"):
        return (235, 195, 165)
    if tag.startswith("torso.coat") or tag.startswith("legs.skirt"):
        return (195, 165, 125)
    if tag.startswith("torso"):
        return (95, 155, 220)
    if tag.startswith("arm_r"):
        return (235, 155, 75)
    if tag.startswith("arm_l"):
        return (80, 190, 145)
    if tag.startswith("leg_r"):
        return (110, 125, 200)
    if tag.startswith("leg_l"):
        return (145, 115, 200)
    if tag.startswith("prop"):
        return (220, 195, 75)
    if tag.startswith("decor"):
        return (130, 140, 150)
    return (160, 175, 190)


@dataclass
class EffectorState:
    """Etat courant d'un effecteur IK manipulable dans le viewport."""

    node_id: str
    kind: Literal["position", "look_at"]
    enabled: bool
    target_position: tuple[float, float, float]


@dataclass(frozen=True)
class _HistoryEntry:
    """Instantanee interne pour la pile Undo/Redo."""

    world_root_transform: Float64Array
    local_rotations: dict[str, Float64Array]
    local_translations: dict[str, Float64Array]
    effectors: dict[str, EffectorState]
    attach_prop_enabled: bool


@dataclass(frozen=True)
class ViewportSnapshot:
    """Etat complet pret a etre rendu par le frontend 3D."""

    template_id: str
    meshes: dict[str, tuple[trimesh.Trimesh, RGBColor]]
    attached_prop_meshes: dict[str, tuple[trimesh.Trimesh, RGBColor]]
    skeleton_segments: Float32Array
    joint_positions: dict[str, Float64Array]
    com_world: Float64Array
    com_floor: Float64Array
    is_balanced: bool
    support_segments: Float32Array
    socket_transforms: dict[str, Float64Array]
    solve_report: SolveReport | None
    heuristic_report: HeuristicReport


class PhysicsSandboxController:
    """Controleur interactif pilotant rigs proceduraux, IK et heuristiques physiques."""

    def __init__(
        self,
        template_id: str = "humanoid_anime",
        solver_name: SolverName = "dls",
        morphology: MorphologicalParams | None = None,
    ) -> None:
        self.template_id = template_id
        self.solver_name: SolverName = solver_name
        self.morphology = morphology or MorphologicalParams(height_m=1.66, head_to_body_ratio=6.8)

        self.grounding_enabled: bool = True
        self.balance_enabled: bool = True
        self.balance_mode: BalanceMode = "warn_and_project"
        self.collision_enabled: bool = True
        self.attach_prop_enabled: bool = False

        self.graph: KinematicGraph = KinematicGraph(
            build_rig(template_id, f"sandbox_{template_id}", self.morphology)
        )
        self.attached_prop: KinematicGraph | None = None
        self.effectors: dict[str, EffectorState] = {}
        self.last_solve_report: SolveReport | None = None
        self.last_heuristic_report: HeuristicReport = HeuristicReport(passed=True, issues=[])

        self._undo_stack: list[_HistoryEntry] = []
        self._redo_stack: list[_HistoryEntry] = []

        self.load_template(template_id=template_id, morphology=self.morphology)

    def _capture_history(self) -> _HistoryEntry:
        return _HistoryEntry(
            world_root_transform=self.graph.world_root_transform.copy(),
            local_rotations={k: v.copy() for k, v in self.graph.local_rotations.items()},
            local_translations={k: v.copy() for k, v in self.graph.local_translations.items()},
            effectors=copy.deepcopy(self.effectors),
            attach_prop_enabled=self.attach_prop_enabled,
        )

    def _push_undo(self) -> None:
        self._undo_stack.append(self._capture_history())
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def record_undo_snapshot(self) -> None:
        """Enregistre manuellement un point de retour Undo (ex. debut de drag gizmo)."""
        self._push_undo()

    def _restore_history(self, entry: _HistoryEntry) -> None:
        self.graph.world_root_transform = entry.world_root_transform.copy()
        self.graph.local_rotations = {k: v.copy() for k, v in entry.local_rotations.items()}
        self.graph.local_translations = {k: v.copy() for k, v in entry.local_translations.items()}
        self.effectors = copy.deepcopy(entry.effectors)
        self.attach_prop_enabled = entry.attach_prop_enabled
        if self.attach_prop_enabled and self.attached_prop is None:
            self.attached_prop = KinematicGraph(build_rig("prop_rigid", "sandbox_prop"))

    def _init_default_effectors(self) -> None:
        positions = compute_world_positions(self.graph)
        self.effectors = {}
        if "hand_r" in positions:
            p = positions["hand_r"]
            self.effectors["hand_r"] = EffectorState(
                node_id="hand_r",
                kind="position",
                enabled=False,
                target_position=(float(p[0]), float(p[1]), float(p[2])),
            )
        if "hand_l" in positions:
            p = positions["hand_l"]
            self.effectors["hand_l"] = EffectorState(
                node_id="hand_l",
                kind="position",
                enabled=False,
                target_position=(float(p[0]), float(p[1]), float(p[2])),
            )
        if "head" in positions:
            p = positions["head"]
            self.effectors["head"] = EffectorState(
                node_id="head",
                kind="look_at",
                enabled=False,
                target_position=(float(p[0]), float(p[1]) + 0.1, float(p[2]) + 1.5),
            )
        if self.template_id == "prop_articulated" and "seg_2" in positions:
            p = positions["seg_2"]
            self.effectors["seg_2"] = EffectorState(
                node_id="seg_2",
                kind="position",
                enabled=True,
                target_position=(float(p[0]), float(p[1]), float(p[2])),
            )

    def _run_active_heuristics(self) -> HeuristicReport:
        # Synchronise dynamiquement le mode d'equilibre dans le schema du graphe
        bal_cfg = self.graph.schema.heuristics.balance.model_copy(
            update={"mode": self.balance_mode}
        )
        heur_cfg = self.graph.schema.heuristics.model_copy(update={"balance": bal_cfg})
        self.graph.schema = self.graph.schema.model_copy(update={"heuristics": heur_cfg})

        rules: list[str] = []
        if self.grounding_enabled:
            rules.append("grounding")
        if self.balance_enabled:
            rules.append("balance")
        if self.collision_enabled:
            rules.append("collision")

        self.last_heuristic_report = run_heuristics(self.graph, rule_names=rules)
        return self.last_heuristic_report

    def _solve_enabled_effectors(self) -> SolveReport | None:
        targets: list[EffectorTarget] = []
        for eff in self.effectors.values():
            if not eff.enabled:
                continue
            pole: tuple[float, float, float] | None = None
            if eff.node_id == "hand_r":
                pole = (-0.35, 1.0, -0.15)
            elif eff.node_id == "hand_l":
                pole = (0.35, 1.0, -0.15)
            targets.append(
                EffectorTarget(
                    effector_node=eff.node_id,
                    kind=eff.kind,
                    target_position=eff.target_position,
                    pole_vector=pole,
                    weight=0.8 if eff.kind == "look_at" else 1.0,
                )
            )

        if not targets:
            self.last_solve_report = None
            return None

        solver = IK_SOLVERS[self.solver_name]()
        cfg = IKConfig(
            damping=self.graph.schema.heuristics.ik_damping,
            max_iters=self.graph.schema.heuristics.ik_max_iters,
            nullspace_gain=self.graph.schema.heuristics.ik_nullspace_gain,
        )
        self.last_solve_report = solver.solve(self.graph, targets, config=cfg)
        return self.last_solve_report

    def load_template(
        self,
        template_id: str,
        morphology: MorphologicalParams | None = None,
    ) -> ViewportSnapshot:
        """Charge un archetype procedural et reinitialise effecteurs et historique."""
        self.template_id = template_id
        if morphology is not None:
            self.morphology = morphology
        schema = build_rig(template_id, f"sandbox_{template_id}", self.morphology)
        self.graph = KinematicGraph(schema)
        self.attach_prop_enabled = False
        self.attached_prop = None
        self.last_solve_report = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._init_default_effectors()
        self._run_active_heuristics()
        return self.build_snapshot()

    def update_morphology(
        self,
        height_m: float | None = None,
        outfit_silhouette_preset: str | None = None,
        hair_volume_preset: str | None = None,
    ) -> ViewportSnapshot:
        """Met a jour les parametres morphologiques et reconstruit le rig courant."""
        updates: dict[str, object] = {}
        if height_m is not None:
            updates["height_m"] = float(height_m)
        if outfit_silhouette_preset is not None:
            updates["outfit_silhouette_preset"] = outfit_silhouette_preset
        if hair_volume_preset is not None:
            updates["hair_volume_preset"] = hair_volume_preset
        new_morph = self.morphology.model_copy(update=updates)
        return self.load_template(self.template_id, morphology=new_morph)

    def set_solver(self, solver_name: SolverName) -> ViewportSnapshot:
        """Change le solveur IK actif et resout immediatement les cibles activees."""
        if solver_name not in IK_SOLVERS:
            raise KeyError(f"Solveur IK inconnu : '{solver_name}'.")
        self.solver_name = solver_name
        self._solve_enabled_effectors()
        self._run_active_heuristics()
        return self.build_snapshot()

    def set_heuristics_flags(
        self,
        grounding: bool | None = None,
        balance: bool | None = None,
        balance_mode: BalanceMode | None = None,
        collision: bool | None = None,
    ) -> ViewportSnapshot:
        """Active/desactive les regles physiques et re-evalue la scene."""
        if grounding is not None:
            self.grounding_enabled = grounding
        if balance is not None:
            self.balance_enabled = balance
        if balance_mode is not None:
            self.balance_mode = balance_mode
        if collision is not None:
            self.collision_enabled = collision
        self._run_active_heuristics()
        return self.build_snapshot()

    def set_attach_prop(self, enabled: bool) -> ViewportSnapshot:
        """Attache ou detache un accessoire rigide sur le socket hand_r_grip."""
        self._push_undo()
        self.attach_prop_enabled = enabled
        if enabled:
            self.attached_prop = KinematicGraph(build_rig("prop_rigid", "sandbox_prop"))
        else:
            self.attached_prop = None
        return self.build_snapshot()

    def set_effector(
        self,
        key: str,
        enabled: bool | None = None,
        target_position: tuple[float, float, float] | None = None,
        record_undo: bool = True,
    ) -> ViewportSnapshot:
        """Met a jour un effecteur IK, resout l'IK puis applique les heuristiques."""
        if key not in self.effectors:
            raise KeyError(f"Effecteur '{key}' absent pour le template '{self.template_id}'.")
        if record_undo:
            self._push_undo()
        eff = self.effectors[key]
        if enabled is not None:
            if enabled and target_position is None and not eff.enabled:
                pos = compute_world_positions(self.graph)[eff.node_id]
                if eff.kind == "look_at":
                    eff.target_position = (float(pos[0]), float(pos[1]) + 0.05, float(pos[2]) + 1.5)
                else:
                    eff.target_position = (float(pos[0]), float(pos[1]), float(pos[2]))
            eff.enabled = enabled
        if target_position is not None:
            eff.target_position = (
                float(target_position[0]),
                float(target_position[1]),
                float(target_position[2]),
            )
            eff.enabled = True

        self._solve_enabled_effectors()
        self._run_active_heuristics()
        return self.build_snapshot()

    def set_fk_euler_deg(
        self,
        node_id: str,
        rx_deg: float,
        ry_deg: float,
        rz_deg: float,
        clamp: bool = True,
    ) -> ViewportSnapshot:
        """Applique une rotation locale Euler XYZ (degres) sur une articulation FK."""
        if node_id not in self.graph.nodes:
            raise KeyError(f"Noeud '{node_id}' absent du graphe.")
        self._push_undo()
        quat = Rotation.from_euler("xyz", [rx_deg, ry_deg, rz_deg], degrees=True).as_quat()
        self.graph.set_joint_rotation(node_id, quat, clamp=clamp)
        self._run_active_heuristics()
        return self.build_snapshot()

    def reset_pose(self) -> ViewportSnapshot:
        """Reinitialise la pose du graphe a la configuration neutre et desactive les cibles."""
        self._push_undo()
        self.graph.reset_pose()
        self.last_solve_report = None
        self._init_default_effectors()
        self._run_active_heuristics()
        return self.build_snapshot()

    def _ensure_humanoid_for_demo(self) -> None:
        if self.template_id not in ("humanoid_anime", "humanoid_cartoon", "humanoid_realistic"):
            self.load_template("humanoid_anime", self.morphology)

    def trigger_grounding_test(self, lift_m: float = 0.40) -> ViewportSnapshot:
        """Scenario de test : sureleve le personnage pour verifier l'ancrage au sol."""
        self._ensure_humanoid_for_demo()
        self._push_undo()
        self.graph.reset_pose()
        self._init_default_effectors()
        self.graph.set_root_transform((0.0, float(lift_m), 0.0))
        self.last_solve_report = None
        self._run_active_heuristics()
        return self.build_snapshot()

    def trigger_balance_test(self, lean_deg: float = 80.0) -> ViewportSnapshot:
        """Scenario de test : incline fortement le tronc pour provoquer un deport de CoM."""
        self._ensure_humanoid_for_demo()
        self._push_undo()
        self.graph.reset_pose()
        self._init_default_effectors()
        lean_q = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(lean_deg))
        self.graph.set_joint_rotation("spine_lower", lean_q, clamp=False)
        self.last_solve_report = None
        self._run_active_heuristics()
        return self.build_snapshot()

    def trigger_collision_test(self) -> ViewportSnapshot:
        """Scenario de test : replie le bras droit dans le torse pour tester l'anti-collision."""
        self._ensure_humanoid_for_demo()
        self._push_undo()
        self.graph.reset_pose()
        self._init_default_effectors()
        inward = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(38.0))
        self.graph.set_joint_rotation("shoulder_r", inward, clamp=True)
        self.last_solve_report = None
        self._run_active_heuristics()
        return self.build_snapshot()

    def trigger_two_hands_test(self) -> ViewportSnapshot:
        """Scenario de test : prise a deux mains + regard + accessoire dans hand_r_grip."""
        self._ensure_humanoid_for_demo()
        self._push_undo()
        self.graph.reset_pose()
        scale = self.morphology.height_m / 1.66
        self.effectors["hand_r"].enabled = True
        self.effectors["hand_r"].target_position = (0.0, 1.22 * scale, 0.34 * scale)
        self.effectors["hand_l"].enabled = True
        self.effectors["hand_l"].target_position = (0.0, 1.22 * scale, 0.34 * scale)
        self.effectors["head"].enabled = True
        self.effectors["head"].target_position = (0.45 * scale, 1.52 * scale, 1.40 * scale)
        self.attach_prop_enabled = True
        self.attached_prop = KinematicGraph(build_rig("prop_rigid", "sandbox_prop"))
        self._solve_enabled_effectors()
        self._run_active_heuristics()
        return self.build_snapshot()

    def apply_command_batch(
        self, batch: KinematicCommandBatch
    ) -> tuple[ViewportSnapshot, list[str]]:
        """Valide et applique un lot de commandes cinematiques en un seul point Undo."""
        sanitized, warnings = validate_and_sanitize_batch(batch, self.graph)
        self._push_undo()

        for cmd in sanitized.commands:
            if cmd.action == "apply_pose_preset" and cmd.preset_name is not None:
                if cmd.preset_name == "neutral":
                    self.graph.reset_pose()
                    self.last_solve_report = None
                    self._init_default_effectors()
                else:
                    expanded = expand_pose_preset(
                        cmd.preset_name,
                        self.morphology.height_m,
                        cmd.instance_id,
                    )
                    for sub_cmd in expanded:
                        if sub_cmd.node_id is None or sub_cmd.target_position is None:
                            continue
                        if sub_cmd.node_id in self.effectors:
                            eff = self.effectors[sub_cmd.node_id]
                            eff.enabled = True
                            eff.target_position = sub_cmd.target_position
                            if sub_cmd.action == "set_look_at":
                                eff.kind = "look_at"

            elif cmd.action in ("set_ik_target", "set_look_at"):
                if cmd.node_id is None or cmd.target_position is None:
                    continue
                if cmd.node_id in self.effectors:
                    eff = self.effectors[cmd.node_id]
                    eff.enabled = True
                    eff.target_position = cmd.target_position
                    eff.kind = "look_at" if cmd.action == "set_look_at" else "position"
                else:
                    self.effectors[cmd.node_id] = EffectorState(
                        node_id=cmd.node_id,
                        kind="look_at" if cmd.action == "set_look_at" else "position",
                        enabled=True,
                        target_position=cmd.target_position,
                    )

            elif cmd.action == "set_fk_rotation":
                if cmd.node_id is None or cmd.target_rotation_xyzw is None:
                    continue
                self.graph.set_joint_rotation(
                    cmd.node_id,
                    cmd.target_rotation_xyzw,
                    clamp=True,
                )

            elif cmd.action == "attach_socket" and cmd.socket_id is not None:
                if self._has_socket(cmd.socket_id):
                    self.attach_prop_enabled = True
                    self.attached_prop = KinematicGraph(build_rig("prop_rigid", "sandbox_prop"))

        self._solve_enabled_effectors()
        self._run_active_heuristics()
        return self.build_snapshot(), warnings

    def undo(self) -> ViewportSnapshot:
        """Annule la derniere manipulation pose/effecteur."""
        if not self._undo_stack:
            return self.build_snapshot()
        self._redo_stack.append(self._capture_history())
        entry = self._undo_stack.pop()
        self._restore_history(entry)
        self._run_active_heuristics()
        return self.build_snapshot()

    def redo(self) -> ViewportSnapshot:
        """Retablit une manipulation annulee."""
        if not self._redo_stack:
            return self.build_snapshot()
        self._undo_stack.append(self._capture_history())
        entry = self._redo_stack.pop()
        self._restore_history(entry)
        self._run_active_heuristics()
        return self.build_snapshot()

    def compute_camera_for_preset(self, preset: FramingPreset) -> CameraSpec:
        """Calcule la camera Ren'Py deterministe correspondant au cadrage demande."""
        return compute_renpy_camera(self.graph, preset=preset, resolution=(1024, 1024))

    def _has_socket(self, socket_id: str) -> bool:
        for node in self.graph.nodes.values():
            if any(s.socket_id == socket_id for s in node.sockets):
                return True
        return False

    def build_snapshot(self) -> ViewportSnapshot:
        """Construit l'etat geometrique et diagnostique complet pour le rendu Viser."""
        transforms = compute_world_transforms(self.graph)
        raw_meshes = build_posed_meshes(self.graph)

        colliding_nodes: set[str] = set()
        for issue in self.last_heuristic_report.issues:
            if issue.rule_name == "collision":
                colliding_nodes.update(issue.affected_nodes)

        meshes: dict[str, tuple[trimesh.Trimesh, RGBColor]] = {}
        for nid, mesh in raw_meshes.items():
            color = (
                COLLISION_RED
                if nid in colliding_nodes
                else semantic_color_for_tag(self.graph.nodes[nid].semantic_tag)
            )
            meshes[nid] = (mesh, color)

        attached_prop_meshes: dict[str, tuple[trimesh.Trimesh, RGBColor]] = {}
        if self.attach_prop_enabled and self.attached_prop is not None:
            if self._has_socket("hand_r_grip"):
                attach_child_graph_to_socket(self.graph, "hand_r_grip", self.attached_prop, "prop")
                for pid, pmesh in build_posed_meshes(self.attached_prop).items():
                    pcolor = semantic_color_for_tag(self.attached_prop.nodes[pid].semantic_tag)
                    attached_prop_meshes[f"prop__{pid}"] = (pmesh, pcolor)

        # Segments du squelette (E, 2, 3)
        pairs: list[list[list[float]]] = []
        for nid in self.graph.topo_order:
            parent_id = self.graph.nodes[nid].parent_id
            if parent_id is None:
                continue
            p0 = transforms[parent_id][:3, 3]
            p1 = transforms[nid][:3, 3]
            pairs.append([p0.tolist(), p1.tolist()])
        skeleton_segments = (
            np.asarray(pairs, dtype=np.float32)
            if pairs
            else np.zeros((0, 2, 3), dtype=np.float32)
        )

        joint_positions = {nid: mat[:3, 3].copy() for nid, mat in transforms.items()}
        com_world = compute_center_of_mass(self.graph, transforms)
        floor_y = float(self.graph.schema.heuristics.grounding.floor_y)
        com_floor = np.array([com_world[0], floor_y, com_world[2]], dtype=np.float64)

        offset, contact_nodes = BalanceHeuristic()._compute_support_offset(self.graph)
        is_balanced = (not contact_nodes) or (
            offset <= self.graph.schema.heuristics.balance.max_com_offset_m
        )

        support_pairs: list[list[list[float]]] = []
        if len(contact_nodes) >= 2:
            for idx in range(len(contact_nodes)):
                pa = transforms[contact_nodes[idx]][:3, 3].copy()
                pb = transforms[contact_nodes[(idx + 1) % len(contact_nodes)]][:3, 3].copy()
                pa[1] = floor_y + 0.003
                pb[1] = floor_y + 0.003
                support_pairs.append([pa.tolist(), pb.tolist()])
        support_segments = (
            np.asarray(support_pairs, dtype=np.float32)
            if support_pairs
            else np.zeros((0, 2, 3), dtype=np.float32)
        )

        socket_transforms: dict[str, Float64Array] = {}
        for node in self.graph.nodes.values():
            for sock in node.sockets:
                socket_transforms[sock.socket_id] = compute_socket_world_transform(
                    self.graph, sock.socket_id, transforms
                )

        return ViewportSnapshot(
            template_id=self.template_id,
            meshes=meshes,
            attached_prop_meshes=attached_prop_meshes,
            skeleton_segments=skeleton_segments,
            joint_positions=joint_positions,
            com_world=com_world,
            com_floor=com_floor,
            is_balanced=is_balanced,
            support_segments=support_segments,
            socket_transforms=socket_transforms,
            solve_report=self.last_solve_report,
            heuristic_report=self.last_heuristic_report,
        )

    def format_diagnostic_markdown(self) -> str:
        """Genere un resume Markdown lisible pour le panneau Viser."""
        snap = self.build_snapshot()
        lines = [
            f"**Template** : `{self.template_id}` | **Solveur** : `{self.solver_name}`",
            f"**Noeuds** : {len(self.graph.nodes)} | **Maillages** : {len(snap.meshes)}",
            (
                f"**CoM (m)** : `({snap.com_world[0]:+.2f}, {snap.com_world[1]:.2f}, "
                f"{snap.com_world[2]:+.2f})` | "
                f"**Equilibre** : {'OK' if snap.is_balanced else 'HORS APPUI'}"
            ),
        ]
        if self.last_solve_report is not None:
            rep = self.last_solve_report
            err_mm = rep.max_position_error_m * 1000.0
            lines.append(
                f"**IK** : `converged={rep.converged}` | iters={rep.iterations} | "
                f"err_max={err_mm:.1f} mm"
            )
        if not self.last_heuristic_report.issues:
            lines.append("**Heuristiques** : aucune alerte.")
        else:
            lines.append("**Heuristiques** :")
            for issue in self.last_heuristic_report.issues:
                lines.append(f"- `[{issue.severity}]` {issue.rule_name} : {issue.message}")
        return "\n\n".join(lines)
