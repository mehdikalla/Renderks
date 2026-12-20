"""src/schemas/kinematics.py — Schemas du graphe cinematique DAG, joints et heuristiques."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
QuatXYZW = tuple[float, float, float, float]
Bounds2 = tuple[float, float]
JointType = Literal["FIXED", "REVOLUTE", "UNIVERSAL", "BALL_SOCKET", "PRISMATIC", "FREE"]


def _validate_bounds_pair(pair: Bounds2 | None, name: str) -> Bounds2 | None:
    if pair is not None and pair[0] > pair[1]:
        raise ValueError(f"Bornes invalides pour '{name}' : min ({pair[0]}) > max ({pair[1]}).")
    return pair


class JointSpec(BaseModel):
    """Specification d'une articulation typee avec bornes angulaires ou lineaires."""

    model_config = ConfigDict(extra="forbid")

    type: JointType = "FIXED"
    rest_translation: Vec3 = (0.0, 0.0, 0.0)
    rest_rotation_xyzw: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
    axis: Vec3 | None = None
    angle_bounds_rad: Bounds2 | None = None
    axis_1_bounds_rad: Bounds2 | None = None
    axis_2_bounds_rad: Bounds2 | None = None
    twist_axis: Vec3 | None = None
    twist_bounds_rad: Bounds2 | None = None
    swing_cone_rad: Vec2 | None = None
    translation_bounds_m: Bounds2 | None = None
    stiffness: float = Field(default=1.0, ge=0.0)

    @field_validator("rest_rotation_xyzw")
    @classmethod
    def _validate_quat_non_zero(cls, quat: QuatXYZW) -> QuatXYZW:
        norm = math.sqrt(sum(c * c for c in quat))
        if norm < 1e-8:
            raise ValueError("Le quaternion rest_rotation_xyzw ne peut pas etre nul.")
        return quat

    @field_validator("swing_cone_rad")
    @classmethod
    def _validate_swing_cone(cls, cone: Vec2 | None) -> Vec2 | None:
        if cone is not None and (cone[0] < 0.0 or cone[1] < 0.0):
            raise ValueError(f"Les rayons du cone swing doivent etre >= 0 : {cone}.")
        return cone

    @model_validator(mode="after")
    def _validate_all_bounds(self) -> JointSpec:
        _validate_bounds_pair(self.angle_bounds_rad, "angle_bounds_rad")
        _validate_bounds_pair(self.axis_1_bounds_rad, "axis_1_bounds_rad")
        _validate_bounds_pair(self.axis_2_bounds_rad, "axis_2_bounds_rad")
        _validate_bounds_pair(self.twist_bounds_rad, "twist_bounds_rad")
        _validate_bounds_pair(self.translation_bounds_m, "translation_bounds_m")
        return self


def _default_allowed_categories() -> list[Literal["character", "prop", "decor"]]:
    return ["prop"]


class SocketSpec(BaseModel):
    """Point d'attachement type pour greffer des accessoires ou membres."""

    model_config = ConfigDict(extra="forbid")

    socket_id: str = Field(min_length=1)
    allowed_categories: list[Literal["character", "prop", "decor"]] = Field(
        default_factory=_default_allowed_categories
    )
    local_translation: Vec3 = (0.0, 0.0, 0.0)
    local_rotation_xyzw: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
    inherit_scale: bool = False

    @field_validator("local_rotation_xyzw")
    @classmethod
    def _validate_socket_quat(cls, quat: QuatXYZW) -> QuatXYZW:
        norm = math.sqrt(sum(c * c for c in quat))
        if norm < 1e-8:
            raise ValueError("Le quaternion local_rotation_xyzw du socket ne peut pas etre nul.")
        return quat


class ProxyGeometrySpec(BaseModel):
    """Geometrie analytique ou maillage associe a un noeud du proxy 3D."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "tapered_capsule",
        "sculpted_loft",
        "head_landmarks",
        "hand_mitten",
        "box",
        "sphere",
        "mesh_file",
        "none",
    ] = "tapered_capsule"
    params: dict[str, Any] = Field(default_factory=dict)


class KinematicNodeSchema(BaseModel):
    """Noeud du graphe cinematique DAG."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    parent_id: str | None = None
    semantic_tag: str = Field(min_length=1)
    joint: JointSpec = Field(default_factory=JointSpec)
    proxy_geometry: ProxyGeometrySpec = Field(default_factory=ProxyGeometrySpec)
    mass_kg: float = Field(default=1.0, ge=0.0)
    sockets: list[SocketSpec] = Field(default_factory=list)


class GroundingHeuristicConfig(BaseModel):
    """Configuration de la regle d'ancrage deterministe au sol."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    floor_y: float = 0.0
    contact_nodes: list[str] = Field(default_factory=list)


class BalanceHeuristicConfig(BaseModel):
    """Configuration de la verification d'equilibre du centre de masse."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_com_offset_m: float = Field(default=0.08, ge=0.0)
    mode: Literal["warn", "warn_and_project"] = "warn_and_project"


class CollisionHeuristicConfig(BaseModel):
    """Configuration de l'evitement d'auto-collision capsule-capsule."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    margin_m: float = Field(default=0.012, ge=0.0)
    ignore_adjacent_depth: int = Field(default=2, ge=0)


class HeuristicsConfig(BaseModel):
    """Regroupement des heuristiques physiques et parametres IK du rig."""

    model_config = ConfigDict(extra="forbid")

    grounding: GroundingHeuristicConfig = Field(default_factory=GroundingHeuristicConfig)
    balance: BalanceHeuristicConfig = Field(default_factory=BalanceHeuristicConfig)
    collision: CollisionHeuristicConfig = Field(default_factory=CollisionHeuristicConfig)
    ik_default_solver: Literal["dls", "fabrik", "ccd"] = "dls"
    ik_damping: float = Field(default=0.05, gt=0.0)
    ik_max_iters: int = Field(default=40, ge=1)
    ik_nullspace_gain: float = Field(default=0.15, ge=0.0, le=1.0)


class KinematicGraphSchema(BaseModel):
    """Graphe cinematique oriente acyclique (DAG) valide structurellement."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    graph_id: str = Field(min_length=1)
    root_node_id: str = Field(min_length=1)
    nodes: list[KinematicNodeSchema] = Field(min_length=1)
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)

    @model_validator(mode="after")
    def _validate_dag_structure(self) -> KinematicGraphSchema:
        nodes_by_id: dict[str, KinematicNodeSchema] = {}
        for node in self.nodes:
            if node.node_id in nodes_by_id:
                raise ValueError(f"Identifiant de noeud duplique dans le DAG : '{node.node_id}'.")
            nodes_by_id[node.node_id] = node

        if self.root_node_id not in nodes_by_id:
            raise ValueError(
                f"Le noeud racine '{self.root_node_id}' est absent de la liste des noeuds."
            )
        if nodes_by_id[self.root_node_id].parent_id is not None:
            raise ValueError(
                f"Le noeud racine '{self.root_node_id}' doit avoir parent_id = None."
            )

        children_map: dict[str, list[str]] = {nid: [] for nid in nodes_by_id}
        for node in self.nodes:
            if node.parent_id is not None:
                if node.parent_id not in nodes_by_id:
                    raise ValueError(
                        f"Le noeud '{node.node_id}' reference un parent inexistant "
                        f"'{node.parent_id}'."
                    )
                if node.parent_id == node.node_id:
                    raise ValueError(f"Auto-boucle detectee sur le noeud '{node.node_id}'.")
                children_map[node.parent_id].append(node.node_id)

        # Verification stricte d'acyclicite par DFS 3 couleurs sur tous les noeuds
        # (y compris les composantes isolees du noeud racine)
        unvisited, visiting, visited = 0, 1, 2
        state: dict[str, int] = {nid: unvisited for nid in nodes_by_id}

        def _dfs(current_id: str) -> None:
            state[current_id] = visiting
            for child_id in children_map[current_id]:
                child_state = state[child_id]
                if child_state == visiting:
                    raise ValueError(
                        f"Cycle detecte dans le graphe cinematique impliquant '{child_id}'."
                    )
                if child_state == unvisited:
                    _dfs(child_id)
            state[current_id] = visited

        for nid in nodes_by_id:
            if state[nid] == unvisited:
                _dfs(nid)

        return self
