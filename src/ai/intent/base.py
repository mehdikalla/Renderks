"""src/ai/intent/base.py — Contrats, presets de pose et validation 3D pour l'IntentCompiler."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.core3d import KinematicGraph, compute_world_positions
from src.schemas import (
    FramingPreset,
    KinematicCommand,
    KinematicCommandBatch,
    Vec3,
)

POSE_PRESETS: tuple[str, ...] = (
    "neutral",
    "wave_right",
    "wave_left",
    "hands_on_hips",
    "crossed_arms",
    "point_forward",
    "thinking",
    "raised_hands",
    "ready_stance",
)


class IntentContext(BaseModel):
    """Contexte geometrique et cinematique transmis au compilateur d'intention."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str = Field(default="character_0", min_length=1)
    template_id: str = Field(default="humanoid_anime", min_length=1)
    height_m: float = Field(default=1.68, gt=0.1, le=5.0)
    available_nodes: list[str] = Field(default_factory=list)
    available_sockets: list[str] = Field(default_factory=list)
    current_node_positions: dict[str, Vec3] = Field(default_factory=dict)
    active_framing: FramingPreset = "bust"


def _collect_socket_ids(graph: KinematicGraph) -> list[str]:
    return [
        sock.socket_id
        for nid in graph.topo_order
        for sock in graph.nodes[nid].sockets
    ]


def build_intent_context(
    graph: KinematicGraph,
    instance_id: str = "character_0",
    template_id: str = "humanoid_anime",
    height_m: float = 1.68,
    active_framing: FramingPreset = "bust",
) -> IntentContext:
    """Extrait un contexte deterministe depuis un KinematicGraph."""
    raw_positions = compute_world_positions(graph)
    node_positions: dict[str, Vec3] = {
        nid: (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4))
        for nid, pos in raw_positions.items()
    }
    return IntentContext(
        instance_id=instance_id,
        template_id=template_id,
        height_m=height_m,
        available_nodes=list(graph.topo_order),
        available_sockets=_collect_socket_ids(graph),
        current_node_positions=node_positions,
        active_framing=active_framing,
    )


def _scaled_vec3(x: float, y: float, z: float, scale: float) -> Vec3:
    return (round(x * scale, 4), round(y * scale, 4), round(z * scale, 4))


def expand_pose_preset(
    preset_name: str,
    height_m: float,
    instance_id: str,
) -> list[KinematicCommand]:
    """Convertit un nom de preset de pose en commandes IK deterministes calibrees."""
    if preset_name not in POSE_PRESETS:
        raise ValueError(
            f"Preset de pose inconnu : '{preset_name}'. Presets valides : {POSE_PRESETS}."
        )
    if preset_name == "neutral":
        return []

    s = float(height_m) / 1.66
    cmds: list[KinematicCommand] = []

    if preset_name == "wave_right":
        cmds.append(
            KinematicCommand(
                action="set_ik_target",
                instance_id=instance_id,
                node_id="hand_r",
                target_position=_scaled_vec3(-0.34, 1.54, 0.16, s),
                pole_vector=(-0.35, 1.0, -0.15),
            )
        )
    elif preset_name == "wave_left":
        cmds.append(
            KinematicCommand(
                action="set_ik_target",
                instance_id=instance_id,
                node_id="hand_l",
                target_position=_scaled_vec3(0.34, 1.54, 0.16, s),
                pole_vector=(0.35, 1.0, -0.15),
            )
        )
    elif preset_name == "hands_on_hips":
        cmds.extend(
            [
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_r",
                    target_position=_scaled_vec3(-0.22, 0.98, 0.05, s),
                    pole_vector=(-0.55, 0.5, -0.25),
                ),
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_l",
                    target_position=_scaled_vec3(0.22, 0.98, 0.05, s),
                    pole_vector=(0.55, 0.5, -0.25),
                ),
            ]
        )
    elif preset_name == "crossed_arms":
        cmds.extend(
            [
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_r",
                    target_position=_scaled_vec3(0.10, 1.16, 0.24, s),
                    pole_vector=(-0.35, 0.8, 0.0),
                ),
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_l",
                    target_position=_scaled_vec3(-0.10, 1.16, 0.24, s),
                    pole_vector=(0.35, 0.8, 0.0),
                ),
            ]
        )
    elif preset_name == "point_forward":
        cmds.append(
            KinematicCommand(
                action="set_ik_target",
                instance_id=instance_id,
                node_id="hand_r",
                target_position=_scaled_vec3(-0.16, 1.32, 0.44, s),
                pole_vector=(-0.35, 0.8, -0.20),
            )
        )
    elif preset_name == "thinking":
        cmds.extend(
            [
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_r",
                    target_position=_scaled_vec3(-0.04, 1.38, 0.22, s),
                    pole_vector=(-0.35, 0.7, 0.15),
                ),
                KinematicCommand(
                    action="set_look_at",
                    instance_id=instance_id,
                    node_id="head",
                    target_position=_scaled_vec3(0.25, 1.55, 1.40, s),
                ),
            ]
        )
    elif preset_name == "raised_hands":
        cmds.extend(
            [
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_r",
                    target_position=_scaled_vec3(-0.30, 1.68, 0.12, s),
                    pole_vector=(-0.35, 1.0, -0.15),
                ),
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_l",
                    target_position=_scaled_vec3(0.30, 1.68, 0.12, s),
                    pole_vector=(0.35, 1.0, -0.15),
                ),
            ]
        )
    elif preset_name == "ready_stance":
        cmds.extend(
            [
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_r",
                    target_position=_scaled_vec3(-0.14, 1.18, 0.32, s),
                    pole_vector=(-0.35, 0.9, -0.15),
                ),
                KinematicCommand(
                    action="set_ik_target",
                    instance_id=instance_id,
                    node_id="hand_l",
                    target_position=_scaled_vec3(0.18, 1.24, 0.30, s),
                    pole_vector=(0.35, 0.9, -0.15),
                ),
            ]
        )

    return cmds


def _is_finite_vec3(vec: Vec3, bound: float | None = None) -> bool:
    for coord in vec:
        if not math.isfinite(coord):
            return False
        if bound is not None and abs(coord) > bound:
            return False
    return True


def validate_and_sanitize_batch(
    batch: KinematicCommandBatch,
    graph: KinematicGraph,
) -> tuple[KinematicCommandBatch, list[str]]:
    """Valide et filtre les commandes cinematiques contre un graphe deterministe."""
    accepted: list[KinematicCommand] = []
    warnings: list[str] = []
    valid_sockets = set(_collect_socket_ids(graph))

    for idx, cmd in enumerate(batch.commands):
        action = cmd.action
        if action in ("set_ik_target", "set_look_at"):
            if cmd.node_id is None or cmd.node_id not in graph.nodes:
                warnings.append(
                    f"Commande #{idx} ({action}) ignoree : noeud '{cmd.node_id}' inexistant."
                )
                continue
            if cmd.target_position is None or not _is_finite_vec3(cmd.target_position, bound=10.0):
                warnings.append(
                    f"Commande #{idx} ({action}) ignoree : "
                    "target_position invalide ou hors bornes [-10, 10]."
                )
                continue
            clean_cmd = cmd
            if cmd.pole_vector is not None and not _is_finite_vec3(cmd.pole_vector, bound=100.0):
                warnings.append(
                    f"Commande #{idx} ({action}) : pole_vector non fini ignore."
                )
                clean_cmd = cmd.model_copy(update={"pole_vector": None})
            accepted.append(clean_cmd)

        elif action == "set_fk_rotation":
            if cmd.node_id is None or cmd.node_id not in graph.nodes:
                warnings.append(
                    f"Commande #{idx} (set_fk_rotation) ignoree : noeud '{cmd.node_id}' inexistant."
                )
                continue
            q = cmd.target_rotation_xyzw
            if q is None or not all(math.isfinite(c) for c in q):
                warnings.append(
                    f"Commande #{idx} (set_fk_rotation) ignoree : quaternion manquant ou non fini."
                )
                continue
            norm = math.sqrt(sum(c * c for c in q))
            if norm <= 1e-8:
                warnings.append(
                    f"Commande #{idx} (set_fk_rotation) ignoree : quaternion de norme nulle."
                )
                continue
            unit_q = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)
            accepted.append(cmd.model_copy(update={"target_rotation_xyzw": unit_q}))

        elif action == "apply_pose_preset":
            if cmd.preset_name is None or cmd.preset_name not in POSE_PRESETS:
                warnings.append(
                    f"Commande #{idx} (apply_pose_preset) ignoree : "
                    f"preset '{cmd.preset_name}' inconnu."
                )
                continue
            accepted.append(cmd)

        elif action == "set_framing":
            if cmd.framing_preset is None:
                warnings.append(
                    f"Commande #{idx} (set_framing) ignoree : framing_preset manquant."
                )
                continue
            accepted.append(cmd)

        elif action == "attach_socket":
            if cmd.socket_id is None or cmd.socket_id not in valid_sockets:
                warnings.append(
                    f"Commande #{idx} (attach_socket) ignoree : "
                    f"socket '{cmd.socket_id}' inexistant."
                )
                continue
            accepted.append(cmd)

        elif action == "set_expression":
            tag = (cmd.expression_tag or "").strip().lower()
            if not tag:
                warnings.append(
                    f"Commande #{idx} (set_expression) ignoree : expression_tag vide."
                )
                continue
            accepted.append(cmd.model_copy(update={"expression_tag": tag}))

    sanitized = KinematicCommandBatch(
        source=batch.source,
        raw_prompt=batch.raw_prompt,
        commands=accepted,
    )
    return sanitized, warnings


class BaseIntentCompiler(ABC):
    """Interface abstraite des compilateurs d'intention langage naturel -> contraintes 3D."""

    name: Literal["rule_compiler", "llm_compiler"]

    @abstractmethod
    def compile(self, prompt: str, context: IntentContext) -> KinematicCommandBatch:
        """Traduit un prompt utilisateur en lot de commandes cinematiques."""
