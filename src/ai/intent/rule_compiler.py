"""src/ai/intent/rule_compiler.py — Compilateur d'intention deterministe offline (FR/EN)."""

from __future__ import annotations

import unicodedata
from typing import Literal

from src.ai.intent.base import BaseIntentCompiler, IntentContext
from src.schemas import FramingPreset, KinematicCommand, KinematicCommandBatch


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def _contains_any(haystack: str, needles: tuple[str, ...]) -> bool:
    return any(needle in haystack for needle in needles)


class RuleIntentCompiler(BaseIntentCompiler):
    """Analyseur deterministe FR/EN traduisant un prompt simple en contraintes 3D."""

    name: Literal["rule_compiler", "llm_compiler"] = "rule_compiler"

    def compile(self, prompt: str, context: IntentContext) -> KinematicCommandBatch:
        """Compile un prompt utilisateur sans appel reseau ni dependance IA."""
        text = _normalize_text(prompt)
        inst_id = context.instance_id
        s = float(context.height_m) / 1.66
        nodes = set(context.available_nodes)
        sockets = set(context.available_sockets)

        commands: list[KinematicCommand] = []

        # 1. Cadrage camera Ren'Py
        framing = self._detect_framing(text)
        if framing is not None:
            commands.append(
                KinematicCommand(
                    action="set_framing",
                    instance_id=inst_id,
                    framing_preset=framing,
                )
            )

        # 2. Preset de pose global
        preset = self._detect_pose_preset(text)
        preset_touched_nodes: set[str] = set()
        if preset is not None:
            commands.append(
                KinematicCommand(
                    action="apply_pose_preset",
                    instance_id=inst_id,
                    preset_name=preset,
                )
            )
            if preset in ("wave_right", "point_forward", "thinking"):
                preset_touched_nodes.add("hand_r")
            elif preset == "wave_left":
                preset_touched_nodes.add("hand_l")
            elif preset in ("hands_on_hips", "crossed_arms", "raised_hands", "ready_stance"):
                preset_touched_nodes.update({"hand_r", "hand_l"})
            if preset == "thinking":
                preset_touched_nodes.add("head")

        # 3. Directives explicites sur les mains (si non deja couvertes par un preset)
        if "hand_r" in nodes and "hand_r" not in preset_touched_nodes:
            if _contains_any(
                text,
                (
                    "leve la main droite",
                    "bras droit leve",
                    "main droite en haut",
                    "raise right hand",
                    "right arm up",
                ),
            ):
                commands.append(
                    KinematicCommand(
                        action="set_ik_target",
                        instance_id=inst_id,
                        node_id="hand_r",
                        target_position=(
                            round(-0.32 * s, 4),
                            round(1.56 * s, 4),
                            round(0.16 * s, 4),
                        ),
                        pole_vector=(-0.35, 1.0, -0.15),
                    )
                )
            elif _contains_any(
                text,
                ("tend le bras droit", "main droite devant", "right hand forward"),
            ):
                commands.append(
                    KinematicCommand(
                        action="set_ik_target",
                        instance_id=inst_id,
                        node_id="hand_r",
                        target_position=(
                            round(-0.16 * s, 4),
                            round(1.26 * s, 4),
                            round(0.42 * s, 4),
                        ),
                        pole_vector=(-0.35, 0.9, -0.15),
                    )
                )

        if "hand_l" in nodes and "hand_l" not in preset_touched_nodes:
            if _contains_any(
                text,
                (
                    "leve la main gauche",
                    "bras gauche leve",
                    "main gauche en haut",
                    "raise left hand",
                    "left arm up",
                ),
            ):
                commands.append(
                    KinematicCommand(
                        action="set_ik_target",
                        instance_id=inst_id,
                        node_id="hand_l",
                        target_position=(
                            round(0.32 * s, 4),
                            round(1.56 * s, 4),
                            round(0.16 * s, 4),
                        ),
                        pole_vector=(0.35, 1.0, -0.15),
                    )
                )
            elif _contains_any(
                text,
                ("tend le bras gauche", "main gauche devant", "left hand forward"),
            ):
                commands.append(
                    KinematicCommand(
                        action="set_ik_target",
                        instance_id=inst_id,
                        node_id="hand_l",
                        target_position=(
                            round(0.16 * s, 4),
                            round(1.26 * s, 4),
                            round(0.42 * s, 4),
                        ),
                        pole_vector=(0.35, 0.9, -0.15),
                    )
                )

        # 4. Direction du regard (look_at)
        if "head" in nodes:
            head_y = context.current_node_positions.get("head", (0.0, round(1.50 * s, 4), 0.0))[1]
            look_target = self._detect_look_target(text, head_y)
            if look_target is not None:
                commands.append(
                    KinematicCommand(
                        action="set_look_at",
                        instance_id=inst_id,
                        node_id="head",
                        target_position=look_target,
                    )
                )

        # 5. Expression faciale / tag Ren'Py
        expression = self._detect_expression(text)
        if expression is not None:
            commands.append(
                KinematicCommand(
                    action="set_expression",
                    instance_id=inst_id,
                    expression_tag=expression,
                )
            )

        # 6. Attachement d'accessoire sur socket
        if _contains_any(
            text,
            ("tiens", "tient", "accessoire", "epee", "lanterne", "objet", "hold", "prop", "equip"),
        ):
            use_left = _contains_any(text, ("gauche", "left"))
            if use_left and "hand_l_grip" in sockets:
                commands.append(
                    KinematicCommand(
                        action="attach_socket",
                        instance_id=inst_id,
                        socket_id="hand_l_grip",
                    )
                )
            elif "hand_r_grip" in sockets:
                commands.append(
                    KinematicCommand(
                        action="attach_socket",
                        instance_id=inst_id,
                        socket_id="hand_r_grip",
                    )
                )

        return KinematicCommandBatch(
            source="rule_compiler",
            raw_prompt=prompt,
            commands=commands,
        )

    @staticmethod
    def _detect_framing(text: str) -> FramingPreset | None:
        if _contains_any(text, ("gros plan", "closeup", "close up", "close-up", "visage")):
            return "closeup"
        if _contains_any(text, ("buste", "bust", "portrait")):
            return "bust"
        if _contains_any(text, ("taille", "mi-corps", "mi corps", "waist")):
            return "waist"
        if _contains_any(text, ("plein pied", "corps entier", "full body", "full_body", "entier")):
            return "full_body"
        if _contains_any(
            text,
            ("trois quarts", "trois-quarts", "3/4", "three quarter", "three_quarter"),
        ):
            return "three_quarter"
        return None

    @staticmethod
    def _detect_pose_preset(text: str) -> str | None:
        if _contains_any(text, ("neutre", "repos", "reset", "neutral", "a-pose")):
            return "neutral"
        if _contains_any(text, ("salue", "coucou", "fait signe", "bonjour", "wave")):
            if _contains_any(text, ("gauche", "left")):
                return "wave_left"
            return "wave_right"
        if _contains_any(
            text,
            ("mains sur les hanches", "main sur les hanches", "hanches", "hands on hips", "akimbo"),
        ):
            return "hands_on_hips"
        if _contains_any(text, ("bras croises", "croise les bras", "crossed arms")):
            return "crossed_arms"
        if _contains_any(text, ("pointe", "montre du doigt", "point forward", "pointing")):
            return "point_forward"
        if _contains_any(text, ("reflechit", "pense", "menton", "thinking", "pondering")):
            return "thinking"
        if _contains_any(
            text,
            (
                "bras leves",
                "mains en l'air",
                "mains en lair",
                "mains levees",
                "raised hands",
                "victoire",
                "victory",
            ),
        ):
            return "raised_hands"
        if _contains_any(text, ("garde", "pret", "combat", "ready stance", "action")):
            return "ready_stance"
        return None

    @staticmethod
    def _detect_look_target(text: str, head_y: float) -> tuple[float, float, float] | None:
        if _contains_any(text, ("regarde a gauche", "look left")):
            return (1.2, round(head_y, 4), 1.2)
        if _contains_any(text, ("regarde a droite", "look right")):
            return (-1.2, round(head_y, 4), 1.2)
        if _contains_any(text, ("regarde en haut", "look up")):
            return (0.0, round(head_y + 0.8, 4), 1.2)
        if _contains_any(text, ("regarde en bas", "look down")):
            return (0.0, round(head_y - 0.7, 4), 1.2)
        if _contains_any(
            text,
            ("regarde la camera", "regarde devant", "look at camera", "look forward"),
        ):
            return (0.0, round(head_y, 4), 1.8)
        return None

    @staticmethod
    def _detect_expression(text: str) -> str | None:
        if _contains_any(text, ("sourire", "souriant", "joyeux", "heureux", "happy", "smile")):
            return "happy"
        if _contains_any(text, ("triste", "pleure", "sad")):
            return "sad"
        if _contains_any(text, ("colere", "enerve", "fache", "angry")):
            return "angry"
        if _contains_any(text, ("surpris", "etonne", "choque", "surprised")):
            return "surprised"
        if _contains_any(text, ("serieux", "concentre", "determine", "serious")):
            return "serious"
        if _contains_any(text, ("timide", "gene", "rougit", "shy", "blush")):
            return "shy"
        return None
