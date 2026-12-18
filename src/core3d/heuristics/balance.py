"""src/core3d/heuristics/balance.py — Verification d'equilibre du centre de masse."""

from __future__ import annotations

import numpy as np

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_center_of_mass, compute_world_transforms
from src.core3d.math.transforms import quat_from_rotvec, quat_multiply, quat_to_rotvec
from src.schemas.contracts import HeuristicIssue


class BalanceHeuristic:
    """Controle la projection horizontale (X, Z) du centre de masse sur les appuis."""

    name = "balance"

    def _compute_support_offset(self, graph: KinematicGraph) -> tuple[float, list[str]]:
        cfg = graph.schema.heuristics.grounding
        transforms = compute_world_transforms(graph)
        contacts = [nid for nid in cfg.contact_nodes if nid in transforms]
        if not contacts:
            return 0.0, []

        com = compute_center_of_mass(graph, transforms)
        com_xz = com[[0, 2]]
        pts_xz = np.asarray([transforms[nid][[0, 2], 3] for nid in contacts], dtype=np.float64)

        min_xz = pts_xz.min(axis=0)
        max_xz = pts_xz.max(axis=0)
        clamped_xz = np.clip(com_xz, min_xz, max_xz)
        offset = float(np.linalg.norm(com_xz - clamped_xz))
        return offset, contacts

    def apply(self, graph: KinematicGraph) -> list[HeuristicIssue]:
        cfg = graph.schema.heuristics.balance
        if not cfg.enabled:
            return []

        offset, contacts = self._compute_support_offset(graph)
        if not contacts or offset <= cfg.max_com_offset_m:
            return []

        if cfg.mode == "warn":
            return [
                HeuristicIssue(
                    rule_name=self.name,
                    severity="warning",
                    message=(
                        f"Centre de masse decale de {offset:.3f} m hors du polygone d'appui "
                        f"(seuil {cfg.max_com_offset_m:.3f} m)."
                    ),
                    affected_nodes=contacts,
                )
            ]

        # Mode warn_and_project : rappel progressif du buste/hanches vers la verticale d'equilibre
        corrective_nodes: list[str] = [
            nid
            for nid in ("spine_lower", "chest", "hip_l", "hip_r")
            if nid in graph.nodes and graph.nodes[nid].joint.type != "FIXED"
        ]
        initial_offset = offset
        if corrective_nodes:
            for _ in range(12):
                for nid in corrective_nodes:
                    rv = quat_to_rotvec(graph.local_rotations[nid])
                    # Reduction de 35% de l'ecart angulaire a chaque passe
                    q_step = quat_from_rotvec(-0.35 * rv)
                    q_next = quat_multiply(graph.local_rotations[nid], q_step)
                    graph.set_joint_rotation(nid, q_next, clamp=True)
                offset, _ = self._compute_support_offset(graph)
                if offset <= cfg.max_com_offset_m:
                    break

        if offset <= cfg.max_com_offset_m:
            return [
                HeuristicIssue(
                    rule_name=self.name,
                    severity="corrected",
                    message=(
                        f"Equilibre corrige par projection posturale "
                        f"(deport {initial_offset:.3f} m -> {offset:.3f} m)."
                    ),
                    affected_nodes=corrective_nodes,
                )
            ]

        return [
            HeuristicIssue(
                rule_name=self.name,
                severity="warning",
                message=(
                    f"Desequilibre persistant malgre projection ({initial_offset:.3f} m -> "
                    f"{offset:.3f} m > {cfg.max_com_offset_m:.3f} m)."
                ),
                affected_nodes=contacts,
            )
        ]
