"""src/core3d/heuristics/grounding.py — Regle deterministe de contact au sol."""

from __future__ import annotations

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_positions
from src.schemas.contracts import HeuristicIssue


class GroundContactHeuristic:
    """Aligne la hauteur racine du graphe pour poser les noeuds de contact sur floor_y."""

    name = "grounding"

    def apply(self, graph: KinematicGraph) -> list[HeuristicIssue]:
        cfg = graph.schema.heuristics.grounding
        if not cfg.enabled:
            return []

        positions = compute_world_positions(graph)
        candidates = [nid for nid in cfg.contact_nodes if nid in positions]
        if not candidates:
            candidates = list(positions.keys())
        if not candidates:
            return []

        min_y = min(float(positions[nid][1]) for nid in candidates)
        delta_y = float(cfg.floor_y) - min_y

        if abs(delta_y) <= 1e-4:
            return []

        graph.world_root_transform[1, 3] += delta_y
        return [
            HeuristicIssue(
                rule_name=self.name,
                severity="corrected",
                message=(
                    f"Ajustement vertical de {delta_y:+.4f} m pour ancrer le rig sur "
                    f"y = {cfg.floor_y:.3f} m."
                ),
                affected_nodes=candidates,
            )
        ]
