"""src/core3d/heuristics/base.py — Protocole BaseHeuristicRule et orchestrateur."""

from __future__ import annotations

from typing import Protocol

from src.core3d.graph.dag import KinematicGraph
from src.core3d.heuristics.balance import BalanceHeuristic
from src.core3d.heuristics.collision import CollisionAvoidanceHeuristic
from src.core3d.heuristics.grounding import GroundContactHeuristic
from src.schemas.contracts import HeuristicIssue, HeuristicReport


class BaseHeuristicRule(Protocol):
    """Protocole pour une regle heuristique physique ou de cadrage."""

    name: str

    def apply(self, graph: KinematicGraph) -> list[HeuristicIssue]: ...


HEURISTIC_RULES: dict[str, type[BaseHeuristicRule]] = {
    "grounding": GroundContactHeuristic,
    "balance": BalanceHeuristic,
    "collision": CollisionAvoidanceHeuristic,
}


def run_heuristics(
    graph: KinematicGraph,
    rule_names: list[str] | None = None,
) -> HeuristicReport:
    """Execute les heuristiques deterministes sur le graphe et retourne un rapport agrege."""
    selected = rule_names if rule_names is not None else ["grounding", "balance", "collision"]
    issues: list[HeuristicIssue] = []

    for rule_name in selected:
        if rule_name not in HEURISTIC_RULES:
            raise KeyError(f"Regle heuristique '{rule_name}' introuvable.")
        rule = HEURISTIC_RULES[rule_name]()
        issues.extend(rule.apply(graph))

    has_blocking = any(issue.severity in ("warning", "error") for issue in issues)
    return HeuristicReport(passed=not has_blocking, issues=issues)
