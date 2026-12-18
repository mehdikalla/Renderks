"""src/core3d/heuristics/__init__.py — Heuristiques physiques et cadrages Ren'Py."""

from src.core3d.heuristics.balance import BalanceHeuristic
from src.core3d.heuristics.base import HEURISTIC_RULES, BaseHeuristicRule, run_heuristics
from src.core3d.heuristics.collision import (
    CollisionAvoidanceHeuristic,
    segment_segment_distance,
)
from src.core3d.heuristics.framing import compute_renpy_camera
from src.core3d.heuristics.grounding import GroundContactHeuristic

__all__ = [
    "BalanceHeuristic",
    "BaseHeuristicRule",
    "CollisionAvoidanceHeuristic",
    "GroundContactHeuristic",
    "HEURISTIC_RULES",
    "compute_renpy_camera",
    "run_heuristics",
    "segment_segment_distance",
]
