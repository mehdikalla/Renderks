"""src/core3d/ik/base.py — Contrat BaseIKSolver et utilitaires communs aux solveurs IK."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.math.transforms import normalize_vec, quat_from_axis_angle
from src.schemas.contracts import SolveReport
from src.schemas.scene import EffectorTarget

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class IKConfig:
    """Hyperparametres deterministes d'un solveur de cinematique inverse."""

    damping: float = 0.05
    max_iters: int = 40
    position_tolerance_m: float = 5e-3
    orientation_tolerance_rad: float = 0.02
    nullspace_gain: float = 0.15
    max_step_rad: float = 0.35


class BaseIKSolver(Protocol):
    """Protocole de solveur de cinematique inverse contraint."""

    name: str

    def solve(
        self,
        graph: KinematicGraph,
        targets: list[EffectorTarget],
        config: IKConfig | None = None,
    ) -> SolveReport: ...


def shortest_arc_quat(vec_from: FloatArray, vec_to: FloatArray) -> FloatArray:
    """Calcule le quaternion (x, y, z, w) de plus court arc alignant vec_from sur vec_to."""
    a = normalize_vec(vec_from)
    b = normalize_vec(vec_to)
    if float(np.linalg.norm(a)) < 1e-12 or float(np.linalg.norm(b)) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 1.0 - 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = normalize_vec(np.cross(a, ortho))
        return quat_from_axis_angle(axis, math.pi)

    axis = normalize_vec(np.cross(a, b))
    angle = math.acos(dot)
    return quat_from_axis_angle(axis, angle)


def evaluate_target_errors(
    targets: list[EffectorTarget],
    world_transforms: dict[str, FloatArray],
) -> tuple[dict[str, float], float, bool]:
    """Evalue les erreurs par effecteur et indique si toutes les cibles ont converge."""
    errors: dict[str, float] = {}
    max_pos_err = 0.0
    all_converged = True

    for target in targets:
        mat = world_transforms[target.effector_node]
        eff_pos = mat[:3, 3]
        tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)

        if target.kind == "look_at":
            cur_dir = normalize_vec(mat[:3, 2])
            tgt_dir = normalize_vec(tgt_pos - eff_pos)
            err = float(np.linalg.norm(tgt_dir - cur_dir))
            errors[f"{target.effector_node}:look_at"] = err
            if err > 0.025:
                all_converged = False
        else:
            err = float(np.linalg.norm(tgt_pos - eff_pos))
            errors[target.effector_node] = err
            max_pos_err = max(max_pos_err, err)
            if err > 5e-3:
                all_converged = False

    return errors, max_pos_err, all_converged
