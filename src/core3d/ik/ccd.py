"""src/core3d/ik/ccd.py — Solveur IK Cyclic Coordinate Descent (baseline deterministe)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.ik.base import IKConfig, evaluate_target_errors, shortest_arc_quat
from src.core3d.math.transforms import (
    matrix_to_quat,
    normalize_vec,
    quat_conjugate,
    quat_from_rotvec,
    quat_multiply,
    quat_to_rotvec,
)
from src.schemas.contracts import SolveReport
from src.schemas.scene import EffectorTarget

FloatArray = NDArray[np.float64]


class CCDIKSolver:
    """Solveur Cyclic Coordinate Descent respectant les bornes articulaires."""

    name = "ccd"

    def solve(
        self,
        graph: KinematicGraph,
        targets: list[EffectorTarget],
        config: IKConfig | None = None,
    ) -> SolveReport:
        cfg = config or IKConfig(max_iters=graph.schema.heuristics.ik_max_iters)
        if not targets:
            transforms = compute_world_transforms(graph)
            errors, max_err, converged = evaluate_target_errors(targets, transforms)
            return SolveReport(
                solver_name=self.name,
                converged=converged,
                iterations=0,
                max_position_error_m=max_err,
                effector_errors=errors,
                joint_rotations_xyzw=graph.get_all_rotations_xyzw(),
            )

        iterations_used = 0
        for it in range(cfg.max_iters):
            iterations_used = it + 1
            transforms = compute_world_transforms(graph)
            errors, max_pos_err, all_ok = evaluate_target_errors(targets, transforms)
            if all_ok and max_pos_err <= cfg.position_tolerance_m:
                return SolveReport(
                    solver_name=self.name,
                    converged=True,
                    iterations=it,
                    max_position_error_m=max_pos_err,
                    effector_errors=errors,
                    joint_rotations_xyzw=graph.get_all_rotations_xyzw(),
                )

            for target in targets:
                if target.kind == "look_at":
                    transforms = compute_world_transforms(graph)
                    mat = transforms[target.effector_node]
                    cur_dir = normalize_vec(mat[:3, 2])
                    tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)
                    tgt_dir = normalize_vec(tgt_pos - mat[:3, 3])
                    q_delta_world = shortest_arc_quat(cur_dir, tgt_dir)
                    q_world = matrix_to_quat(mat[:3, :3])
                    dq_local = quat_multiply(
                        quat_conjugate(q_world), quat_multiply(q_delta_world, q_world)
                    )
                    q_next = quat_multiply(graph.local_rotations[target.effector_node], dq_local)
                    graph.set_joint_rotation(target.effector_node, q_next, clamp=True)
                    continue

                chain = graph.get_chain(target.effector_node)
                tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)

                for nid in reversed(chain[:-1]):
                    if graph.nodes[nid].joint.type in ("FIXED", "PRISMATIC", "FREE"):
                        continue
                    transforms = compute_world_transforms(graph)
                    j_pos = transforms[nid][:3, 3]
                    eff_pos = transforms[target.effector_node][:3, 3]
                    v_eff = eff_pos - j_pos
                    v_tgt = tgt_pos - j_pos
                    if float(np.linalg.norm(v_eff)) < 1e-9 or float(np.linalg.norm(v_tgt)) < 1e-9:
                        continue

                    q_delta_world = shortest_arc_quat(v_eff, v_tgt)
                    rv = quat_to_rotvec(q_delta_world)
                    ang = float(np.linalg.norm(rv))
                    if ang > cfg.max_step_rad:
                        q_delta_world = quat_from_rotvec(rv * (cfg.max_step_rad / ang))

                    q_world = matrix_to_quat(transforms[nid][:3, :3])
                    dq_local = quat_multiply(
                        quat_conjugate(q_world), quat_multiply(q_delta_world, q_world)
                    )
                    q_next = quat_multiply(graph.local_rotations[nid], dq_local)
                    graph.set_joint_rotation(nid, q_next, clamp=True)

        transforms = compute_world_transforms(graph)
        errors, max_pos_err, all_ok = evaluate_target_errors(targets, transforms)
        converged = all_ok and (max_pos_err <= cfg.position_tolerance_m)
        return SolveReport(
            solver_name=self.name,
            converged=converged,
            iterations=iterations_used,
            max_position_error_m=max_pos_err,
            effector_errors=errors,
            joint_rotations_xyzw=graph.get_all_rotations_xyzw(),
        )
