"""src/core3d/ik/fabrik.py — Solveur IK FABRIK contraint aux bornes articulaires."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.graph.joints import joint_dof_axes
from src.core3d.ik.base import IKConfig, evaluate_target_errors, shortest_arc_quat
from src.core3d.math.transforms import matrix_to_quat, normalize_vec, quat_conjugate, quat_multiply
from src.schemas.contracts import SolveReport
from src.schemas.scene import EffectorTarget

FloatArray = NDArray[np.float64]


class FABRIKIKSolver:
    """Solveur geometrique FABRIK avec reprojection stricte sur les bornes du graphe."""

    name = "fabrik"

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
                    self._solve_look_at_step(graph, target)
                    continue
                self._solve_position_chain(graph, target)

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

    def _solve_look_at_step(self, graph: KinematicGraph, target: EffectorTarget) -> None:
        transforms = compute_world_transforms(graph)
        mat = transforms[target.effector_node]
        cur_dir = normalize_vec(mat[:3, 2])
        tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)
        tgt_dir = normalize_vec(tgt_pos - mat[:3, 3])
        q_delta_world = shortest_arc_quat(cur_dir, tgt_dir)
        q_world = matrix_to_quat(mat[:3, :3])
        dq_local = quat_multiply(quat_conjugate(q_world), quat_multiply(q_delta_world, q_world))
        q_next = quat_multiply(graph.local_rotations[target.effector_node], dq_local)
        graph.set_joint_rotation(target.effector_node, q_next, clamp=True)

    def _solve_position_chain(self, graph: KinematicGraph, target: EffectorTarget) -> None:
        full_chain = graph.get_chain(target.effector_node)
        # On conserve la sous-chaine depuis le premier ancetre mobile jusqu'a l'effecteur
        start_idx = 0
        for idx, nid in enumerate(full_chain[:-1]):
            if graph.nodes[nid].joint.type not in ("FIXED", "PRISMATIC", "FREE"):
                start_idx = idx
                break
        chain = full_chain[start_idx:]
        if len(chain) < 2:
            return

        transforms = compute_world_transforms(graph)
        positions = [transforms[nid][:3, 3].copy() for nid in chain]
        lengths = [
            float(np.linalg.norm(positions[i + 1] - positions[i]))
            for i in range(len(chain) - 1)
        ]
        root_anchor = positions[0].copy()
        tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)

        # Passe arriere (effecteur -> racine)
        positions[-1] = tgt_pos.copy()
        for i in range(len(chain) - 2, -1, -1):
            direction = normalize_vec(positions[i] - positions[i + 1])
            if float(np.linalg.norm(direction)) < 1e-12:
                direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            positions[i] = positions[i + 1] + direction * lengths[i]

        # Passe avant (racine -> effecteur)
        positions[0] = root_anchor
        for i in range(len(chain) - 1):
            direction = normalize_vec(positions[i + 1] - positions[i])
            if float(np.linalg.norm(direction)) < 1e-12:
                direction = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            positions[i + 1] = positions[i] + direction * lengths[i]

        # Conversion en rotations locales bornees avec mise a jour FK a chaque joint
        for i in range(len(chain) - 1):
            nid = chain[i]
            child_id = chain[i + 1]
            if graph.nodes[nid].joint.type in ("FIXED", "PRISMATIC", "FREE"):
                continue
            transforms = compute_world_transforms(graph)
            cur_pos = transforms[nid][:3, 3]
            cur_child = transforms[child_id][:3, 3]
            v_cur = cur_child - cur_pos
            v_des = positions[i + 1] - cur_pos
            if float(np.linalg.norm(v_cur)) < 1e-9 or float(np.linalg.norm(v_des)) < 1e-9:
                continue
            q_delta_world = shortest_arc_quat(v_cur, v_des)
            q_world = matrix_to_quat(transforms[nid][:3, :3])
            dq_local = quat_multiply(
                quat_conjugate(q_world), quat_multiply(q_delta_world, q_world)
            )
            q_next = quat_multiply(graph.local_rotations[nid], dq_local)
            graph.set_joint_rotation(nid, q_next, clamp=True)

            # Si le noeud enfant est REVOLUTE (coude/genou), aligne le twist du parent
            # pour placer la cible suivante dans le plan de flexion de l'enfant.
            if (
                i + 2 < len(chain)
                and graph.nodes[child_id].joint.type == "REVOLUTE"
                and graph.nodes[nid].joint.type == "BALL_SOCKET"
            ):
                transforms = compute_world_transforms(graph)
                child_pos = transforms[child_id][:3, 3]
                v_parent = normalize_vec(child_pos - transforms[nid][:3, 3])
                b_des = positions[i + 2] - child_pos
                a_desired = normalize_vec(np.cross(v_parent, b_des))
                if float(np.linalg.norm(a_desired)) > 1e-6:
                    a_local = joint_dof_axes(graph.nodes[child_id].joint)[0]
                    a_cur = transforms[child_id][:3, :3] @ a_local
                    a_cur_perp = normalize_vec(a_cur - float(np.dot(a_cur, v_parent)) * v_parent)
                    a_des_perp = normalize_vec(
                        a_desired - float(np.dot(a_desired, v_parent)) * v_parent
                    )
                    if (
                        float(np.linalg.norm(a_cur_perp)) > 1e-6
                        and float(np.linalg.norm(a_des_perp)) > 1e-6
                    ):
                        q_twist_w = shortest_arc_quat(a_cur_perp, a_des_perp)
                        q_w_nid = matrix_to_quat(transforms[nid][:3, :3])
                        dq_twist = quat_multiply(
                            quat_conjugate(q_w_nid), quat_multiply(q_twist_w, q_w_nid)
                        )
                        q_aligned = quat_multiply(graph.local_rotations[nid], dq_twist)
                        graph.set_joint_rotation(nid, q_aligned, clamp=True)
