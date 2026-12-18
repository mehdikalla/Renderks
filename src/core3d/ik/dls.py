"""src/core3d/ik/dls.py — Solveur IK Damped Least Squares avec projection nullspace."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.graph.joints import joint_dof_axes
from src.core3d.ik.base import IKConfig, evaluate_target_errors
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


class DLSIKSolver:
    """Solveur IK multi-effecteurs par Levenberg-Marquardt (DLS) et rappel nullspace."""

    name = "dls"

    def solve(
        self,
        graph: KinematicGraph,
        targets: list[EffectorTarget],
        config: IKConfig | None = None,
    ) -> SolveReport:
        cfg = config or IKConfig(
            damping=graph.schema.heuristics.ik_damping,
            max_iters=graph.schema.heuristics.ik_max_iters,
            nullspace_gain=graph.schema.heuristics.ik_nullspace_gain,
        )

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

        # Collecte ordonnee des articulations mobiles concernees par les chaines
        active_set: set[str] = set()
        for target in targets:
            chain = graph.get_chain(target.effector_node)
            candidates = chain if target.kind == "look_at" else chain[:-1]
            for nid in candidates:
                if graph.nodes[nid].joint.type not in ("FIXED", "PRISMATIC", "FREE"):
                    active_set.add(nid)

        active_joints = [nid for nid in graph.topo_order if nid in active_set]
        joint_axes: list[tuple[str, list[FloatArray]]] = [
            (nid, joint_dof_axes(graph.nodes[nid].joint)) for nid in active_joints
        ]
        dof_slices: list[tuple[str, int, int, list[FloatArray]]] = []
        total_dofs = 0
        for nid, axes in joint_axes:
            if not axes:
                continue
            dof_slices.append((nid, total_dofs, total_dofs + len(axes), axes))
            total_dofs += len(axes)

        if total_dofs == 0:
            transforms = compute_world_transforms(graph)
            errors, max_err, _ = evaluate_target_errors(targets, transforms)
            return SolveReport(
                solver_name=self.name,
                converged=False,
                iterations=0,
                max_position_error_m=max_err,
                effector_errors=errors,
                joint_rotations_xyzw=graph.get_all_rotations_xyzw(),
            )

        # Precalcul des ensembles d'ancetres pour remplir rapidement le Jacobien
        ancestors_cache: dict[str, set[str]] = {}
        for target in targets:
            ancestors_cache[target.effector_node] = set(graph.get_chain(target.effector_node))

        iterations_used = 0
        for it in range(cfg.max_iters):
            iterations_used = it + 1
            transforms = compute_world_transforms(graph)

            errors, max_pos_err, all_ok = evaluate_target_errors(targets, transforms)
            pos_ok = max_pos_err <= cfg.position_tolerance_m
            if all_ok and pos_ok:
                return SolveReport(
                    solver_name=self.name,
                    converged=True,
                    iterations=it,
                    max_position_error_m=max_pos_err,
                    effector_errors=errors,
                    joint_rotations_xyzw=graph.get_all_rotations_xyzw(),
                )

            j_rows: list[FloatArray] = []
            e_blocks: list[FloatArray] = []

            for target in targets:
                eff_mat = transforms[target.effector_node]
                eff_pos = eff_mat[:3, 3]
                tgt_pos = np.asarray(target.target_position, dtype=np.float64).reshape(3)
                w = float(target.weight)
                eff_ancestors = ancestors_cache[target.effector_node]

                if target.kind == "look_at":
                    cur_dir = normalize_vec(eff_mat[:3, 2])
                    tgt_dir = normalize_vec(tgt_pos - eff_pos)
                    e_blocks.append(w * (tgt_dir - cur_dir))
                    j_block = np.zeros((3, total_dofs), dtype=np.float64)
                    for nid, start, _, axes in dof_slices:
                        if nid not in eff_ancestors:
                            continue
                        j_rot = transforms[nid][:3, :3]
                        for ax_idx, ax_local in enumerate(axes):
                            ax_world = j_rot @ ax_local
                            j_block[:, start + ax_idx] = w * np.cross(ax_world, cur_dir)
                    j_rows.append(j_block)
                    continue

                # Cible positionnelle
                e_blocks.append(w * (tgt_pos - eff_pos))
                j_block = np.zeros((3, total_dofs), dtype=np.float64)
                for nid, start, _, axes in dof_slices:
                    if nid == target.effector_node or nid not in eff_ancestors:
                        continue
                    j_pos = transforms[nid][:3, 3]
                    j_rot = transforms[nid][:3, :3]
                    lever = eff_pos - j_pos
                    for ax_idx, ax_local in enumerate(axes):
                        ax_world = j_rot @ ax_local
                        j_block[:, start + ax_idx] = w * np.cross(ax_world, lever)
                j_rows.append(j_block)

                # Orientation optionnelle pour kind == "pose"
                if target.kind == "pose" and target.target_rotation_xyzw is not None:
                    q_eff = matrix_to_quat(eff_mat[:3, :3])
                    q_tgt = np.asarray(target.target_rotation_xyzw, dtype=np.float64).reshape(4)
                    rot_err = quat_to_rotvec(quat_multiply(q_tgt, quat_conjugate(q_eff)))
                    w_rot = 0.5 * w
                    e_blocks.append(w_rot * rot_err)
                    j_rot_block = np.zeros((3, total_dofs), dtype=np.float64)
                    for nid, start, _, axes in dof_slices:
                        if nid not in eff_ancestors:
                            continue
                        j_rot = transforms[nid][:3, :3]
                        for ax_idx, ax_local in enumerate(axes):
                            j_rot_block[:, start + ax_idx] = w_rot * (j_rot @ ax_local)
                    j_rows.append(j_rot_block)

                # Pole vector doux sur l'articulation intermediaire (coude / genou)
                if target.pole_vector is not None:
                    chain = graph.get_chain(target.effector_node)
                    if len(chain) >= 3:
                        mid_node = chain[-2]
                        mid_pos = transforms[mid_node][:3, 3]
                        pole_pos = np.asarray(target.pole_vector, dtype=np.float64).reshape(3)
                        w_pole = 0.15 * w
                        e_blocks.append(w_pole * (pole_pos - mid_pos))
                        mid_ancestors = set(graph.get_chain(mid_node))
                        j_pole = np.zeros((3, total_dofs), dtype=np.float64)
                        for nid, start, _, axes in dof_slices:
                            if nid == mid_node or nid not in mid_ancestors:
                                continue
                            j_pos = transforms[nid][:3, 3]
                            j_rot = transforms[nid][:3, :3]
                            lever = mid_pos - j_pos
                            for ax_idx, ax_local in enumerate(axes):
                                ax_world = j_rot @ ax_local
                                j_pole[:, start + ax_idx] = w_pole * np.cross(ax_world, lever)
                        j_rows.append(j_pole)

            j_mat = np.vstack(j_rows)
            e_vec = np.concatenate(e_blocks)
            m_rows = j_mat.shape[0]

            jj_t = j_mat @ j_mat.T + (cfg.damping**2) * np.eye(m_rows, dtype=np.float64)
            j_pinv = j_mat.T @ np.linalg.solve(jj_t, np.eye(m_rows, dtype=np.float64))
            dtheta_primary = j_pinv @ e_vec

            # Terme de rappel nullspace vers la pose neutre (local_rotation = identite)
            theta_cur = np.zeros(total_dofs, dtype=np.float64)
            for nid, start, _, axes in dof_slices:
                rv = quat_to_rotvec(graph.local_rotations[nid])
                for ax_idx, ax_local in enumerate(axes):
                    theta_cur[start + ax_idx] = float(np.dot(rv, ax_local))

            nullspace_proj = np.eye(total_dofs, dtype=np.float64) - j_pinv @ j_mat
            dtheta = dtheta_primary + nullspace_proj @ (-cfg.nullspace_gain * theta_cur)
            dtheta = np.clip(dtheta, -cfg.max_step_rad, cfg.max_step_rad)

            for nid, start, _end, axes in dof_slices:
                local_step = np.zeros(3, dtype=np.float64)
                for ax_idx, ax_local in enumerate(axes):
                    local_step += float(dtheta[start + ax_idx]) * ax_local
                q_cur = graph.local_rotations[nid]
                q_next = quat_multiply(q_cur, quat_from_rotvec(local_step))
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
