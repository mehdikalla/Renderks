"""tests/test_core3d_ik.py — Tests unitaires des solveurs IK contraints (DLS, FABRIK, CCD)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core3d import (
    IK_SOLVERS,
    IKConfig,
    KinematicGraph,
    build_rig,
    compute_world_transforms,
)
from src.core3d.math.transforms import normalize_vec, quat_to_rotvec
from src.schemas import EffectorTarget, MorphologicalParams


@pytest.mark.parametrize("solver_name", ["dls", "fabrik", "ccd"])
def test_ik_solvers_reach_arm_target_within_elbow_bounds(solver_name: str) -> None:
    schema = build_rig("humanoid_anime", "alice", MorphologicalParams(height_m=1.66))
    graph = KinematicGraph(schema)
    solver = IK_SOLVERS[solver_name]()

    # Cible devant le torse a portee du bras droit
    target_pos = (-0.18, 1.25, 0.32)
    targets = [EffectorTarget(effector_node="hand_r", kind="position", target_position=target_pos)]

    cfg = IKConfig(max_iters=80, position_tolerance_m=0.015)
    report = solver.solve(graph, targets, config=cfg)

    assert report.effector_errors["hand_r"] < 0.015

    # Verification stricte des bornes du coude [0.0, 2.55] autour de (-1, 0, 0)
    elbow_rv = quat_to_rotvec(graph.local_rotations["elbow_r"])
    elbow_angle = float(np.dot(elbow_rv, np.array([-1.0, 0.0, 0.0])))
    assert -1e-5 <= elbow_angle <= 2.55 + 1e-5
    assert abs(float(elbow_rv[1])) < 1e-5
    assert abs(float(elbow_rv[2])) < 1e-5


def test_dls_multi_effector_two_hands_and_look_at() -> None:
    schema = build_rig("humanoid_anime", "alice_two_hands", MorphologicalParams(height_m=1.66))
    graph = KinematicGraph(schema)
    solver = IK_SOLVERS["dls"]()

    shared_grip = (0.0, 1.22, 0.34)
    look_target = (0.45, 1.52, 1.40)

    targets = [
        EffectorTarget(
            effector_node="hand_r",
            kind="position",
            target_position=shared_grip,
            pole_vector=(-0.35, 1.05, 0.05),
        ),
        EffectorTarget(
            effector_node="hand_l",
            kind="position",
            target_position=shared_grip,
            pole_vector=(0.35, 1.05, 0.05),
        ),
        EffectorTarget(
            effector_node="head",
            kind="look_at",
            target_position=look_target,
            weight=0.8,
        ),
    ]

    report = solver.solve(graph, targets, config=IKConfig(max_iters=80, position_tolerance_m=0.015))
    assert report.effector_errors["hand_r"] < 0.02
    assert report.effector_errors["hand_l"] < 0.02

    transforms = compute_world_transforms(graph)
    head_mat = transforms["head"]
    cur_dir = normalize_vec(head_mat[:3, 2])
    expected_dir = normalize_vec(np.array(look_target) - head_mat[:3, 3])
    assert float(np.dot(cur_dir, expected_dir)) > 0.98


@pytest.mark.parametrize("solver_name", ["dls", "fabrik", "ccd"])
def test_ik_solvers_handle_unreachable_target_without_nan(solver_name: str) -> None:
    schema = build_rig("humanoid_anime", "alice_far")
    graph = KinematicGraph(schema)
    solver = IK_SOLVERS[solver_name]()

    targets = [
        EffectorTarget(effector_node="hand_r", kind="position", target_position=(5.0, 5.0, 5.0))
    ]
    report = solver.solve(graph, targets, config=IKConfig(max_iters=30))

    assert report.converged is False
    assert np.isfinite(report.max_position_error_m)
    for rot in report.joint_rotations_xyzw.values():
        assert all(np.isfinite(v) for v in rot)
