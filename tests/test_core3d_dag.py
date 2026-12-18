"""tests/test_core3d_dag.py — Tests unitaires maths SE(3), Swing-Twist, DAG, rigs et sockets."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import src.core3d as core3d
from src.core3d import (
    RIG_TEMPLATES,
    KinematicGraph,
    attach_child_graph_to_socket,
    build_posed_meshes,
    build_rig,
    clamp_joint_rotation,
    clamp_joint_translation,
    compute_world_positions,
)
from src.core3d.math.transforms import (
    clamp_swing_twist,
    compose_se3,
    decompose_se3,
    orthonormal_basis_from_axis,
    quat_from_axis_angle,
    quat_multiply,
    quat_rotate_vec,
    quat_to_rotvec,
    swing_twist_decompose,
)
from src.schemas import JointSpec, MorphologicalParams


def test_core3d_has_strict_zero_ai_imports() -> None:
    assert hasattr(core3d, "RIG_TEMPLATES")
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules
    assert "transformers" not in sys.modules


def test_se3_and_quaternion_roundtrip() -> None:
    t = np.array([1.25, -0.4, 3.5], dtype=np.float64)
    q = quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(60.0))
    mat = compose_se3(t, q)
    t2, q2 = decompose_se3(mat)
    assert np.allclose(t, t2, atol=1e-10)
    assert abs(float(np.dot(q, q2))) == pytest.approx(1.0, abs=1e-10)

    v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_rot = quat_rotate_vec(q, v)
    expected = np.array([math.sin(math.radians(60.0)), 0.0, math.cos(math.radians(60.0))])
    assert np.allclose(v_rot, expected, atol=1e-10)


def test_swing_twist_decompose_and_clamp_invariants() -> None:
    rng = np.random.default_rng(42)
    twist_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    u, b, a = orthonormal_basis_from_axis(twist_axis)
    twist_bounds = (-0.7, 0.9)
    swing_cone = (0.8, 0.5)

    for _ in range(50):
        raw = rng.normal(size=4)
        raw /= np.linalg.norm(raw)
        q_swing, q_twist = swing_twist_decompose(raw, twist_axis)
        rebuilt = quat_multiply(q_swing, q_twist)
        assert abs(float(np.dot(rebuilt, raw))) == pytest.approx(1.0, abs=1e-8)

        clamped = clamp_swing_twist(
            raw,
            twist_axis=twist_axis,
            twist_bounds_rad=twist_bounds,
            swing_cone_rad=swing_cone,
        )
        cs, ct = swing_twist_decompose(clamped, twist_axis)
        ang_t = 2.0 * math.atan2(float(np.dot(ct[:3], a)), float(ct[3]))
        ang_t = math.atan2(math.sin(ang_t), math.cos(ang_t))
        assert twist_bounds[0] - 1e-6 <= ang_t <= twist_bounds[1] + 1e-6

        rv_s = quat_to_rotvec(cs)
        ax = float(np.dot(rv_s, u))
        ay = float(np.dot(rv_s, b))
        assert (ax / swing_cone[0]) ** 2 + (ay / swing_cone[1]) ** 2 <= 1.0 + 1e-6


def test_all_six_joint_types_clamping() -> None:
    q_rand = quat_from_axis_angle([1.0, 1.0, 0.0], 2.0)

    # FIXED
    assert np.allclose(
        clamp_joint_rotation(JointSpec(type="FIXED"), q_rand),
        [0.0, 0.0, 0.0, 1.0],
        atol=1e-8,
    )

    # REVOLUTE : pas de swing orthogonal, angle borne dans [0.0, 2.55]
    rev_spec = JointSpec(type="REVOLUTE", axis=(-1.0, 0.0, 0.0), angle_bounds_rad=(0.0, 2.55))
    rev_clamped = clamp_joint_rotation(rev_spec, q_rand)
    rv = quat_to_rotvec(rev_clamped)
    assert abs(float(rv[1])) < 1e-6 and abs(float(rv[2])) < 1e-6

    # UNIVERSAL : 2 DDL bornes
    uni_spec = JointSpec(
        type="UNIVERSAL",
        axis=(1.0, 0.0, 0.0),
        twist_axis=(0.0, 0.0, 1.0),
        axis_1_bounds_rad=(-0.5, 0.5),
        axis_2_bounds_rad=(-0.3, 0.3),
    )
    uni_clamped = clamp_joint_rotation(uni_spec, q_rand)
    rv_u = quat_to_rotvec(uni_clamped)
    assert -0.5 - 1e-6 <= float(rv_u[0]) <= 0.5 + 1e-6
    assert abs(float(rv_u[1])) < 1e-6
    assert -0.3 - 1e-6 <= float(rv_u[2]) <= 0.3 + 1e-6

    # BALL_SOCKET
    ball_spec = JointSpec(
        type="BALL_SOCKET",
        twist_axis=(0.0, 1.0, 0.0),
        twist_bounds_rad=(-0.4, 0.4),
        swing_cone_rad=(0.6, 0.6),
    )
    ball_clamped = clamp_joint_rotation(ball_spec, q_rand)
    assert float(np.linalg.norm(ball_clamped)) == pytest.approx(1.0, abs=1e-8)

    # PRISMATIC
    pris_spec = JointSpec(
        type="PRISMATIC",
        axis=(0.0, 1.0, 0.0),
        translation_bounds_m=(-0.2, 0.3),
    )
    assert np.allclose(
        clamp_joint_translation(pris_spec, [1.5, 0.9, -2.0]),
        [0.0, 0.3, 0.0],
        atol=1e-8,
    )

    # FREE
    free_clamped = clamp_joint_rotation(JointSpec(type="FREE"), q_rand)
    assert abs(float(np.dot(free_clamped, q_rand))) == pytest.approx(1.0, abs=1e-8)


def test_all_rig_templates_and_socket_attachment() -> None:
    expected = {
        "humanoid_anime",
        "humanoid_realistic",
        "prop_rigid",
        "prop_articulated",
        "decor_stage",
    }
    assert expected.issubset(set(RIG_TEMPLATES.keys()))

    # Proxy nu sans tenue vs avec manteau
    nude_schema = build_rig(
        "humanoid_anime",
        "alice_nude",
        MorphologicalParams(height_m=1.66, outfit_silhouette_preset="none"),
    )
    assert "outfit_coat_shell" not in {n.node_id for n in nude_schema.nodes}

    coat_schema = build_rig(
        "humanoid_anime",
        "alice_coat",
        MorphologicalParams(height_m=1.66, outfit_silhouette_preset="trench_coat"),
    )
    assert "outfit_coat_shell" in {n.node_id for n in coat_schema.nodes}

    graph = KinematicGraph(coat_schema)
    positions = compute_world_positions(graph)
    assert float(positions["foot_l_sole"][1]) == pytest.approx(0.0, abs=1e-6)
    assert float(positions["foot_r_sole"][1]) == pytest.approx(0.0, abs=1e-6)
    assert float(positions["head"][1]) > 1.35

    meshes = build_posed_meshes(graph)
    assert len(meshes) >= 15
    assert all(len(m.vertices) > 0 and len(m.faces) > 0 for m in meshes.values())

    # Attachement d'un accessoire au socket de main droite
    sword_graph = KinematicGraph(build_rig("prop_rigid", "katana"))
    socket_world = attach_child_graph_to_socket(graph, "hand_r_grip", sword_graph, "prop")
    sword_pos = compute_world_positions(sword_graph)["prop_root"]
    assert np.allclose(sword_pos, socket_world[:3, 3], atol=1e-8)

    # Categorie refusee par le socket
    with pytest.raises(ValueError, match="refusee"):
        attach_child_graph_to_socket(graph, "hand_r_grip", sword_graph, "decor")

    # Verification des autres templates
    for tmpl in ("humanoid_realistic", "prop_articulated", "decor_stage"):
        g = KinematicGraph(build_rig(tmpl, f"test_{tmpl}"))
        m = build_posed_meshes(g)
        assert len(m) >= 2
