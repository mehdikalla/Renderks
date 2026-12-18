"""tests/test_heuristics.py — Tests unitaires des heuristiques physiques et cadrages."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.core3d import (
    HEURISTIC_RULES,
    KinematicGraph,
    build_rig,
    compute_renpy_camera,
    compute_world_positions,
    project_points_3d_to_2d,
    run_heuristics,
)
from src.core3d.math.transforms import quat_from_axis_angle
from src.schemas import MorphologicalParams
from src.schemas.scene import FramingPreset


def test_grounding_heuristic_snaps_floating_and_sunken_rig() -> None:
    schema = build_rig("humanoid_anime", "alice", MorphologicalParams(height_m=1.66))
    rule = HEURISTIC_RULES["grounding"]()

    # Personnage flottant a +0.35 m
    graph_up = KinematicGraph(schema)
    graph_up.set_root_transform((0.0, 0.35, 0.0))
    issues_up = rule.apply(graph_up)
    assert len(issues_up) == 1 and issues_up[0].severity == "corrected"
    pos_up = compute_world_positions(graph_up)
    assert float(pos_up["foot_l_sole"][1]) == pytest.approx(0.0, abs=1e-6)

    # Personnage enfonce a -0.20 m
    graph_down = KinematicGraph(schema)
    graph_down.set_root_transform((0.0, -0.20, 0.0))
    issues_down = rule.apply(graph_down)
    assert len(issues_down) == 1 and issues_down[0].severity == "corrected"
    pos_down = compute_world_positions(graph_down)
    assert float(pos_down["foot_r_sole"][1]) == pytest.approx(0.0, abs=1e-6)


def test_balance_heuristic_clean_on_neutral_and_corrects_extreme_lean() -> None:
    schema = build_rig("humanoid_anime", "alice")
    graph = KinematicGraph(schema)
    rule = HEURISTIC_RULES["balance"]()

    assert rule.apply(graph) == []

    # Inclinaison extreme du tronc vers l'avant (+Z)
    lean = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(80.0))
    graph.set_joint_rotation("spine_lower", lean, clamp=False)
    issues = rule.apply(graph)
    assert len(issues) >= 1
    assert issues[0].severity in ("corrected", "warning")


def test_collision_heuristic_clean_on_neutral_and_detects_arm_in_chest() -> None:
    schema = build_rig("humanoid_anime", "alice", MorphologicalParams(height_m=1.66))
    graph = KinematicGraph(schema)

    neutral_report = run_heuristics(graph)
    assert neutral_report.passed is True
    assert neutral_report.issues == []

    # Rotation forcee du bras droit vers l'interieur (+Z -> vers torse +X)
    inward = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(38.0))
    graph.set_joint_rotation("shoulder_r", inward, clamp=True)
    col_issues = HEURISTIC_RULES["collision"]().apply(graph)
    assert len(col_issues) >= 1
    assert any(
        "chest" in iss.affected_nodes or "pelvis" in iss.affected_nodes
        for iss in col_issues
    )


def test_renpy_framing_presets_order_and_head_visibility() -> None:
    schema = build_rig("humanoid_anime", "alice", MorphologicalParams(height_m=1.66))
    graph = KinematicGraph(schema)
    head_pos = compute_world_positions(graph)["head"].reshape(1, 3)

    presets: list[FramingPreset] = ["closeup", "bust", "waist", "full_body", "three_quarter"]
    distances: dict[FramingPreset, float] = {}

    for preset in presets:
        cam = compute_renpy_camera(graph, preset=preset, resolution=(1024, 1024))
        dist = float(np.linalg.norm(np.array(cam.position) - np.array(cam.look_at)))
        distances[preset] = dist

        pixels, depths, visible = project_points_3d_to_2d(head_pos, cam)
        assert bool(visible[0]) is True, f"Tete non visible pour preset '{preset}'"
        assert float(depths[0]) > 0.0
        assert 0.0 <= float(pixels[0, 0]) < 1024.0
        assert 0.0 <= float(pixels[0, 1]) < 1024.0

    assert distances["closeup"] < distances["bust"] < distances["waist"] < distances["full_body"]
