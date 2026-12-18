"""tests/test_ui_controller.py — Tests du controleur physique 3D et du viewport Viser."""

from __future__ import annotations

import socket
import sys

import numpy as np
import pytest

import src.ui as ui
from src.schemas import FramingPreset
from src.ui import (
    PhysicsSandboxController,
    ViserPhysicsApp,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from src.ui.controller import COLLISION_RED, SolverName


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_ui_module_has_zero_ai_imports() -> None:
    assert hasattr(ui, "PhysicsSandboxController")
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules
    assert "transformers" not in sys.modules


def test_quaternion_xyzw_wxyz_roundtrip() -> None:
    q_xyzw = (0.1, -0.2, 0.3, 0.92736185)
    q_wxyz = xyzw_to_wxyz(q_xyzw)
    assert q_wxyz[0] == pytest.approx(q_xyzw[3])
    restored = wxyz_to_xyzw(q_wxyz)
    assert np.allclose(restored, q_xyzw, atol=1e-8)


def test_controller_loads_all_five_templates() -> None:
    ctrl = PhysicsSandboxController()
    for tmpl in (
        "humanoid_anime",
        "humanoid_realistic",
        "prop_articulated",
        "prop_rigid",
        "decor_stage",
    ):
        snap = ctrl.load_template(tmpl)
        assert snap.template_id == tmpl
        assert len(snap.meshes) >= 1
        assert snap.skeleton_segments.ndim == 3
        assert snap.skeleton_segments.shape[1:] == (2, 3)
        assert np.all(np.isfinite(snap.com_world))


@pytest.mark.parametrize("solver", ["dls", "fabrik", "ccd"])
def test_controller_ik_effector_and_prop_articulated(solver: SolverName) -> None:
    ctrl = PhysicsSandboxController(template_id="humanoid_anime", solver_name=solver)
    snap = ctrl.set_effector("hand_r", enabled=True, target_position=(-0.18, 1.24, 0.30))
    assert snap.solve_report is not None
    assert snap.solve_report.effector_errors["hand_r"] < 0.02

    ctrl.load_template("prop_articulated")
    snap_prop = ctrl.set_effector("seg_2", enabled=True, target_position=(0.0, 0.65, 0.25))
    assert snap_prop.solve_report is not None
    assert np.isfinite(snap_prop.solve_report.max_position_error_m)


def test_controller_attach_prop_follows_socket() -> None:
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    snap = ctrl.set_attach_prop(True)
    assert len(snap.attached_prop_meshes) >= 1
    assert "hand_r_grip" in snap.socket_transforms

    snap_detached = ctrl.set_attach_prop(False)
    assert snap_detached.attached_prop_meshes == {}


def test_controller_physics_scenarios_and_undo_redo() -> None:
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")

    # 1. Contact sol (grounding active vs desactive)
    snap_grounded = ctrl.trigger_grounding_test(lift_m=0.40)
    assert float(snap_grounded.joint_positions["foot_l_sole"][1]) == pytest.approx(0.0, abs=1e-4)

    ctrl.set_heuristics_flags(grounding=False)
    snap_floating = ctrl.trigger_grounding_test(lift_m=0.40)
    assert float(snap_floating.joint_positions["foot_l_sole"][1]) == pytest.approx(0.40, abs=1e-4)
    ctrl.set_heuristics_flags(grounding=True)

    # 2. Equilibre (warn vs warn_and_project)
    ctrl.set_heuristics_flags(balance_mode="warn")
    snap_warn = ctrl.trigger_balance_test(lean_deg=80.0)
    assert snap_warn.is_balanced is False
    assert any(iss.rule_name == "balance" for iss in snap_warn.heuristic_report.issues)

    ctrl.set_heuristics_flags(balance_mode="warn_and_project")
    snap_proj = ctrl.trigger_balance_test(lean_deg=80.0)
    assert any(
        iss.rule_name == "balance" and iss.severity == "corrected"
        for iss in snap_proj.heuristic_report.issues
    )

    # 3. Auto-collision -> noeuds en rouge vif
    snap_col = ctrl.trigger_collision_test()
    assert any(iss.rule_name == "collision" for iss in snap_col.heuristic_report.issues)
    assert any(color == COLLISION_RED for _, color in snap_col.meshes.values())

    # 4. Prise a deux mains + regard + accessoire
    snap_two = ctrl.trigger_two_hands_test()
    assert snap_two.solve_report is not None
    assert snap_two.solve_report.effector_errors["hand_r"] < 0.025
    assert snap_two.solve_report.effector_errors["hand_l"] < 0.025
    assert len(snap_two.attached_prop_meshes) >= 1

    # 5. FK + Undo / Redo + Diagnostic Markdown + Camera presets
    ctrl.reset_pose()
    snap_fk = ctrl.set_fk_euler_deg("head", 15.0, 20.0, 0.0, clamp=True)
    head_rot_after = ctrl.graph.local_rotations["head"].copy()
    assert not np.allclose(head_rot_after, [0.0, 0.0, 0.0, 1.0])
    assert "Template" in ctrl.format_diagnostic_markdown()

    ctrl.undo()
    assert np.allclose(ctrl.graph.local_rotations["head"], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    ctrl.redo()
    assert np.allclose(ctrl.graph.local_rotations["head"], head_rot_after, atol=1e-6)

    presets: tuple[FramingPreset, ...] = ("closeup", "bust", "waist", "full_body", "three_quarter")
    for preset in presets:
        cam = ctrl.compute_camera_for_preset(preset)
        assert cam.far > cam.near
    assert len(snap_fk.meshes) > 0


def test_viser_app_smoke_sync_and_stop() -> None:
    port = _free_local_port()
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    app = ViserPhysicsApp(ctrl, host="127.0.0.1", port=port)
    try:
        app.sync_scene(ctrl.trigger_collision_test())
        app.sync_scene(ctrl.load_template("prop_articulated"))
    finally:
        app.stop()
