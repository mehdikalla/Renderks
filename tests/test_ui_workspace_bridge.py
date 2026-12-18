"""tests/test_ui_workspace_bridge.py — Tests du studio 3 onglets Viser et WorkspaceBridge."""

from __future__ import annotations

import concurrent.futures
import socket
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import viser
from PIL import Image

from src.schemas import AppConfig
from src.ui import (
    PhysicsSandboxController,
    ViserPhysicsApp,
    WorkspaceBridge,
    compose_concept_panel_grid,
    compose_passes_contact_sheet,
    composite_rgba_on_checkerboard,
)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_preview_utils_checkerboard_and_concept_grid(tmp_path: Path) -> None:
    rgba = Image.new("RGBA", (80, 120), (200, 100, 50, 180))
    comp = composite_rgba_on_checkerboard(rgba, max_size=60)
    assert comp.shape == (60, 40, 3)
    assert comp.dtype == np.uint8

    p1 = tmp_path / "var_01.png"
    p2 = tmp_path / "var_02.png"
    rgba.save(p1)
    rgba.save(p2)
    grid = compose_concept_panel_grid([("var_01", p1), ("var_02", p2)], tile_size=100)
    assert grid.shape == (100, 200, 3)

    empty_grid = compose_concept_panel_grid([], tile_size=100)
    assert empty_grid.shape == (100, 200, 3)


def test_workspace_bridge_live_passes_and_full_studio_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
    )
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    bridge = WorkspaceBridge(config=cfg, controller=ctrl)

    # 1. Previsualisation des 6 passes ModernGL sans meme avoir cree de projet
    bundle, sheet = bridge.render_live_passes_preview(framing="bust", resolution=(128, 128))
    assert bundle.depth_u16 is not None
    assert bundle.openpose_rgb is not None
    assert sheet.shape == (384, 576, 3)
    assert compose_passes_contact_sheet(bundle, tile_size=100).shape == (200, 300, 3)

    # 2. Creation projet + generation concept + validation face_crop + chargement viewport
    proj = bridge.create_or_load_project("studio_vn", name="Studio VN")
    assert proj.project_id == "studio_vn"

    draft, cands, grid_rgb = bridge.generate_entity_concept(
        entity_id="char_alice",
        display_name="Alice",
        category="character",
        prompt="detective girl, navy hair",
        num_variations=3,
        ai_backend="mock",
        fast_dev_run=True,
    )
    assert draft.status == "draft"
    assert len(cands) == 3
    assert grid_rgb.shape == (400, 400, 3)

    validated, face_rgb = bridge.validate_entity_concept("char_alice", "var_02")
    assert validated.status == "validated"
    assert face_rgb is not None and face_rgb.ndim == 3

    bridge.load_entity_into_viewport("char_alice")

    # 3. Manipulation IK + accessoire -> sauvegarde scene -> reset -> rechargement exact
    target_hand = (-0.16, 1.24, 0.30)
    ctrl.set_effector("hand_r", enabled=True, target_position=target_hand)
    ctrl.set_attach_prop(True)
    saved_scene = bridge.save_viewport_as_scene(
        scene_id="alice_pose_01",
        image_tag="alice posed",
        framing="bust",
    )
    assert len(saved_scene.entities) == 2

    ctrl.reset_pose()
    ctrl.set_attach_prop(False)
    reloaded = bridge.load_scene_into_viewport("alice_pose_01")
    assert len(reloaded.attached_prop_meshes) >= 1
    assert float(np.linalg.norm(reloaded.joint_positions["hand_r"] - np.array(target_hand))) < 0.02

    # 4. Rendu & Export Ren'Py depuis le studio
    res, manifest, preview_rgb, rpy_text = bridge.render_and_export_current_scene(
        scene_id="alice_pose_01",
        image_tag="alice posed",
        framing="bust",
        ai_backend="mock",
        cutout_mode="trimap_matting",
        fast_dev_run=True,
    )
    assert res.backend_name == "mock"
    assert len(manifest.assets) == 1
    assert preview_rgb.ndim == 3 and preview_rgb.shape[2] == 3
    assert 'image alice posed = "images/characters/alice_pose_01.webp"' in rpy_text

    # 5. Changement de style global -> detection scene obsolete -> batch re-render
    bridge.update_project_style("watercolor anime, soft ink", "blurry")
    status_md = bridge.get_project_status_markdown()
    assert "alice_pose_01" in status_md

    batch_rep = bridge.run_project_batch_rerender(ai_backend="mock", fast_dev_run=True)
    assert batch_rep["rendered_scene_ids"] == ["alice_pose_01"]
    assert "aucune" in bridge.get_project_status_markdown()
    assert "torch" not in sys.modules


def test_viser_three_tab_studio_init_and_frustum(tmp_path: Path) -> None:
    port = _free_local_port()
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
    )
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    bridge = WorkspaceBridge(config=cfg, controller=ctrl)
    app = ViserPhysicsApp(ctrl, host="127.0.0.1", port=port, bridge=bridge)
    try:
        app.sync_scene(ctrl.trigger_two_hands_test())
        app._apply_camera_preset("bust")
    finally:
        app.stop()


def test_viser_concurrent_gizmo_and_sync_thread_safety(tmp_path: Path) -> None:
    port = _free_local_port()
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
    )
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    bridge = WorkspaceBridge(config=cfg, controller=ctrl)
    app = ViserPhysicsApp(ctrl, host="127.0.0.1", port=port, bridge=bridge)
    try:
        gizmo = app._gizmo_handles["hand_r"]
        gizmo_cbs: list[Any] = list(getattr(gizmo._impl_aux, "update_cb", []))
        assert len(gizmo_cbs) >= 1

        def _worker(idx: int) -> None:
            pos = (-0.18 - (idx % 7) * 0.01, 1.15 + (idx % 5) * 0.02, 0.25 + (idx % 4) * 0.01)
            if idx % 3 == 0:
                with app._lock:
                    snap = ctrl.set_effector(
                        "hand_r",
                        enabled=True,
                        target_position=pos,
                        record_undo=False,
                    )
                app.sync_scene(snap, skip_gizmo_key="hand_r")
            elif idx % 3 == 1:
                with app._lock:
                    gizmo.position = pos
                event = viser.TransformControlsEvent(
                    client=None,
                    client_id=None,
                    target=gizmo,
                    phase="update",
                )
                for cb in gizmo_cbs:
                    cb(event)
            else:
                with app._lock:
                    snap = ctrl.build_snapshot()
                app.sync_scene(snap)
                app._apply_camera_preset("bust" if idx % 2 == 0 else "full_body")

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_worker, idx) for idx in range(60)]
            for fut in futures:
                fut.result()

        assert app.controller.effectors["hand_r"].enabled is True
    finally:
        app.stop()


def test_viser_gizmo_drag_single_undo_point(tmp_path: Path) -> None:
    port = _free_local_port()
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
    )
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    bridge = WorkspaceBridge(config=cfg, controller=ctrl)

    initial_undo_len = len(ctrl._undo_stack)
    ctrl.set_effector(
        "hand_r",
        enabled=True,
        target_position=(-0.22, 1.20, 0.25),
        record_undo=False,
    )
    assert len(ctrl._undo_stack) == initial_undo_len

    ctrl.reset_pose()
    baseline_undo_len = len(ctrl._undo_stack)

    app = ViserPhysicsApp(ctrl, host="127.0.0.1", port=port, bridge=bridge)
    try:
        gizmo = app._gizmo_handles["hand_r"]
        gizmo_cbs: list[Any] = list(getattr(gizmo._impl_aux, "update_cb", []))
        assert len(gizmo_cbs) >= 1
        cb = gizmo_cbs[0]

        cb(
            viser.TransformControlsEvent(
                client=None,
                client_id=None,
                target=gizmo,
                phase="start",
            )
        )
        for step in range(5):
            gizmo.position = (-0.18 - step * 0.02, 1.18 + step * 0.02, 0.28)
            cb(
                viser.TransformControlsEvent(
                    client=None,
                    client_id=None,
                    target=gizmo,
                    phase="update",
                )
            )
        cb(
            viser.TransformControlsEvent(
                client=None,
                client_id=None,
                target=gizmo,
                phase="end",
            )
        )

        # Un seul point Undo doit avoir ete ajoute pour tout le geste de drag
        assert len(ctrl._undo_stack) == baseline_undo_len + 1
        assert ctrl.effectors["hand_r"].enabled is True

        ctrl.undo()
        assert ctrl.effectors["hand_r"].enabled is False
    finally:
        app.stop()
