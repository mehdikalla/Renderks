"""tests/test_renderer_passes.py — Tests du moteur ModernGL, passes alignees et OpenPose."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.core3d import (
    KinematicGraph,
    build_posed_meshes,
    build_rig,
    compute_renpy_camera,
    compute_world_transforms,
    project_points_3d_to_2d,
)
from src.renderer import ModernGLPassRenderer, PosedSceneSnapshot, RenderMeshEntry
from src.schemas import MorphologicalParams


def test_moderngl_passes_pixel_alignment_and_zero_antialiasing(tmp_path: Path) -> None:
    schema = build_rig(
        "humanoid_anime",
        "alice",
        MorphologicalParams(height_m=1.66, hair_volume_preset="short_layered"),
    )
    graph = KinematicGraph(schema)
    camera = compute_renpy_camera(graph, preset="bust", resolution=(256, 256))
    posed = build_posed_meshes(graph)
    entries = [
        RenderMeshEntry(
            key=f"alice_0.{nid}",
            semantic_tag=graph.nodes[nid].semantic_tag,
            mesh=mesh,
        )
        for nid, mesh in posed.items()
    ]
    snapshot = PosedSceneSnapshot(
        scene_id="alice_bust_test",
        meshes=entries,
        graphs={"alice_0": graph},
        camera=camera,
    )

    with ModernGLPassRenderer(headless_backend="auto") as renderer:
        bundle = renderer.render(snapshot)

    assert bundle.depth_u16 is not None
    assert bundle.normal_rgb is not None
    assert bundle.segmentation_rgb is not None
    assert bundle.alpha_u8 is not None
    assert bundle.openpose_rgb is not None
    assert bundle.crease_u8 is not None

    # Identite dimensionnelle de toutes les passes
    assert bundle.depth_u16.shape == (256, 256)
    assert bundle.alpha_u8.shape == (256, 256)
    assert bundle.crease_u8.shape == (256, 256)
    assert bundle.normal_rgb.shape == (256, 256, 3)
    assert bundle.segmentation_rgb.shape == (256, 256, 3)
    assert bundle.openpose_rgb.shape == (256, 256, 3)

    # Zero anti-aliasing dans segmentation : uniquement (0,0,0) ou couleurs exactes de palette
    allowed_colors = {(0, 0, 0), *bundle.meta.segmentation_palette.values()}
    unique_pixels = {
        (int(px[0]), int(px[1]), int(px[2]))
        for px in bundle.segmentation_rgb.reshape(-1, 3)
    }
    assert unique_pixels.issubset(allowed_colors)
    assert len(unique_pixels) > 2

    # Alignement exact 3D -> 2D entre core3d.project_points_3d_to_2d et le framebuffer ModernGL
    head_mat = compute_world_transforms(graph)["head"]
    hh = float(graph.nodes["head"].proxy_geometry.params.get("head_height", 0.22))
    hd = float(graph.nodes["head"].proxy_geometry.params.get("head_depth", 0.19))
    nose_world = (head_mat @ np.array([0.0, 0.44 * hh, 0.48 * hd, 1.0], dtype=np.float64))[:3]
    pixels, _, visible = project_points_3d_to_2d(nose_world.reshape(1, 3), camera)
    assert bool(visible[0]) is True
    px, py = int(round(float(pixels[0, 0]))), int(round(float(pixels[0, 1])))
    assert bundle.alpha_u8[py, px] == 255
    expected_head_rgb = bundle.meta.segmentation_palette["alice_0.head"]
    assert tuple(int(c) for c in bundle.segmentation_rgb[py, px]) == expected_head_rgb

    # Verifications profondeur, openpose et crease
    fg = bundle.alpha_u8 > 0
    assert int(bundle.depth_u16[~fg].max()) == 0
    assert int(bundle.depth_u16[fg].min()) > 0
    assert int(bundle.openpose_rgb.max()) > 0
    assert int(bundle.crease_u8.max()) > 0

    # Sauvegarde disque sans perte
    saved = bundle.save_to_dir(tmp_path / "passes")
    assert set(saved.keys()) == {"depth", "normal", "segmentation", "alpha", "openpose", "crease"}
    for p in saved.values():
        assert p.is_file()
    assert (tmp_path / "passes" / "pass_meta.json").is_file()
    with Image.open(saved["depth"]) as depth_img:
        assert depth_img.size == (256, 256)

    # Zero import PyTorch dans le moteur de rendu
    assert "torch" not in sys.modules
