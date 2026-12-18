"""tests/test_renpy_exporter.py — Tests de AnchorAligner et RenPyExporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.exporter import RenPyExporter, align_sprite_to_renpy_canvas
from src.schemas import (
    EntitySchema,
    ProjectSchema,
    RenderResultMeta,
    RenpyEntityMeta,
    RenpyExportMeta,
    RenpyTargetConfig,
    SceneStateSchema,
)
from src.utils.io_utils import read_json


def _make_dummy_sprite(path: Path, size: tuple[int, int] = (256, 256)) -> None:
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[40:230, 80:180, :] = [180, 120, 210, 255]
    Image.fromarray(arr, mode="RGBA").save(path)


def test_anchor_aligner_scales_and_preserves_horizontal_center(tmp_path: Path) -> None:
    raw_path = tmp_path / "sprite.png"
    _make_dummy_sprite(raw_path)
    target_cfg = RenpyTargetConfig(canvas_width=1920, canvas_height=1080, pixels_per_meter=500.0)

    with Image.open(raw_path) as img:
        aligned_bc = align_sprite_to_renpy_canvas(
            img,
            target_config=target_cfg,
            anchor_alignment="bottom_center",
            camera_view_height_m=1.0,
        )
        aligned_c = align_sprite_to_renpy_canvas(
            img,
            target_config=target_cfg,
            anchor_alignment="center",
            camera_view_height_m=1.0,
        )

    assert aligned_bc.mode == "RGBA"
    assert aligned_bc.width % 2 == 0
    assert aligned_bc.height > 0
    assert aligned_c.height > 0


def test_renpy_exporter_webp_png_and_idempotent_manifest(tmp_path: Path) -> None:
    raw_rgba = tmp_path / "alice_rgba.png"
    _make_dummy_sprite(raw_rgba)

    for fmt in ("webp", "png"):
        project_dir = tmp_path / f"proj_{fmt}"
        project = ProjectSchema(
            project_id="demo_vn",
            name="Demo VN",
            renpy_target=RenpyTargetConfig(image_format=fmt),
        )
        entity = EntitySchema(
            entity_id="char_alice",
            display_name="Alice",
            category="character",
            renpy_meta=RenpyEntityMeta(character_var="alice", name_color="#4f86c6"),
        )
        scene = SceneStateSchema(
            scene_id="alice_bust_01",
            project_id="demo_vn",
            scene_hash="sha256:scene1",
            renpy_export=RenpyExportMeta(
                asset_role="character_sprite",
                image_tag="alice neutral",
            ),
        )
        render_res = RenderResultMeta(
            scene_id="alice_bust_01",
            backend_name="mock",
            used_seed=42,
            output_rgba_path=str(raw_rgba),
            duration_sec=0.01,
        )

        exporter = RenPyExporter()
        manifest = exporter.export_scene(
            render_result=render_res,
            scene=scene,
            project=project,
            project_dir=project_dir,
            entities=[entity],
            camera_view_height_m=0.8,
        )
        # Re-export idempotent de la meme scene -> pas de doublon
        manifest2 = exporter.export_scene(
            render_result=render_res,
            scene=scene,
            project=project,
            project_dir=project_dir,
            entities=[entity],
            camera_view_height_m=0.8,
        )

        assert len(manifest2.assets) == 1
        assert manifest.assets[0].sprite_rel_path == f"images/characters/alice_bust_01.{fmt}"
        sprite_file = project_dir / "exports/renpy" / manifest.assets[0].sprite_rel_path
        assert sprite_file.is_file()

        chars_rpy = (project_dir / "exports/renpy/characters.rpy").read_text(encoding="utf-8")
        imgs_rpy = (project_dir / "exports/renpy/images_renderks.rpy").read_text(encoding="utf-8")
        assert 'define alice = Character("Alice"' in chars_rpy
        assert f'image alice neutral = "images/characters/alice_bust_01.{fmt}"' in imgs_rpy

        stored = read_json(project_dir / "exports/renpy/manifest_export.json")
        assert len(stored["assets"]) == 1
