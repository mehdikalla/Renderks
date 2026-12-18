"""tests/test_ai_pipeline_and_batch.py — Tests pipeline IA, detourage, concept et batch."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

import src.ai as ai
from main import main
from src.ai import (
    DiffusersSDXLBackend,
    build_regional_conditioning_plan,
    build_trimap_from_alpha,
    refine_alpha_from_3d_mask,
)
from src.core3d import (
    KinematicGraph,
    build_posed_meshes,
    build_rig,
    compute_renpy_camera,
)
from src.project import EntityRegistry, ProjectManager
from src.renderer import ModernGLPassRenderer, PosedSceneSnapshot, RenderMeshEntry
from src.schemas import AppConfig, ConceptRequest, RenderRequest
from src.utils.io_utils import read_json


def test_diffusers_backend_lazy_import_no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers", raising=False)

    backend = DiffusersSDXLBackend()
    assert backend.name == "diffusers_sdxl"
    assert hasattr(ai, "AI_BACKENDS")
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules


def test_trimap_cutout_strict_and_matting_modes() -> None:
    alpha_3d = np.zeros((128, 128), dtype=np.uint8)
    alpha_3d[32:96, 32:96] = 255

    trimap = build_trimap_from_alpha(alpha_3d, erode_px=4, dilate_px=8)
    assert set(np.unique(trimap).tolist()) == {0, 128, 255}

    rgb_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb_arr[:, :] = [20, 20, 20]
    rgb_arr[28:100, 28:100] = [210, 180, 160]
    rgb_img = Image.fromarray(rgb_arr, mode="RGB")

    strict_out = refine_alpha_from_3d_mask(rgb_img, alpha_3d, mode="alpha_3d_strict")
    assert strict_out.mode == "RGBA"
    assert np.array_equal(np.asarray(strict_out.getchannel("A")), alpha_3d)

    matting_out = refine_alpha_from_3d_mask(
        rgb_img, alpha_3d, mode="trimap_matting", erode_px=4, dilate_px=8
    )
    matting_a = np.asarray(matting_out.getchannel("A"))
    assert int(matting_a[trimap == 255].min()) == 255
    assert int(matting_a[trimap == 0].max()) == 0

    # Cas limite : masque completement vide
    empty_out = refine_alpha_from_3d_mask(rgb_img, np.zeros((128, 128), dtype=np.uint8))
    assert int(np.asarray(empty_out.getchannel("A")).max()) == 0


def test_regional_prompt_from_moderngl_segmentation() -> None:
    schema = build_rig("humanoid_anime", "alice")
    graph = KinematicGraph(schema)
    cam = compute_renpy_camera(graph, preset="bust", resolution=(256, 256))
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
        scene_id="alice_reg_test",
        meshes=entries,
        graphs={"alice_0": graph},
        camera=cam,
    )
    with ModernGLPassRenderer(headless_backend="auto") as renderer:
        bundle = renderer.render(snapshot, passes=["segmentation"])

    assert bundle.segmentation_rgb is not None
    plan = build_regional_conditioning_plan(
        segmentation_rgb=bundle.segmentation_rgb,
        palette=bundle.meta.segmentation_palette,
        regional_prompts={
            "alice_0.head": "amber eyes, detailed anime face",
            "alice_0.chest": "beige trench coat",
        },
        base_prompt="clean anime cel shading",
    )
    assert len(plan.regions) >= 2
    assert "amber eyes" in plan.enriched_prompt
    assert "beige trench coat" in plan.enriched_prompt


def test_diffusers_sdxl_backend_with_mocked_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passes_dir = tmp_path / "passes"
    passes_dir.mkdir()
    Image.new("I;16", (64, 64), 30000).save(passes_dir / "depth.png")
    Image.new("RGB", (64, 64), (128, 128, 255)).save(passes_dir / "normal.png")
    Image.new("RGB", (64, 64), (255, 0, 0)).save(passes_dir / "openpose.png")
    seg = np.zeros((64, 64, 3), dtype=np.uint8)
    seg[12:52, 16:48] = [100, 150, 200]
    Image.fromarray(seg, mode="RGB").save(passes_dir / "segmentation.png")
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[12:52, 16:48] = 255
    Image.fromarray(alpha, mode="L").save(passes_dir / "alpha.png")

    captured_calls: list[dict[str, Any]] = []

    def _fake_pipe(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (64, 64), (220, 180, 170))])

    backend = DiffusersSDXLBackend(AppConfig(device="cpu", cpu_offload=False))
    monkeypatch.setattr(backend, "_resolve_device_and_dtype", lambda: ("cpu", "float32"))
    monkeypatch.setattr(backend, "_make_generator", lambda seed, device: f"gen_{seed}")
    monkeypatch.setattr(backend, "_load_pipeline", lambda keys: _fake_pipe)

    req = RenderRequest(
        scene_id="alice_sdxl",
        positive_prompt="anime detective",
        negative_prompt="blurry",
        steps=10,
        guidance_scale=6.5,
        seed=99,
        width=64,
        height=64,
        controlnet_weights={"depth": 0.75, "normal": 0.5, "openpose": 0.6},
        pass_paths={
            "depth": str(passes_dir / "depth.png"),
            "normal": str(passes_dir / "normal.png"),
            "openpose": str(passes_dir / "openpose.png"),
            "segmentation": str(passes_dir / "segmentation.png"),
            "alpha": str(passes_dir / "alpha.png"),
        },
        regional_prompts={"alice_0.head": "short navy hair"},
        segmentation_palette={"alice_0.head": (100, 150, 200)},
    )
    out_rgba = tmp_path / "out" / "alice.png"
    meta = backend.render_scene(req, out_rgba)
    assert out_rgba.is_file()
    assert meta.backend_name == "diffusers_sdxl"
    assert len(captured_calls) == 1
    assert "short navy hair" in captured_calls[0]["prompt"]
    assert len(captured_calls[0]["image"]) == 3
    with Image.open(out_rgba) as res_img:
        assert res_img.mode == "RGBA"

    concept_req = ConceptRequest(
        entity_id="char_alice",
        positive_prompt="anime detective",
        negative_prompt="blurry",
        num_variations=2,
        base_seed=10,
        steps=8,
        width=64,
        height=64,
        pass_paths={
            "depth": str(passes_dir / "depth.png"),
            "alpha": str(passes_dir / "alpha.png"),
        },
        controlnet_weights={"depth": 0.7},
    )
    cands = backend.generate_variations(concept_req, tmp_path / "panel")
    assert [c.variation_id for c in cands] == ["var_01", "var_02"]
    assert all(Path(c.image_path).is_file() for c in cands)


def test_full_jalon4_lifecycle_concept_pose_batch_and_style_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projects_dir = tmp_path / "projects"
    runs_dir = tmp_path / "runs"
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    # 1. Init projet
    assert (
        main(
            [
                "--mode",
                "init",
                "--project",
                "vn_saga",
                "--name",
                "VN Saga",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
                "--fast_dev_run",
            ]
        )
        == 0
    )

    # 2. Concept : generation de 3 variations
    assert (
        main(
            [
                "--mode",
                "concept",
                "--project",
                "vn_saga",
                "--entity",
                "char_alice",
                "--name",
                "Alice",
                "--prompt",
                "young woman detective, navy bob hair",
                "--num_variations",
                "3",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
                "--fast_dev_run",
            ]
        )
        == 0
    )
    entity_dir = projects_dir / "vn_saga" / "entities" / "char_alice"
    assert (entity_dir / "rig" / "graph.json").is_file()
    assert (entity_dir / "concept_panel" / "var_02.png").is_file()

    # 3. Validation de var_02 -> canonical_refs/front.png + face_crop.png
    assert (
        main(
            [
                "--mode",
                "concept",
                "--project",
                "vn_saga",
                "--entity",
                "char_alice",
                "--validate_variation",
                "var_02",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
            ]
        )
        == 0
    )
    manager = ProjectManager(projects_dir)
    registry = EntityRegistry(manager, "vn_saga")
    validated = registry.get_entity("char_alice")
    assert validated.status == "validated"
    assert (entity_dir / "canonical_refs" / "front.png").is_file()
    assert (entity_dir / "canonical_refs" / "face_crop.png").is_file()

    # 4. Pose : creation de 2 scenes
    for scene_id, framing in (("alice_bust", "bust"), ("alice_waist", "waist")):
        assert (
            main(
                [
                    "--mode",
                    "pose",
                    "--project",
                    "vn_saga",
                    "--scene",
                    scene_id,
                    "--entity",
                    "char_alice",
                    "--framing",
                    framing,
                    "--projects_dir",
                    str(projects_dir),
                    "--runs_dir",
                    str(runs_dir),
                ]
            )
            == 0
        )

    # 5. Batch initial -> rend les 2 scenes
    assert (
        main(
            [
                "--mode",
                "batch",
                "--project",
                "vn_saga",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
                "--fast_dev_run",
            ]
        )
        == 0
    )
    export_root = projects_dir / "vn_saga" / "exports" / "renpy"
    assert (export_root / "images" / "characters" / "alice_bust.webp").is_file()
    assert (export_root / "images" / "characters" / "alice_waist.webp").is_file()

    # 6. Changement du style global -> batch re-rend automatiquement les 2 scenes
    updated_project = manager.update_style(
        "vn_saga",
        positive_prompt="watercolor illustration, soft ink lineart",
    )
    assert (
        main(
            [
                "--mode",
                "batch",
                "--project",
                "vn_saga",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
                "--fast_dev_run",
            ]
        )
        == 0
    )
    manifest = read_json(export_root / "manifest_export.json")
    assert len(manifest["assets"]) == 2
    assert all(
        asset["style_hash"] == updated_project.global_style.style_hash
        for asset in manifest["assets"]
    )
    assert "torch" not in sys.modules
