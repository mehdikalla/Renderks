"""tests/test_render_quality_upgrades.py — Tests proxies sculptes, solid_bg_matting, GeminiImage."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from src.ai import (
    AI_BACKENDS,
    CUTOUT_REFINERS,
    DiffusersSDXLBackend,
    GeminiImageBackend,
    extract_alpha_from_solid_bg,
    find_face_bbox_from_segmentation,
    make_ai_backend,
)
from src.core3d import KinematicGraph, build_posed_meshes, build_rig, compute_renpy_camera
from src.renderer import ModernGLPassRenderer, PosedSceneSnapshot, RenderMeshEntry
from src.schemas import AppConfig, ConceptRequest, RenderRequest


def test_sculpted_humanoid_proxies_are_closed_grounded_and_renderable() -> None:
    for template_id in ("humanoid_anime", "humanoid_realistic"):
        schema = build_rig(template_id, f"test_{template_id}")
        loft_nodes = [n for n in schema.nodes if n.proxy_geometry.kind == "sculpted_loft"]
        assert len(loft_nodes) >= 10

        graph = KinematicGraph(schema)
        meshes = build_posed_meshes(graph)
        assert len(meshes) >= 12

        min_y = float("inf")
        for mesh in meshes.values():
            assert len(mesh.vertices) > 0
            assert len(mesh.faces) > 0
            assert np.all(np.isfinite(mesh.vertices))
            min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        assert abs(min_y) < 0.01

        cam = compute_renpy_camera(graph, preset="full_body", resolution=(128, 128))
        entries = [
            RenderMeshEntry(
                key=f"test.{nid}",
                semantic_tag=graph.nodes[nid].semantic_tag,
                mesh=mesh,
            )
            for nid, mesh in meshes.items()
        ]
        snap = PosedSceneSnapshot(
            scene_id=f"render_{template_id}",
            meshes=entries,
            graphs={"test": graph},
            camera=cam,
        )
        with ModernGLPassRenderer(headless_backend="auto") as renderer:
            bundle = renderer.render(snap, passes=("depth", "normal", "alpha"))
        assert bundle.depth_u16 is not None
        assert bundle.alpha_u8 is not None
        assert int(bundle.alpha_u8.max()) == 255


def test_solid_bg_matting_preserves_protruding_hair_and_removes_background() -> None:
    assert "solid_bg_matting" in CUTOUT_REFINERS

    h, w = 128, 128
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    # Torse central bleu
    rgb[40:108, 44:84] = [60, 110, 210]
    # Blanc interne (chemise/yeux) completement entoure par la silhouette
    rgb[55:75, 58:70] = [255, 255, 255]
    # Meche de cheveux magenta depassant largement du masque 3D
    rgb[18:46, 18:48] = [210, 70, 160]

    alpha_3d = np.zeros((h, w), dtype=np.uint8)
    alpha_3d[44:106, 48:80] = 255

    rgba = extract_alpha_from_solid_bg(Image.fromarray(rgb, mode="RGB"), alpha_3d_u8=alpha_3d)
    assert rgba.mode == "RGBA"
    alpha_out = np.asarray(rgba.getchannel("A"), dtype=np.uint8)

    # Fond externe blanc -> transparent
    assert int(alpha_out[5, 5]) == 0
    assert int(alpha_out[5, 120]) == 0
    assert int(alpha_out[120, 120]) == 0

    # Meche depassant le masque 3D -> preservee opaque
    assert int(alpha_out[28, 30]) > 200

    # Blanc interne non connecte au bord -> preserve opaque
    assert int(alpha_out[65, 64]) == 255


def test_gemini_image_backend_interactions_api_and_variations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "gemini_image" in AI_BACKENDS
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    cfg = AppConfig(ai_backend="gemini_image", gemini_image_model="gemini-nano-banana-2.1")
    assert isinstance(make_ai_backend(cfg), GeminiImageBackend)

    passes_dir = tmp_path / "passes"
    passes_dir.mkdir()
    Image.new("RGB", (64, 64), (200, 100, 100)).save(passes_dir / "openpose.png")
    Image.new("I;16", (64, 64), 32000).save(passes_dir / "depth.png")
    Image.new("RGB", (64, 64), (100, 140, 220)).save(passes_dir / "ref.png")
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[16:56, 20:44] = 255
    Image.fromarray(alpha, mode="L").save(passes_dir / "alpha.png")

    # Image generee synthetique fond blanc + personnage violet
    fake_rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    fake_rgb[12:58, 16:48] = [160, 80, 200]
    buf = io.BytesIO()
    Image.fromarray(fake_rgb, mode="RGB").save(buf, format="PNG")
    fake_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert request.url.path == "/v1beta/interactions"
        assert request.headers.get("x-goog-api-key") == "gem-img-secret"
        assert request.headers.get("Api-Revision") == "2026-05-20"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gemini-nano-banana-2.1"
        img_items = [x for x in body["input"] if x.get("type") == "image"]
        assert len(img_items) == 3
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "image", "mime_type": "image/png", "data": fake_b64}
                        ],
                    }
                ]
            },
        )

    backend = GeminiImageBackend(
        config=cfg,
        api_key="gem-img-secret",
        transport=httpx.MockTransport(_handler),
    )

    req = RenderRequest(
        scene_id="alice_gem",
        positive_prompt="anime visual novel detective",
        negative_prompt="blurry",
        steps=1,
        guidance_scale=1.0,
        seed=7,
        width=64,
        height=64,
        identity_ref_paths=[str(passes_dir / "ref.png")],
        pass_paths={
            "openpose": str(passes_dir / "openpose.png"),
            "depth": str(passes_dir / "depth.png"),
            "alpha": str(passes_dir / "alpha.png"),
        },
        cutout_mode="solid_bg_matting",
    )
    out_path = tmp_path / "out" / "alice.png"
    meta = backend.render_scene(req, out_path)
    assert meta.backend_name == "gemini_image"
    assert out_path.is_file()
    with Image.open(out_path) as out_img:
        assert out_img.mode == "RGBA"
        a = np.asarray(out_img.getchannel("A"), dtype=np.uint8)
        assert int(a[2, 2]) == 0
        assert int(a[30, 32]) == 255

    c_req = ConceptRequest(
        entity_id="char_alice",
        positive_prompt="anime heroine",
        negative_prompt="blurry",
        num_variations=2,
        base_seed=1,
        steps=1,
        width=64,
        height=64,
        pass_paths={"openpose": str(passes_dir / "openpose.png")},
    )
    # Reutiliser handler sans assert strict sur 3 images
    backend.transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "image", "mime_type": "image/png", "data": fake_b64}
                        ],
                    }
                ]
            },
        )
    )
    cands = backend.generate_variations(c_req, tmp_path / "panel")
    assert [c.variation_id for c in cands] == ["var_01", "var_02"]
    assert len(captured) == 1
    assert "torch" not in sys.modules


def test_diffusers_sdxl_single_file_and_face_bbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seg = np.zeros((100, 100, 3), dtype=np.uint8)
    seg[10:30, 40:60] = [200, 120, 80]
    seg[30:90, 30:70] = [50, 100, 180]
    bbox = find_face_bbox_from_segmentation(
        seg,
        {"alice_0.head": (200, 120, 80), "alice_0.chest": (50, 100, 180)},
        pad_ratio=0.5,
    )
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    assert x1 <= 40 and x2 >= 60
    assert y1 <= 10 and y2 >= 30
    assert find_face_bbox_from_segmentation(seg, {"alice_0.chest": (50, 100, 180)}) is None

    # Test chemin from_single_file pour .safetensors local
    fake_ckpt = tmp_path / "illustrious_xl.safetensors"
    fake_ckpt.write_bytes(b"fake")

    called: dict[str, Any] = {}

    class _FakePipe:
        def __init__(self) -> None:
            self.scheduler = SimpleNamespace(config={})

        @classmethod
        def from_single_file(cls, path: str, **kwargs: Any) -> _FakePipe:
            called["single_file"] = path
            return cls()

        def to(self, device: str) -> None:
            called["device"] = device

    class _FakeScheduler:
        @classmethod
        def from_config(cls, cfg: Any, use_karras_sigmas: bool = True) -> Any:
            return cfg

    fake_diffusers = SimpleNamespace(
        ControlNetModel=SimpleNamespace(),
        DPMSolverMultistepScheduler=_FakeScheduler,
        StableDiffusionXLControlNetPipeline=_FakePipe,
        StableDiffusionXLPipeline=_FakePipe,
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    backend = DiffusersSDXLBackend(
        AppConfig(base_model_id=str(fake_ckpt), device="cpu", cpu_offload=False)
    )
    monkeypatch.setattr(backend, "_resolve_device_and_dtype", lambda: ("cpu", "float32"))
    backend._load_pipeline([])
    assert called["single_file"] == str(fake_ckpt)
