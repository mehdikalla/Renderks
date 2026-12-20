"""tests/test_sdxl_production_pack.py — Tests pack production SDXL / Western Cartoon VN."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.ai import (
    DiffusersSDXLBackend,
    blend_patch_with_feather,
    compose_render_request,
)
from src.api import create_app
from src.api.settings_store import AppSettingsUpdate, SettingsStore
from src.core3d import (
    IK_SOLVERS,
    IKConfig,
    KinematicGraph,
    build_posed_meshes,
    build_rig,
    run_heuristics,
)
from src.project import EntityRegistry, ProjectManager
from src.schemas import (
    AppConfig,
    CanonicalRefsSpec,
    EffectorTarget,
    EntitySchema,
    GlobalStyleSchema,
    RenderRequest,
    RenpyExportMeta,
    SceneEntityInstance,
    SceneStateSchema,
)


def test_humanoid_cartoon_template_grounded_balanced_and_ik_ready() -> None:
    schema = build_rig("humanoid_cartoon", "test_cartoon")
    graph = KinematicGraph(schema)
    heur_report = run_heuristics(graph)
    assert heur_report.passed

    meshes = build_posed_meshes(graph)
    min_y = min(float(mesh.vertices[:, 1].min()) for mesh in meshes.values())
    assert abs(min_y) < 0.01

    # Ratio cartoon plus large / expressif que anime
    cartoon_head = next(n for n in schema.nodes if n.node_id == "head")
    anime_schema = build_rig("humanoid_anime", "test_anime")
    anime_head = next(n for n in anime_schema.nodes if n.node_id == "head")
    assert float(cartoon_head.proxy_geometry.params["head_height"]) > float(
        anime_head.proxy_geometry.params["head_height"]
    )

    # IK pret a l'emploi sur hand_r
    solver = IK_SOLVERS["dls"]()
    target = EffectorTarget(
        effector_node="hand_r",
        kind="position",
        target_position=(-0.28, 1.05, 0.25),
    )
    solve_res = solver.solve(graph=graph, targets=[target], config=IKConfig(max_iters=40))
    assert solve_res.iterations > 0
    assert solve_res.max_position_error_m < 0.20


def test_blend_patch_with_feather_seamless_edges() -> None:
    base = Image.fromarray(np.full((64, 64, 3), 20, dtype=np.uint8), mode="RGB")
    patch = Image.fromarray(np.full((40, 40, 3), 220, dtype=np.uint8), mode="RGB")

    blended = blend_patch_with_feather(base, patch, (12, 12, 52, 52), feather_px=10)
    arr = np.asarray(blended, dtype=np.uint8)

    # Hors de la bbox -> strictement inchange
    assert int(arr[2, 2, 0]) == 20
    # Bord exact de la bbox -> parfaitement fondu sur la base (pas de couture nette)
    assert int(arr[12, 32, 0]) == 20
    assert int(arr[32, 12, 0]) == 20
    # Centre du patch -> domine par la valeur raffinee
    assert int(arr[32, 32, 0]) > 200


def test_compose_render_request_collects_entity_identity_lora(tmp_path: Path) -> None:
    pm = ProjectManager(tmp_path / "projects")
    style_lora = tmp_path / "projects" / "demo" / "loras" / "style_cartoon.safetensors"
    style_lora.parent.mkdir(parents=True, exist_ok=True)
    style_lora.write_bytes(b"style")

    project = pm.init_project("demo", "Demo")
    project = project.model_copy(
        update={
            "global_style": GlobalStyleSchema(
                positive_prompt="western cartoon",
                lora_path="loras/style_cartoon.safetensors",
                lora_weight=0.70,
            )
        }
    )
    pm.save_project(project)

    registry = EntityRegistry(pm, "demo")
    ent = registry.create_draft(
        EntitySchema(
            entity_id="char_alice",
            display_name="Alice",
            category="character",
            canonical_refs=CanonicalRefsSpec(
                identity_lora_path="canonical_refs/alice_id.safetensors",
                identity_lora_weight=0.85,
            ),
        )
    )
    ent_dir = registry.get_entity_dir(ent.entity_id)
    id_lora = ent_dir / "canonical_refs" / "alice_id.safetensors"
    id_lora.write_bytes(b"identity")

    scene = SceneStateSchema(
        scene_id="s1",
        project_id="demo",
        entities=[
            SceneEntityInstance(instance_id="alice_0", entity_id="char_alice")
        ],
        renpy_export=RenpyExportMeta(image_tag="alice neutral"),
    )
    req = compose_render_request(
        config=AppConfig(projects_dir=str(tmp_path / "projects")),
        project=project,
        project_dir=pm.get_project_dir("demo"),
        scene=scene,
        entities_by_inst={"alice_0": ent},
        registry=registry,
        pass_paths={},
        segmentation_palette={},
        regional_prompts={},
        width=512,
        height=512,
    )
    assert req.lora_path == str(style_lora)
    assert len(req.extra_loras) == 1
    assert req.extra_loras[0].adapter_name == "id_char_alice"
    assert req.extra_loras[0].path == str(id_lora)
    assert req.extra_loras[0].weight == pytest.approx(0.85)


def test_multi_lora_clip_skip_vae_hires_and_face_detailer_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {
        "vae": None,
        "scheduler": None,
        "loras": [],
        "adapters": None,
        "main_kwargs": None,
        "i2i_calls": [],
    }

    class _FakeVAE:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> str:
            calls["vae"] = repo_id
            return f"vae:{repo_id}"

    class _FakeEulerA:
        @classmethod
        def from_config(cls, cfg: Any) -> str:
            calls["scheduler"] = "euler_a"
            return "sched:euler_a"

    class _FakeDPM:
        @classmethod
        def from_config(cls, cfg: Any, use_karras_sigmas: bool = True) -> str:
            calls["scheduler"] = "dpmpp_2m_karras"
            return "sched:dpm"

    class _FakePipe:
        def __init__(self, **kwargs: Any) -> None:
            self.scheduler: Any = SimpleNamespace(config={})
            self.text_encoder = object()
            self.init_kwargs = kwargs

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakePipe:
            return cls(**kwargs)

        def to(self, device: str) -> None:
            calls["device"] = device

        def unload_lora_weights(self) -> None:
            calls["unloaded"] = True

        def load_lora_weights(self, path: str, adapter_name: str | None = None) -> None:
            calls["loras"].append((adapter_name, path))

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            calls["adapters"] = (names, adapter_weights)

        def __call__(self, **kwargs: Any) -> Any:
            calls["main_kwargs"] = kwargs
            img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8), mode="RGB")
            return SimpleNamespace(images=[img])

    class _FakeImg2Img:
        @classmethod
        def from_pipe(cls, pipe: Any) -> _FakeImg2Img:
            return cls()

        def __call__(self, **kwargs: Any) -> Any:
            calls["i2i_calls"].append(kwargs)
            in_img: Image.Image = kwargs["image"]
            fill_val = 180 if "detailed expressive eyes" in kwargs["prompt"] else 140
            arr = np.full((in_img.size[1], in_img.size[0], 3), fill_val, dtype=np.uint8)
            return SimpleNamespace(images=[Image.fromarray(arr, mode="RGB")])

    fake_diffusers = SimpleNamespace(
        AutoencoderKL=_FakeVAE,
        ControlNetModel=SimpleNamespace(),
        DPMSolverMultistepScheduler=_FakeDPM,
        EulerAncestralDiscreteScheduler=_FakeEulerA,
        StableDiffusionXLControlNetPipeline=_FakePipe,
        StableDiffusionXLImg2ImgPipeline=_FakeImg2Img,
        StableDiffusionXLPipeline=_FakePipe,
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    style_lora = tmp_path / "style.safetensors"
    id_lora = tmp_path / "alice.safetensors"
    style_lora.write_bytes(b"s")
    id_lora.write_bytes(b"a")

    seg_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    seg_arr[8:28, 22:42] = [200, 120, 80]
    seg_path = tmp_path / "seg.png"
    Image.fromarray(seg_arr, mode="RGB").save(seg_path)

    cfg = AppConfig(
        device="cpu",
        cpu_offload=False,
        vae_id="madebyollin/sdxl-vae-fp16-fix",
        clip_skip=2,
        sdxl_scheduler="euler_a",
        hires_fix_enabled=True,
        hires_fix_scale=1.5,
        hires_fix_denoise=0.30,
        enable_face_detailer=True,
        face_detailer_denoise=0.35,
        face_detailer_size=256,
    )
    backend = DiffusersSDXLBackend(cfg)
    monkeypatch.setattr(backend, "_resolve_device_and_dtype", lambda: ("cpu", "float32"))
    monkeypatch.setattr(backend, "_make_generator", lambda seed, device: seed)

    req = RenderRequest(
        scene_id="scene_cartoon",
        positive_prompt="western cartoon woman",
        negative_prompt="blurry",
        steps=20,
        guidance_scale=6.0,
        seed=11,
        width=64,
        height=64,
        lora_path=str(style_lora),
        lora_weight=0.70,
        extra_loras=[
            {"path": str(id_lora), "weight": 0.85, "adapter_name": "id_alice"}
        ],
        pass_paths={"segmentation": str(seg_path)},
        segmentation_palette={"alice_0.head": (200, 120, 80)},
    )
    out_file = tmp_path / "out.png"
    meta = backend.render_scene(req, out_file)

    assert out_file.is_file()
    assert meta.backend_name == "diffusers_sdxl"
    assert calls["vae"] == "madebyollin/sdxl-vae-fp16-fix"
    assert calls["scheduler"] == "euler_a"
    assert calls["adapters"] == (["style", "id_alice"], [0.70, 0.85])
    assert calls["main_kwargs"]["clip_skip"] == 2
    assert len(calls["i2i_calls"]) == 2
    # Hires-Fix puis Face Detailer
    assert calls["i2i_calls"][0]["image"].size == (96, 96)
    assert calls["i2i_calls"][1]["image"].size == (256, 256)
    assert "detailed expressive eyes" in calls["i2i_calls"][1]["prompt"]
    with Image.open(out_file) as final_img:
        assert final_img.size == (96, 96)
        arr = np.asarray(final_img.convert("RGB"), dtype=np.uint8)
        assert int(arr[26, 48, 0]) > 140
        assert int(arr[88, 10, 0]) == 140


def test_settings_store_and_api_expose_sdxl_production_params_and_entity_lora(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.yaml"
    env_path = tmp_path / ".env"
    store = SettingsStore(config_path=cfg_path, env_path=env_path)
    new_cfg, view = store.update_settings(
        AppSettingsUpdate(
            base_model_id="/models/pony_cartoon.safetensors",
            vae_id=None,
            clip_skip=2,
            sdxl_scheduler="euler_a",
            hires_fix_enabled=True,
            hires_fix_scale=1.4,
            hires_fix_denoise=0.33,
            enable_face_detailer=True,
        )
    )
    assert new_cfg.base_model_id == "/models/pony_cartoon.safetensors"
    assert new_cfg.vae_id is None
    assert view.sdxl_scheduler == "euler_a"
    assert view.hires_fix_enabled is True
    assert view.hires_fix_scale == pytest.approx(1.4)

    app = create_app(
        config=AppConfig(projects_dir=str(tmp_path / "projects"), fast_dev_run=True),
        config_path=cfg_path,
        env_path=env_path,
    )
    client = TestClient(app)

    r_get = client.get("/api/settings")
    assert r_get.status_code == 200
    body = r_get.json()
    assert "base_model_id" in body
    assert "sdxl_scheduler" in body
    assert "hires_fix_enabled" in body

    r_proj = client.post(
        "/api/projects",
        json={"project_id": "vn_cartoon", "name": "VN Cartoon"},
    )
    assert r_proj.status_code == 200

    r_ent = client.post(
        "/api/projects/vn_cartoon/entities/concept",
        json={
            "entity_id": "char_mia",
            "display_name": "Mia",
            "category": "character",
            "template_id": "humanoid_cartoon",
            "num_variations": 1,
            "fast_dev_run": True,
        },
    )
    assert r_ent.status_code == 200
    old_hash = r_ent.json()["entity"]["entity_hash"]

    r_lora = client.put(
        "/api/projects/vn_cartoon/entities/char_mia/lora",
        json={
            "identity_lora_path": "loras/mia_v1.safetensors",
            "identity_lora_weight": 0.90,
        },
    )
    assert r_lora.status_code == 200
    updated_ent = r_lora.json()
    assert updated_ent["canonical_refs"]["identity_lora_path"] == "loras/mia_v1.safetensors"
    assert updated_ent["canonical_refs"]["identity_lora_weight"] == pytest.approx(0.90)
    assert updated_ent["entity_hash"] != old_hash
