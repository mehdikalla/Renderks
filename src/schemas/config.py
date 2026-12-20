"""src/schemas/config.py — Configuration applicative validee par Pydantic v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PassType = Literal["depth", "normal", "segmentation", "alpha", "openpose", "crease"]
DeviceType = Literal["auto", "cuda", "cpu"]
IKSolverType = Literal["dls", "fabrik", "ccd"]
RenderBackendType = Literal["moderngl"]
HeadlessBackendType = Literal["auto", "egl", "osmesa"]
AIBackendType = Literal["diffusers_sdxl", "gemini_image", "mock"]
DTypeType = Literal["float16", "bfloat16", "float32"]
SchedulerType = Literal["euler_a", "dpmpp_2m_karras"]
CutoutModeType = Literal["trimap_matting", "alpha_3d_strict", "solid_bg_matting"]
IntentCompilerType = Literal["rule", "llm"]
LLMProviderType = Literal["openai", "gemini"]
ImageFormatType = Literal["webp", "png"]
AnchorAlignmentType = Literal["bottom_center", "center"]


def _default_passes() -> list[PassType]:
    return ["depth", "normal", "segmentation", "alpha", "openpose"]


class AppConfig(BaseModel):
    """Configuration globale de l'application chargee depuis config.yaml et la CLI."""

    model_config = ConfigDict(extra="forbid")

    # --- 1. Parametres generaux et execution ---
    seed: int = Field(default=42, ge=0)
    fast_dev_run: bool = False
    device: DeviceType = "auto"
    profiler: bool = False

    # --- 2. Chemins et projet ---
    projects_dir: str = "./projects"
    runs_dir: str = "./runs"
    active_project: str | None = None

    # --- 3. Noyau 3D, cinematique et heuristiques ---
    ik_solver: IKSolverType = "dls"
    ik_damping: float = Field(default=0.05, gt=0.0)
    ik_max_iters: int = Field(default=40, ge=1)
    ik_nullspace_gain: float = Field(default=0.15, ge=0.0, le=1.0)
    grounding_enabled: bool = True
    balance_enabled: bool = True
    collision_enabled: bool = True
    collision_margin_m: float = Field(default=0.012, ge=0.0)

    # --- 4. Moteur de rendu des passes 3D ---
    render_backend: RenderBackendType = "moderngl"
    headless_backend: HeadlessBackendType = "auto"
    render_width: int = Field(default=1024, ge=64)
    render_height: int = Field(default=1024, ge=64)
    passes: list[PassType] = Field(default_factory=_default_passes)

    # --- 5. Pipeline IA artistique (Local / Vast.ai) ---
    ai_backend: AIBackendType = "diffusers_sdxl"
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_id: str | None = "madebyollin/sdxl-vae-fp16-fix"
    clip_skip: int = Field(default=2, ge=1, le=4)
    sdxl_scheduler: SchedulerType = "euler_a"
    hires_fix_enabled: bool = False
    hires_fix_scale: float = Field(default=1.5, ge=1.0, le=2.0)
    hires_fix_denoise: float = Field(default=0.32, ge=0.05, le=0.85)
    face_detailer_denoise: float = Field(default=0.38, ge=0.05, le=0.85)
    face_detailer_size: int = Field(default=768, ge=256, le=1024)
    gemini_image_model: str = "gemini-nano-banana-2.1"
    enable_face_detailer: bool = True
    controlnet_depth_id: str = "diffusers/controlnet-depth-sdxl-1.0"
    controlnet_openpose_id: str = "thibaud/controlnet-openpose-sdxl-1.0"
    controlnet_normal_id: str = "xinsir/controlnet-union-sdxl-1.0"
    ip_adapter_repo: str = "h94/IP-Adapter"
    ip_adapter_weight: str = "ip-adapter-plus_sdxl_vit-h.safetensors"
    dtype: DTypeType = "float16"
    cpu_offload: bool = True
    num_inference_steps: int = Field(default=28, ge=1)
    guidance_scale: float = Field(default=6.5, ge=0.0)
    cutout_mode: CutoutModeType = "trimap_matting"
    trimap_erode_px: int = Field(default=4, ge=0)
    trimap_dilate_px: int = Field(default=12, ge=0)

    # --- 6. Compilateur d'intention 3D (API externe) ---
    intent_compiler: IntentCompilerType = "rule"
    llm_provider: LLMProviderType = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    api_timeout_s: float = Field(default=30.0, gt=0.0)

    # --- 7. Export Ren'Py ---
    canvas_width: int = Field(default=1920, ge=64)
    canvas_height: int = Field(default=1080, ge=64)
    image_format: ImageFormatType = "webp"
    pixels_per_meter: float = Field(default=520.0, gt=0.0)
    anchor_alignment: AnchorAlignmentType = "bottom_center"

    # --- 8. Interface 3D (Viser) ---
    ui_host: str = "0.0.0.0"
    ui_port: int = Field(default=8080, ge=1, le=65535)


def load_app_config(
    yaml_path: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Charge la configuration depuis YAML, applique les surcharges CLI et fast_dev_run."""
    raw_data: dict[str, Any] = {}
    known_fields = set(AppConfig.model_fields.keys())

    if yaml_path is not None and yaml_path.is_file():
        with yaml_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if key in known_fields:
                    raw_data[key] = value
                else:
                    print(f"[AVERTISSEMENT] Parametre '{key}' du YAML non reconnu par AppConfig.")
        elif loaded is not None:
            raise ValueError(f"Le fichier YAML '{yaml_path}' doit contenir un dictionnaire.")

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None and key in known_fields:
                raw_data[key] = value

    config = AppConfig.model_validate(raw_data)

    if config.fast_dev_run:
        config = config.model_copy(
            update={
                "ai_backend": "mock",
                "render_width": min(config.render_width, 512),
                "render_height": min(config.render_height, 512),
                "num_inference_steps": min(config.num_inference_steps, 4),
            }
        )

    return config
