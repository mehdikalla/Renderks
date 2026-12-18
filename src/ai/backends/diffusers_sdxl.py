"""src/ai/backends/diffusers_sdxl.py — Backend SDXL + ControlNet + IP-Adapter (import paresseux)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.ai.conditioning.regional_prompt import build_regional_conditioning_plan
from src.ai.postprocess.trimap_cutout import refine_alpha_from_3d_mask
from src.schemas.config import AppConfig
from src.schemas.contracts import (
    ConceptCandidate,
    ConceptRequest,
    RenderRequest,
    RenderResultMeta,
)
from src.utils.io_utils import ensure_dir


def _load_conditioning_image(
    pass_name: str,
    path_str: str,
    width: int,
    height: int,
) -> Image.Image:
    if pass_name == "depth":
        raw = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.dtype == np.uint16:
            depth_u8 = (raw.astype(np.uint32) // 256).astype(np.uint8)
            rgb = np.stack([depth_u8, depth_u8, depth_u8], axis=-1)
            return Image.fromarray(rgb, mode="RGB").resize(
                (width, height),
                Image.Resampling.BILINEAR,
            )
    with Image.open(path_str) as img:
        return img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)


class DiffusersSDXLBackend:
    """Pipeline SDXL Multi-ControlNet + IP-Adapter Style/Identite pour GPU Vast.ai."""

    name = "diffusers_sdxl"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self._pipelines: dict[tuple[str, ...], Any] = {}
        self._ip_adapter_loaded: set[tuple[str, ...]] = set()
        self._loaded_lora_by_key: dict[tuple[str, ...], str] = {}

    def _resolve_device_and_dtype(self) -> tuple[str, Any]:
        import torch

        if self.config.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.config.device

        if device == "cpu":
            return device, torch.float32

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return device, dtype_map[self.config.dtype]

    def _make_generator(self, seed: int, device: str) -> Any:
        import torch

        gen_device = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        return torch.Generator(device=gen_device).manual_seed(seed)

    def _load_pipeline(self, active_control_keys: list[str]) -> Any:
        cache_key = tuple(active_control_keys)
        if cache_key in self._pipelines:
            return self._pipelines[cache_key]

        from diffusers import (
            ControlNetModel,
            DPMSolverMultistepScheduler,
            StableDiffusionXLControlNetPipeline,
            StableDiffusionXLPipeline,
        )

        device, torch_dtype = self._resolve_device_and_dtype()
        repo_map = {
            "depth": self.config.controlnet_depth_id,
            "openpose": self.config.controlnet_openpose_id,
            "normal": self.config.controlnet_normal_id,
        }

        if active_control_keys:
            controlnets = [
                ControlNetModel.from_pretrained(repo_map[k], torch_dtype=torch_dtype)
                for k in active_control_keys
            ]
            cn_arg: Any = controlnets[0] if len(controlnets) == 1 else controlnets
            pipe: Any = StableDiffusionXLControlNetPipeline.from_pretrained(
                self.config.base_model_id,
                controlnet=cn_arg,
                torch_dtype=torch_dtype,
            )
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                self.config.base_model_id,
                torch_dtype=torch_dtype,
            )

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
        )
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()

        if (
            self.config.cpu_offload
            and device.startswith("cuda")
            and hasattr(pipe, "enable_model_cpu_offload")
        ):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

        self._pipelines[cache_key] = pipe
        return pipe

    def _prepare_ip_adapter(
        self,
        pipe: Any,
        cache_key: tuple[str, ...],
        request: RenderRequest,
    ) -> Any:
        ref_paths = [*request.style_ref_paths, *request.identity_ref_paths]
        existing = [p for p in ref_paths if Path(p).is_file()]
        if not existing or not hasattr(pipe, "load_ip_adapter"):
            return None

        if cache_key not in self._ip_adapter_loaded:
            pipe.load_ip_adapter(
                self.config.ip_adapter_repo,
                subfolder="sdxl_models",
                weight_name=self.config.ip_adapter_weight,
            )
            self._ip_adapter_loaded.add(cache_key)

        has_style = any(Path(p).is_file() for p in request.style_ref_paths)
        has_id = any(Path(p).is_file() for p in request.identity_ref_paths)
        scale = (
            max(request.ip_adapter_style_weight, request.ip_adapter_identity_weight)
            if (has_style and has_id)
            else (
                request.ip_adapter_style_weight
                if has_style
                else request.ip_adapter_identity_weight
            )
        )
        if hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(float(scale))

        with Image.open(existing[0]) as ref_img:
            return ref_img.convert("RGB")

    def _prepare_lora(self, pipe: Any, cache_key: tuple[str, ...], request: RenderRequest) -> None:
        if not request.lora_path or not Path(request.lora_path).is_file():
            return
        if not hasattr(pipe, "load_lora_weights"):
            return
        if self._loaded_lora_by_key.get(cache_key) != request.lora_path:
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
            pipe.load_lora_weights(request.lora_path)
            self._loaded_lora_by_key[cache_key] = request.lora_path
        if hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora(lora_scale=float(request.lora_weight))

    def render_scene(
        self,
        request: RenderRequest,
        output_path: Path,
    ) -> RenderResultMeta:
        t0 = time.perf_counter()
        device, _ = self._resolve_device_and_dtype()

        active_keys: list[str] = []
        control_images: list[Image.Image] = []
        control_scales: list[float] = []
        for key in ("depth", "openpose", "normal"):
            pass_file = request.pass_paths.get(key)
            weight = float(request.controlnet_weights.get(key, 0.0))
            if pass_file and Path(pass_file).is_file() and weight > 0.0:
                active_keys.append(key)
                control_images.append(
                    _load_conditioning_image(key, pass_file, request.width, request.height)
                )
                control_scales.append(weight)

        positive_prompt = request.positive_prompt
        seg_path = request.pass_paths.get("segmentation")
        if (
            seg_path
            and Path(seg_path).is_file()
            and request.regional_prompts
            and request.segmentation_palette
        ):
            with Image.open(seg_path) as seg_img:
                resized_seg = seg_img.convert("RGB").resize(
                    (request.width, request.height),
                    Image.Resampling.NEAREST,
                )
                seg_arr = np.asarray(resized_seg, dtype=np.uint8)
            plan = build_regional_conditioning_plan(
                segmentation_rgb=seg_arr,
                palette=request.segmentation_palette,
                regional_prompts=request.regional_prompts,
                base_prompt=positive_prompt,
            )
            positive_prompt = plan.enriched_prompt

        cache_key = tuple(active_keys)
        pipe = self._load_pipeline(active_keys)
        self._prepare_lora(pipe, cache_key, request)
        ip_image = self._prepare_ip_adapter(pipe, cache_key, request)

        kwargs: dict[str, Any] = {
            "prompt": positive_prompt,
            "negative_prompt": request.negative_prompt,
            "num_inference_steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "width": request.width,
            "height": request.height,
            "generator": self._make_generator(request.seed, device),
        }
        if active_keys:
            kwargs["image"] = control_images[0] if len(control_images) == 1 else control_images
            kwargs["controlnet_conditioning_scale"] = (
                control_scales[0] if len(control_scales) == 1 else control_scales
            )
        if ip_image is not None:
            kwargs["ip_adapter_image"] = ip_image

        vram_peak_mb: float | None = None
        if device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        result = pipe(**kwargs)
        generated_rgb = result.images[0].convert("RGB")

        if device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

        alpha_path = request.pass_paths.get("alpha")
        if alpha_path and Path(alpha_path).is_file():
            with Image.open(alpha_path) as alpha_img:
                alpha_u8 = np.asarray(alpha_img.convert("L"), dtype=np.uint8)
            rgba_out = refine_alpha_from_3d_mask(
                generated_rgb,
                alpha_3d_u8=alpha_u8,
                mode=request.cutout_mode,
                erode_px=request.trimap_erode_px,
                dilate_px=request.trimap_dilate_px,
            )
        else:
            rgba_out = generated_rgb.convert("RGBA")

        ensure_dir(output_path.parent)
        rgba_out.save(output_path)

        return RenderResultMeta(
            scene_id=request.scene_id,
            backend_name=self.name,
            used_seed=request.seed,
            output_rgba_path=str(output_path),
            duration_sec=round(time.perf_counter() - t0, 4),
            vram_peak_mb=vram_peak_mb,
        )

    def generate_variations(
        self,
        request: ConceptRequest,
        output_dir: Path,
    ) -> list[ConceptCandidate]:
        """Genere un panel de variations de style pour validation d'entite."""
        ensure_dir(output_dir)
        candidates: list[ConceptCandidate] = []

        for idx in range(1, request.num_variations + 1):
            var_id = f"var_{idx:02d}"
            seed = request.base_seed + idx - 1
            out_path = output_dir / f"{var_id}.png"
            render_req = RenderRequest(
                scene_id=f"{request.entity_id}_{var_id}",
                positive_prompt=request.positive_prompt,
                negative_prompt=request.negative_prompt,
                steps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=seed,
                width=request.width,
                height=request.height,
                controlnet_weights=request.controlnet_weights,
                style_ref_paths=request.style_ref_paths,
                identity_ref_paths=request.input_ref_paths,
                ip_adapter_style_weight=request.ip_adapter_style_weight,
                pass_paths=request.pass_paths,
                lora_path=request.lora_path,
                lora_weight=request.lora_weight,
                cutout_mode=request.cutout_mode,
                trimap_erode_px=request.trimap_erode_px,
                trimap_dilate_px=request.trimap_dilate_px,
            )
            self.render_scene(render_req, out_path)
            candidates.append(
                ConceptCandidate(
                    variation_id=var_id,
                    image_path=str(out_path),
                    seed=seed,
                    backend_name=self.name,
                )
            )

        return candidates
