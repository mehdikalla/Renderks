"""src/ai/backends/diffusers_sdxl.py — Backend SDXL + ControlNet + IP-Adapter (import paresseux)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.ai.conditioning.regional_prompt import build_regional_conditioning_plan
from src.ai.postprocess.trimap_cutout import (
    extract_alpha_from_solid_bg,
    refine_alpha_from_3d_mask,
)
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


def find_face_bbox_from_segmentation(
    segmentation_rgb: np.ndarray[Any, np.dtype[np.uint8]],
    palette: dict[str, tuple[int, int, int]],
    pad_ratio: float = 0.45,
) -> tuple[int, int, int, int] | None:
    """Localise la bounding box du visage/tete depuis la passe Color ID sans anti-aliasing."""
    h, w = segmentation_rgb.shape[:2]
    head_mask = np.zeros((h, w), dtype=bool)
    for key, color in palette.items():
        low_key = key.lower()
        if "head" in low_key or "face" in low_key:
            match = np.all(segmentation_rgb == np.asarray(color, dtype=np.uint8), axis=-1)
            head_mask |= match

    ys, xs = np.where(head_mask)
    if len(xs) == 0:
        return None

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    )


def blend_patch_with_feather(
    base_img: Image.Image,
    patch_img: Image.Image,
    bbox: tuple[int, int, int, int],
    feather_px: int = 12,
) -> Image.Image:
    """Fusionne un patch raffine (ex: visage) dans base_img via un masque gaussien adouci."""
    out = base_img.convert("RGB").copy()
    bw, bh = out.size
    x1 = max(0, min(bw, int(bbox[0])))
    y1 = max(0, min(bh, int(bbox[1])))
    x2 = max(0, min(bw, int(bbox[2])))
    y2 = max(0, min(bh, int(bbox[3])))
    pw = x2 - x1
    ph = y2 - y1
    if pw <= 0 or ph <= 0:
        return out

    resized_patch = patch_img.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
    patch_arr = np.asarray(resized_patch, dtype=np.float32)

    base_arr = np.asarray(out, dtype=np.float32)
    roi_arr = base_arr[y1:y2, x1:x2]

    eff_feather = min(max(0, int(feather_px)), pw // 4, ph // 4)
    if eff_feather > 0:
        mask: np.ndarray[Any, np.dtype[np.float32]] = np.zeros((ph, pw), dtype=np.float32)
        mask[eff_feather : ph - eff_feather, eff_feather : pw - eff_feather] = 1.0
        ksize = max(3, eff_feather * 2 + 1)
        blurred = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=max(1.0, eff_feather / 2.0))
        mask = np.asarray(blurred, dtype=np.float32)
        mask[0, :] = 0.0
        mask[-1, :] = 0.0
        mask[:, 0] = 0.0
        mask[:, -1] = 0.0
        peak = float(mask.max())
        if peak > 1e-6:
            mask = np.clip(mask / peak, 0.0, 1.0).astype(np.float32)
    else:
        mask = np.ones((ph, pw), dtype=np.float32)

    alpha = mask[..., None]
    blended = roi_arr * (1.0 - alpha) + patch_arr * alpha
    base_arr[y1:y2, x1:x2] = np.clip(blended, 0.0, 255.0)
    return Image.fromarray(base_arr.astype(np.uint8), mode="RGB")


def _round_to_mult8(value: float, minimum: int = 64) -> int:
    return max(minimum, int(round(value / 8.0)) * 8)


class DiffusersSDXLBackend:
    """Pipeline SDXL Multi-ControlNet + IP-Adapter Style/Identite pour GPU Vast.ai."""

    name = "diffusers_sdxl"

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self._pipelines: dict[tuple[str, ...], Any] = {}
        self._ip_adapter_loaded: set[tuple[str, ...]] = set()
        self._loaded_loras_by_key: dict[tuple[str, ...], tuple[tuple[str, str, float], ...]] = {}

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

        import diffusers

        ControlNetModel = diffusers.ControlNetModel
        DPMSolverMultistepScheduler = diffusers.DPMSolverMultistepScheduler
        StableDiffusionXLControlNetPipeline = diffusers.StableDiffusionXLControlNetPipeline
        StableDiffusionXLPipeline = diffusers.StableDiffusionXLPipeline
        AutoencoderKL = getattr(diffusers, "AutoencoderKL", None)
        EulerAncestralDiscreteScheduler = getattr(
            diffusers,
            "EulerAncestralDiscreteScheduler",
            None,
        )

        device, torch_dtype = self._resolve_device_and_dtype()
        repo_map = {
            "depth": self.config.controlnet_depth_id,
            "openpose": self.config.controlnet_openpose_id,
            "normal": self.config.controlnet_normal_id,
        }

        extra_kwargs: dict[str, Any] = {}
        if self.config.vae_id and AutoencoderKL is not None:
            vae = AutoencoderKL.from_pretrained(self.config.vae_id, torch_dtype=torch_dtype)
            extra_kwargs["vae"] = vae

        model_path = Path(self.config.base_model_id)
        is_single_file = model_path.is_file() and model_path.suffix.lower() in (
            ".safetensors",
            ".ckpt",
        )

        if active_control_keys:
            controlnets = [
                ControlNetModel.from_pretrained(repo_map[k], torch_dtype=torch_dtype)
                for k in active_control_keys
            ]
            cn_arg: Any = controlnets[0] if len(controlnets) == 1 else controlnets
            if is_single_file and hasattr(StableDiffusionXLControlNetPipeline, "from_single_file"):
                pipe: Any = StableDiffusionXLControlNetPipeline.from_single_file(
                    str(model_path),
                    controlnet=cn_arg,
                    torch_dtype=torch_dtype,
                    **extra_kwargs,
                )
            else:
                pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                    self.config.base_model_id,
                    controlnet=cn_arg,
                    torch_dtype=torch_dtype,
                    **extra_kwargs,
                )
        else:
            if is_single_file and hasattr(StableDiffusionXLPipeline, "from_single_file"):
                pipe = StableDiffusionXLPipeline.from_single_file(
                    str(model_path),
                    torch_dtype=torch_dtype,
                    **extra_kwargs,
                )
            else:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    self.config.base_model_id,
                    torch_dtype=torch_dtype,
                    **extra_kwargs,
                )

        if (
            self.config.sdxl_scheduler == "euler_a"
            and EulerAncestralDiscreteScheduler is not None
        ):
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        else:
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

    def _prepare_loras(
        self,
        pipe: Any,
        cache_key: tuple[str, ...],
        request: RenderRequest,
    ) -> None:
        if not hasattr(pipe, "load_lora_weights"):
            return

        adapters: list[tuple[str, str, float]] = []
        if request.lora_path and Path(request.lora_path).is_file():
            adapters.append(("style", request.lora_path, float(request.lora_weight)))
        for entry in request.extra_loras:
            if entry.path and Path(entry.path).is_file():
                adapters.append((entry.adapter_name, entry.path, float(entry.weight)))

        signature = tuple(adapters)
        if self._loaded_loras_by_key.get(cache_key) == signature:
            return

        if hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()

        if not adapters:
            self._loaded_loras_by_key[cache_key] = ()
            return

        if hasattr(pipe, "set_adapters"):
            names: list[str] = []
            weights: list[float] = []
            for adapter_name, lora_path, weight in adapters:
                pipe.load_lora_weights(lora_path, adapter_name=adapter_name)
                names.append(adapter_name)
                weights.append(weight)
            pipe.set_adapters(names, adapter_weights=weights)
        else:
            _, first_path, first_weight = adapters[0]
            pipe.load_lora_weights(first_path)
            if hasattr(pipe, "fuse_lora"):
                pipe.fuse_lora(lora_scale=first_weight)

        self._loaded_loras_by_key[cache_key] = signature

    def _make_img2img_pipeline(self, pipe: Any) -> Any | None:
        try:
            import diffusers
        except ImportError:
            return None

        img2img_cls = getattr(diffusers, "StableDiffusionXLImg2ImgPipeline", None)
        if img2img_cls is None or not hasattr(img2img_cls, "from_pipe"):
            return None
        return img2img_cls.from_pipe(pipe)

    def _run_hires_fix(
        self,
        img2img_pipe: Any,
        image_rgb: Image.Image,
        positive_prompt: str,
        negative_prompt: str,
        request: RenderRequest,
        device: str,
    ) -> Image.Image:
        base_w, base_h = image_rgb.size
        new_w = _round_to_mult8(base_w * self.config.hires_fix_scale)
        new_h = _round_to_mult8(base_h * self.config.hires_fix_scale)
        upscaled = image_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

        i2i_kwargs: dict[str, Any] = {
            "prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "image": upscaled,
            "strength": float(self.config.hires_fix_denoise),
            "num_inference_steps": max(10, int(round(request.steps * 0.7))),
            "guidance_scale": request.guidance_scale,
            "generator": self._make_generator(request.seed + 1000, device),
        }
        if self.config.clip_skip > 1 and hasattr(img2img_pipe, "text_encoder"):
            i2i_kwargs["clip_skip"] = self.config.clip_skip
        res = img2img_pipe(**i2i_kwargs)
        out_img: Image.Image = res.images[0].convert("RGB")
        return out_img

    def _run_face_detailer(
        self,
        img2img_pipe: Any,
        image_rgb: Image.Image,
        seg_arr: np.ndarray[Any, np.dtype[np.uint8]],
        positive_prompt: str,
        negative_prompt: str,
        request: RenderRequest,
        device: str,
    ) -> Image.Image:
        bbox_seg = find_face_bbox_from_segmentation(
            seg_arr,
            request.segmentation_palette,
            pad_ratio=0.50,
        )
        if bbox_seg is None:
            return image_rgb

        seg_h, seg_w = seg_arr.shape[:2]
        img_w, img_h = image_rgb.size
        sx = img_w / max(1, seg_w)
        sy = img_h / max(1, seg_h)
        bbox = (
            max(0, int(round(bbox_seg[0] * sx))),
            max(0, int(round(bbox_seg[1] * sy))),
            min(img_w, int(round(bbox_seg[2] * sx))),
            min(img_h, int(round(bbox_seg[3] * sy))),
        )
        if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8:
            return image_rgb

        crop = image_rgb.crop(bbox)
        target_sz = self.config.face_detailer_size
        crop_resized = crop.resize((target_sz, target_sz), Image.Resampling.LANCZOS)
        face_prompt = (
            f"{positive_prompt}, detailed expressive eyes, clean facial lineart, sharp features"
        )
        fd_kwargs: dict[str, Any] = {
            "prompt": face_prompt,
            "negative_prompt": negative_prompt,
            "image": crop_resized,
            "strength": float(self.config.face_detailer_denoise),
            "num_inference_steps": max(12, int(round(request.steps * 0.8))),
            "guidance_scale": request.guidance_scale,
            "generator": self._make_generator(request.seed + 2000, device),
        }
        if self.config.clip_skip > 1 and hasattr(img2img_pipe, "text_encoder"):
            fd_kwargs["clip_skip"] = self.config.clip_skip
        refined_patch = img2img_pipe(**fd_kwargs).images[0].convert("RGB")
        return blend_patch_with_feather(image_rgb, refined_patch, bbox, feather_px=12)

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
        if (
            request.cutout_mode == "solid_bg_matting"
            and "solid white background" not in positive_prompt.lower()
        ):
            positive_prompt = (
                f"{positive_prompt}, simple solid white background, isolated character sprite"
            )
        seg_arr: np.ndarray[Any, np.dtype[np.uint8]] | None = None
        seg_path = request.pass_paths.get("segmentation")
        if seg_path and Path(seg_path).is_file() and request.segmentation_palette:
            with Image.open(seg_path) as seg_img:
                resized_seg = seg_img.convert("RGB").resize(
                    (request.width, request.height),
                    Image.Resampling.NEAREST,
                )
                seg_arr = np.asarray(resized_seg, dtype=np.uint8)
            if request.regional_prompts:
                plan = build_regional_conditioning_plan(
                    segmentation_rgb=seg_arr,
                    palette=request.segmentation_palette,
                    regional_prompts=request.regional_prompts,
                    base_prompt=positive_prompt,
                )
                positive_prompt = plan.enriched_prompt

        cache_key = tuple(active_keys)
        pipe = self._load_pipeline(active_keys)
        self._prepare_loras(pipe, cache_key, request)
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
        if self.config.clip_skip > 1 and hasattr(pipe, "text_encoder"):
            kwargs["clip_skip"] = self.config.clip_skip
        if active_keys:
            kwargs["image"] = control_images[0] if len(control_images) == 1 else control_images
            kwargs["controlnet_conditioning_scale"] = (
                control_scales[0] if len(control_scales) == 1 else control_scales
            )
            if hasattr(pipe, "controlnet"):
                guidance_ends = [0.95 if k == "openpose" else 0.60 for k in active_keys]
                kwargs["control_guidance_end"] = (
                    guidance_ends[0] if len(guidance_ends) == 1 else guidance_ends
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

        need_hires = self.config.hires_fix_enabled and self.config.hires_fix_scale > 1.01
        need_face = (
            self.config.enable_face_detailer
            and seg_arr is not None
            and bool(request.segmentation_palette)
        )
        if need_hires or need_face:
            img2img_pipe = self._make_img2img_pipeline(pipe)
            if img2img_pipe is not None:
                if need_hires:
                    generated_rgb = self._run_hires_fix(
                        img2img_pipe=img2img_pipe,
                        image_rgb=generated_rgb,
                        positive_prompt=positive_prompt,
                        negative_prompt=request.negative_prompt,
                        request=request,
                        device=device,
                    )
                if need_face and seg_arr is not None:
                    generated_rgb = self._run_face_detailer(
                        img2img_pipe=img2img_pipe,
                        image_rgb=generated_rgb,
                        seg_arr=seg_arr,
                        positive_prompt=positive_prompt,
                        negative_prompt=request.negative_prompt,
                        request=request,
                        device=device,
                    )

        if device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

        alpha_u8: np.ndarray[Any, np.dtype[np.uint8]] | None = None
        alpha_path = request.pass_paths.get("alpha")
        if alpha_path and Path(alpha_path).is_file():
            with Image.open(alpha_path) as alpha_img:
                alpha_gray = alpha_img.convert("L")
                if alpha_gray.size != generated_rgb.size:
                    alpha_gray = alpha_gray.resize(generated_rgb.size, Image.Resampling.NEAREST)
                alpha_u8 = np.asarray(alpha_gray, dtype=np.uint8)

        if request.cutout_mode == "solid_bg_matting":
            rgba_out = extract_alpha_from_solid_bg(generated_rgb, alpha_3d_u8=alpha_u8)
        elif alpha_u8 is not None:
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
