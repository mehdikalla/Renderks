"""src/ai/backends/mock_backend.py — Backend deterministe hors GPU (cel-shading)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.ai.conditioning.regional_prompt import build_regional_conditioning_plan
from src.ai.postprocess.trimap_cutout import refine_alpha_from_3d_mask
from src.schemas.contracts import (
    ConceptCandidate,
    ConceptRequest,
    RenderRequest,
    RenderResultMeta,
)
from src.utils.io_utils import ensure_dir

Float32Array = NDArray[np.float32]


def _load_rgb(path_str: str | None, width: int, height: int) -> Float32Array:
    if not path_str:
        return np.zeros((height, width, 3), dtype=np.float32)
    with Image.open(path_str) as raw:
        img = raw.convert("RGB").resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.float32) / 255.0


def _load_gray(path_str: str | None, width: int, height: int) -> Float32Array:
    if not path_str:
        return np.zeros((height, width), dtype=np.float32)
    with Image.open(path_str) as raw:
        img = raw.convert("L").resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.float32) / 255.0


class MockArtisticBackend:
    """Backend rapide deterministe pour tests locaux --fast_dev_run et CI sans GPU."""

    name = "mock"

    def render_scene(
        self,
        request: RenderRequest,
        output_path: Path,
    ) -> RenderResultMeta:
        t0 = time.perf_counter()
        width, height = request.width, request.height
        passes = request.pass_paths

        seg_rgb = _load_rgb(passes.get("segmentation"), width, height)
        normal_rgb = _load_rgb(passes.get("normal"), width, height)
        alpha_f = _load_gray(passes.get("alpha"), width, height)
        if float(alpha_f.max()) < 1e-4 and "segmentation" in passes:
            alpha_f = (seg_rgb.sum(axis=-1) > 1e-3).astype(np.float32)

        # Planification regionale si segmentation + prompts regionaux fournis
        if "segmentation" in passes and request.regional_prompts and request.segmentation_palette:
            seg_u8 = (seg_rgb * 255.0).astype(np.uint8)
            build_regional_conditioning_plan(
                segmentation_rgb=seg_u8,
                palette=request.segmentation_palette,
                regional_prompts=request.regional_prompts,
                base_prompt=request.positive_prompt,
            )

        rng = np.random.default_rng(request.seed)
        light_dir = np.array(
            [float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.3, 0.7)), 0.75],
            dtype=np.float32,
        )
        light_dir /= float(np.linalg.norm(light_dir))
        tint = np.array(
            [
                float(rng.uniform(0.90, 1.10)),
                float(rng.uniform(0.90, 1.10)),
                float(rng.uniform(0.90, 1.10)),
            ],
            dtype=np.float32,
        )

        normals = normal_rgb * 2.0 - 1.0
        n_dot_l = np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)

        cel_shade = np.where(
            n_dot_l > 0.65,
            1.05,
            np.where(n_dot_l > 0.25, 0.82, 0.58),
        ).astype(np.float32)

        base_color = (
            seg_rgb
            if float(seg_rgb.max()) > 0.0
            else np.full((height, width, 3), 0.75, dtype=np.float32)
        )
        shaded_rgb = np.clip(base_color * tint[None, None, :] * cel_shade[:, :, None], 0.0, 1.0)

        if "crease" in passes:
            ink = _load_gray(passes.get("crease"), width, height)
        else:
            gx = cv2.Sobel(alpha_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(alpha_f, cv2.CV_32F, 0, 1, ksize=3)
            ink = np.clip(np.sqrt(gx * gx + gy * gy) * 0.7, 0.0, 1.0)

        ink_mask = np.clip(1.0 - ink * 0.75, 0.15, 1.0)[:, :, None]
        final_rgb = np.clip(shaded_rgb * ink_mask, 0.0, 1.0)
        rgb_u8 = (final_rgb * 255.0).astype(np.uint8)
        rgb_img = Image.fromarray(rgb_u8, mode="RGB")

        alpha_3d_u8 = (np.clip(alpha_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgba_img = refine_alpha_from_3d_mask(
            rgb_img,
            alpha_3d_u8=alpha_3d_u8,
            mode=request.cutout_mode,
            erode_px=request.trimap_erode_px,
            dilate_px=request.trimap_dilate_px,
        )

        ensure_dir(output_path.parent)
        rgba_img.save(output_path)

        return RenderResultMeta(
            scene_id=request.scene_id,
            backend_name=self.name,
            used_seed=request.seed,
            output_rgba_path=str(output_path),
            duration_sec=round(time.perf_counter() - t0, 4),
            vram_peak_mb=None,
        )

    def generate_variations(
        self,
        request: ConceptRequest,
        output_dir: Path,
    ) -> list[ConceptCandidate]:
        """Genere un panel de variations deterministes pour la validation d'entite."""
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
