"""src/ai/backends/mock_backend.py — Backend deterministe hors GPU (cel-shading)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.schemas.contracts import RenderRequest, RenderResultMeta
from src.utils.io_utils import ensure_dir

Float32Array = NDArray[np.float32]


def _load_rgb(path_str: str | None, width: int, height: int) -> Float32Array:
    if not path_str:
        return np.zeros((height, width, 3), dtype=np.float32)
    img = Image.open(path_str).convert("RGB").resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(img, dtype=np.float32) / 255.0


def _load_gray(path_str: str | None, width: int, height: int) -> Float32Array:
    if not path_str:
        return np.zeros((height, width), dtype=np.float32)
    img = Image.open(path_str).convert("L").resize((width, height), Image.Resampling.NEAREST)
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

        # Direction d'eclairage deterministe derivee de la graine
        rng = np.random.default_rng(request.seed)
        light_dir = np.array(
            [float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.3, 0.7)), 0.75],
            dtype=np.float32,
        )
        light_dir /= float(np.linalg.norm(light_dir))

        normals = normal_rgb * 2.0 - 1.0
        n_dot_l = np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)

        # Quantification toon a 3 bandes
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
        shaded_rgb = np.clip(base_color * cel_shade[:, :, None], 0.0, 1.0)

        # Encrage deterministe depuis la passe crease ou gradient de silhouette
        if "crease" in passes:
            ink = _load_gray(passes.get("crease"), width, height)
        else:
            gx = cv2.Sobel(alpha_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(alpha_f, cv2.CV_32F, 0, 1, ksize=3)
            ink = np.clip(np.sqrt(gx * gx + gy * gy) * 0.7, 0.0, 1.0)

        ink_mask = np.clip(1.0 - ink * 0.75, 0.15, 1.0)[:, :, None]
        final_rgb = np.clip(shaded_rgb * ink_mask, 0.0, 1.0)

        fg = alpha_f > 0.1
        final_rgb = np.where(fg[:, :, None], final_rgb, 0.0)
        alpha_u8 = (np.clip(alpha_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb_u8 = (final_rgb * 255.0).astype(np.uint8)
        rgba = np.dstack([rgb_u8, alpha_u8])

        ensure_dir(output_path.parent)
        Image.fromarray(rgba, mode="RGBA").save(output_path)

        return RenderResultMeta(
            scene_id=request.scene_id,
            backend_name=self.name,
            used_seed=request.seed,
            output_rgba_path=str(output_path),
            duration_sec=round(time.perf_counter() - t0, 4),
            vram_peak_mb=None,
        )
