"""src/ai/backends/gemini_image.py — Backend API Gemini Image (Nano Banana 2.1)."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps

from src.ai.postprocess.trimap_cutout import (
    extract_alpha_from_solid_bg,
    refine_alpha_from_3d_mask,
)
from src.schemas.config import AppConfig, PassType
from src.schemas.contracts import (
    ConceptCandidate,
    ConceptRequest,
    RenderRequest,
    RenderResultMeta,
)
from src.utils.io_utils import ensure_dir

_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_API_REVISION = "2026-05-20"
_VARIATION_HINTS: tuple[str, ...] = (
    "clean even daylight cel-shading, calm confident silhouette",
    "soft cool studio ambient lighting, fine delicate ink lineart",
    "warm golden rim lighting, rich expressive shading contrast",
    "crisp visual novel key art lineart, subtle pastel color harmony",
    "soft painterly anime finish, gentle fabric folds and hair flow",
    "high-clarity dramatic studio key light, vivid eye highlights",
)


def _read_key_from_dotenv(key_name: str, env_path: Path = Path(".env")) -> str | None:
    if not env_path.is_file():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == key_name:
            clean = v.strip().strip('"').strip("'")
            return clean if clean else None
    return None


def _encode_pass_png_b64(pass_name: str, path_str: str, max_side: int = 1024) -> str:
    if pass_name == "depth":
        raw = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.dtype == np.uint16:
            depth_u8 = (raw.astype(np.uint32) // 256).astype(np.uint8)
            rgb = np.stack([depth_u8, depth_u8, depth_u8], axis=-1)
            img = Image.fromarray(rgb, mode="RGB")
        else:
            with Image.open(path_str) as opened:
                img = opened.convert("RGB")
    else:
        with Image.open(path_str) as opened:
            img = opened.convert("RGB")

    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_image_bytes_from_response(data: dict[str, Any]) -> bytes:
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            content = step.get("content")
            if not isinstance(content, list):
                continue
            for item in reversed(content):
                if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
                    return base64.b64decode(str(item["data"]))

    outputs = data.get("outputs")
    if isinstance(outputs, list):
        for item in reversed(outputs):
            if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
                return base64.b64decode(str(item["data"]))

    output_img = data.get("output_image")
    if isinstance(output_img, dict) and output_img.get("data"):
        return base64.b64decode(str(output_img["data"]))

    raise ValueError("La reponse Gemini Interactions ne contient aucune donnee image.")


class GeminiImageBackend:
    """Backend multimodal Gemini Image (Nano Banana 2.1) sans GPU local."""

    name = "gemini_image"

    def __init__(
        self,
        config: AppConfig | None = None,
        api_key: str | None = None,
        base_url: str = _DEFAULT_GEMINI_BASE_URL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def _resolve_api_key(self) -> str:
        raw = self._api_key if self._api_key is not None else os.environ.get("GEMINI_API_KEY")
        if raw is None or not raw.strip():
            raw = _read_key_from_dotenv("GEMINI_API_KEY")
        if raw is None or not raw.strip():
            raise RuntimeError(
                "Cle API 'GEMINI_API_KEY' absente. Configurez-la dans Parametres API (.env) "
                "pour utiliser le backend 'gemini_image'."
            )
        return raw.strip()

    def _build_input_payload(
        self,
        request: RenderRequest,
    ) -> list[dict[str, Any]]:
        image_roles: list[str] = []
        image_blocks: list[dict[str, Any]] = []

        id_refs = [p for p in request.identity_ref_paths if Path(p).is_file()]
        if id_refs:
            image_roles.append(
                f"Image {len(image_blocks) + 1} (reference identite) : conserver strictement "
                "le visage, la coiffure, la tenue et la palette de ce personnage."
            )
            image_blocks.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": _encode_pass_png_b64("ref", id_refs[0]),
                }
            )

        style_refs = [p for p in request.style_ref_paths if Path(p).is_file()]
        if style_refs:
            image_roles.append(
                f"Image {len(image_blocks) + 1} (reference style) : reproduire le style "
                "d'encrage, d'ombrage et de rendu graphique."
            )
            image_blocks.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": _encode_pass_png_b64("style", style_refs[0]),
                }
            )

        pass_specs: tuple[tuple[PassType, str], ...] = (
            (
                "openpose",
                "squelette et cadrage exacts de la pose cible (ne pas dessiner le squelette)",
            ),
            (
                "depth",
                "volume, proportions et perspective 3D (ne pas dessiner de mannequin plastique)",
            ),
        )
        for pass_name, desc in pass_specs:
            pass_file = request.pass_paths.get(pass_name)
            if pass_file and Path(pass_file).is_file():
                image_roles.append(
                    f"Image {len(image_blocks) + 1} (passe {pass_name}) : suivre {desc}."
                )
                image_blocks.append(
                    {
                        "type": "image",
                        "mime_type": "image/png",
                        "data": _encode_pass_png_b64(pass_name, pass_file),
                    }
                )

        parts: list[str] = [
            "Genere un sprite 2D haute qualite pret pour un visual novel Ren'Py.",
            f"Description et style : {request.positive_prompt}",
        ]
        if request.regional_prompts:
            details = ", ".join(f"{k}: {v}" for k, v in request.regional_prompts.items())
            parts.append(f"Details par zone : {details}.")
        if request.negative_prompt:
            parts.append(f"A eviter absolument : {request.negative_prompt}.")
        parts.append(
            "Exigence stricte de cadrage et detourage : personnage entierement visible selon "
            "le cadrage demande, isole sur un fond BLANC UNI PUR (#FFFFFF), sans decor, "
            "sans texte, sans filigrane, sans ombre portee au sol."
        )
        if image_roles:
            parts.append("Roles des images jointes :\n" + "\n".join(image_roles))

        return [{"type": "text", "text": "\n".join(parts)}, *image_blocks]

    def render_scene(
        self,
        request: RenderRequest,
        output_path: Path,
    ) -> RenderResultMeta:
        t0 = time.perf_counter()
        api_key = self._resolve_api_key()
        model = self.config.gemini_image_model
        url = f"{self.base_url}/interactions"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "Api-Revision": _API_REVISION,
        }
        body = {
            "model": model,
            "input": self._build_input_payload(request),
        }

        with httpx.Client(
            timeout=max(self.config.api_timeout_s, 60.0),
            transport=self.transport,
        ) as client:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Echec Gemini Image ({model}) : HTTP {resp.status_code}."
                )
            data = resp.json()

        img_bytes = _extract_image_bytes_from_response(data)
        with Image.open(io.BytesIO(img_bytes)) as raw_img:
            rgb_img = raw_img.convert("RGB")

        if rgb_img.size != (request.width, request.height):
            rgb_img = ImageOps.pad(
                rgb_img,
                (request.width, request.height),
                method=Image.Resampling.LANCZOS,
                color=(255, 255, 255),
            )

        alpha_u8: np.ndarray[Any, np.dtype[np.uint8]] | None = None
        alpha_path = request.pass_paths.get("alpha")
        if alpha_path and Path(alpha_path).is_file():
            with Image.open(alpha_path) as alpha_img:
                alpha_u8 = np.asarray(alpha_img.convert("L"), dtype=np.uint8)

        if request.cutout_mode == "alpha_3d_strict" and alpha_u8 is not None:
            rgba_out = refine_alpha_from_3d_mask(
                rgb_img,
                alpha_3d_u8=alpha_u8,
                mode="alpha_3d_strict",
            )
        else:
            # Preserve cheveux et vetements qui depassent du mannequin 3D
            rgba_out = extract_alpha_from_solid_bg(rgb_img, alpha_3d_u8=alpha_u8)

        ensure_dir(output_path.parent)
        rgba_out.save(output_path)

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
        """Genere un panel de variations de style distinctes via Gemini Image."""
        ensure_dir(output_dir)
        candidates: list[ConceptCandidate] = []

        for idx in range(1, request.num_variations + 1):
            var_id = f"var_{idx:02d}"
            seed = request.base_seed + idx - 1
            hint = _VARIATION_HINTS[(idx - 1) % len(_VARIATION_HINTS)]
            out_path = output_dir / f"{var_id}.png"
            render_req = RenderRequest(
                scene_id=f"{request.entity_id}_{var_id}",
                positive_prompt=f"{request.positive_prompt}, {hint}",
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
