"""src/exporter/anchor_aligner.py — Normalisation d'echelle physique et ancrage sans jitter."""

from __future__ import annotations

import math

from PIL import Image

from src.schemas.config import AnchorAlignmentType
from src.schemas.project import RenpyTargetConfig


def align_sprite_to_renpy_canvas(
    rgba: Image.Image,
    target_config: RenpyTargetConfig,
    anchor_alignment: AnchorAlignmentType = "bottom_center",
    camera_view_height_m: float | None = None,
    margin_px: int = 8,
) -> Image.Image:
    """Met a l'echelle physique et recadre un sprite RGBA avec ancre constante."""
    img = rgba.convert("RGBA")

    if camera_view_height_m is not None and camera_view_height_m > 0.0:
        scaled_h = min(
            target_config.canvas_height,
            max(64, round(camera_view_height_m * target_config.pixels_per_meter)),
        )
        scale = float(scaled_h) / float(max(1, img.height))
        scaled_w = max(1, round(img.width * scale))
        if scaled_w != img.width or scaled_h != img.height:
            img = img.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    bbox = img.getchannel("A").getbbox()
    if bbox is None:
        return img

    left, top, right, bottom = bbox
    top_pad = max(0, top - margin_px)
    bottom_pad = min(img.height, bottom + margin_px)

    if anchor_alignment == "bottom_center":
        cx = 0.5 * float(img.width)
        half_w = max(cx - float(left - margin_px), float(right + margin_px) - cx)
        half_int = max(1, int(math.ceil(half_w)))
        crop_w = 2 * half_int
        crop_h = max(1, bottom_pad - top_pad)
        canvas = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 0))

        src_x0 = max(0, int(math.floor(cx)) - half_int)
        src_x1 = min(img.width, int(math.floor(cx)) + half_int)
        dst_x0 = src_x0 - (int(math.floor(cx)) - half_int)
        cropped = img.crop((src_x0, top_pad, src_x1, bottom_pad))
        canvas.paste(cropped, (dst_x0, 0))
        return canvas

    left_pad = max(0, left - margin_px)
    right_pad = min(img.width, right + margin_px)
    return img.crop((left_pad, top_pad, right_pad, bottom_pad))
