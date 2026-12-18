"""src/ai/conditioning/regional_prompt.py — Extraction de masques et prompts regionaux."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UInt8Array = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class RegionalMaskEntry:
    """Masque binaire et descripteur associes a une region de segmentation Color ID."""

    part_key: str
    prompt: str
    mask: BoolArray
    area_ratio: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class RegionalConditioningPlan:
    """Plan de conditionnement regional extrait de la passe segmentation 3D."""

    regions: list[RegionalMaskEntry]
    enriched_prompt: str


def _match_part_prompt(
    key: str,
    part_prompts: dict[str, str],
) -> str | None:
    if key in part_prompts and part_prompts[key].strip():
        return part_prompts[key].strip()
    # Recherche par suffixe ou prefixe semantique (ex: "alice_0.head" <-> "head.face")
    best_match: str | None = None
    best_len = -1
    for tag, text in part_prompts.items():
        clean = text.strip()
        if not clean:
            continue
        if key.endswith(f".{tag}") or key == tag or tag.startswith(f"{key}."):
            if len(tag) > best_len:
                best_len = len(tag)
                best_match = clean
    return best_match


def build_regional_conditioning_plan(
    segmentation_rgb: UInt8Array,
    palette: dict[str, tuple[int, int, int]],
    regional_prompts: dict[str, str],
    base_prompt: str,
    min_area_ratio: float = 0.002,
) -> RegionalConditioningPlan:
    """Construit les masques regionaux et enrichit le prompt depuis la passe Color ID."""
    height, width = segmentation_rgb.shape[:2]
    total_pixels = max(1, height * width)

    regions: list[RegionalMaskEntry] = []
    for key, rgb in palette.items():
        prompt_text = _match_part_prompt(key, regional_prompts)
        if not prompt_text:
            continue

        mask = (
            (segmentation_rgb[:, :, 0] == rgb[0])
            & (segmentation_rgb[:, :, 1] == rgb[1])
            & (segmentation_rgb[:, :, 2] == rgb[2])
        )
        pixel_count = int(mask.sum())
        area_ratio = float(pixel_count) / float(total_pixels)
        if area_ratio < min_area_ratio:
            continue

        ys, xs = np.where(mask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        regions.append(
            RegionalMaskEntry(
                part_key=key,
                prompt=prompt_text,
                mask=mask,
                area_ratio=area_ratio,
                bbox_xyxy=bbox,
            )
        )

    regions.sort(key=lambda r: r.area_ratio, reverse=True)
    seen_prompts: list[str] = []
    for reg in regions:
        if reg.prompt not in seen_prompts:
            seen_prompts.append(reg.prompt)

    base_clean = base_prompt.strip()
    if seen_prompts:
        region_clause = ", ".join(seen_prompts)
        enriched = f"{base_clean}, {region_clause}" if base_clean else region_clause
    else:
        enriched = base_clean

    return RegionalConditioningPlan(regions=regions, enriched_prompt=enriched)
