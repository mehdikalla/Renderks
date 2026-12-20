"""src/ai/postprocess/__init__.py — Post-traitement alpha et detourage."""

from src.ai.postprocess.trimap_cutout import (
    CUTOUT_REFINERS,
    build_trimap_from_alpha,
    extract_alpha_from_solid_bg,
    refine_alpha_from_3d_mask,
)

__all__ = [
    "CUTOUT_REFINERS",
    "build_trimap_from_alpha",
    "extract_alpha_from_solid_bg",
    "refine_alpha_from_3d_mask",
]
