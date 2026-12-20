"""src/ai/postprocess/trimap_cutout.py — Detourage hybride guide par trimap 3D."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.schemas.config import CutoutModeType

UInt8Array = NDArray[np.uint8]


def build_trimap_from_alpha(
    alpha_u8: UInt8Array,
    erode_px: int = 4,
    dilate_px: int = 12,
) -> UInt8Array:
    """Genere un trimap (0=fond, 128=incertain, 255=premier plan) depuis l'alpha 3D."""
    fg_bin = (alpha_u8 > 127).astype(np.uint8)
    if int(fg_bin.max()) == 0:
        return np.zeros_like(alpha_u8, dtype=np.uint8)

    if erode_px > 0:
        k_erode = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * erode_px + 1, 2 * erode_px + 1),
        )
        eroded = cv2.erode(fg_bin, k_erode, iterations=1)
        if int(eroded.max()) == 0:
            eroded = fg_bin.copy()
    else:
        eroded = fg_bin.copy()

    if dilate_px > 0:
        k_dilate = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * dilate_px + 1, 2 * dilate_px + 1),
        )
        dilated = cv2.dilate(fg_bin, k_dilate, iterations=1)
    else:
        dilated = fg_bin.copy()

    trimap = np.zeros_like(alpha_u8, dtype=np.uint8)
    trimap[dilated > 0] = 128
    trimap[eroded > 0] = 255
    return trimap


def _local_color_matting_fallback(
    rgb_f: NDArray[np.float32],
    alpha_prior_f: NDArray[np.float32],
    trimap: UInt8Array,
) -> UInt8Array:
    fg_mask = (trimap == 255).astype(np.float32)
    bg_mask = (trimap == 0).astype(np.float32)

    ksize = (21, 21)
    sigma = 7.0
    fg_w = cv2.GaussianBlur(fg_mask, ksize, sigma)
    bg_w = cv2.GaussianBlur(bg_mask, ksize, sigma)

    global_fg = rgb_f[trimap == 255].mean(axis=0)
    global_bg = rgb_f[trimap == 0].mean(axis=0)

    fg_num = cv2.GaussianBlur(rgb_f * fg_mask[:, :, None], ksize, sigma)
    bg_num = cv2.GaussianBlur(rgb_f * bg_mask[:, :, None], ksize, sigma)

    local_fg = np.where(
        fg_w[:, :, None] > 1e-4,
        fg_num / np.maximum(fg_w[:, :, None], 1e-4),
        global_fg,
    )
    local_bg = np.where(
        bg_w[:, :, None] > 1e-4,
        bg_num / np.maximum(bg_w[:, :, None], 1e-4),
        global_bg,
    )

    d_fg = np.sum((rgb_f - local_fg) ** 2, axis=-1)
    d_bg = np.sum((rgb_f - local_bg) ** 2, axis=-1)
    color_alpha = d_bg / (d_fg + d_bg + 1e-6)

    prior_smooth = cv2.GaussianBlur(alpha_prior_f, (9, 9), 2.5)
    blended = np.clip(0.65 * prior_smooth + 0.35 * color_alpha, 0.0, 1.0)

    out = np.where(trimap == 255, 1.0, np.where(trimap == 0, 0.0, blended))
    return cast(UInt8Array, np.round(out * 255.0).astype(np.uint8))


def extract_alpha_from_solid_bg(
    rgb_image: Image.Image,
    alpha_3d_u8: UInt8Array | None = None,
    bg_tolerance: float = 28.0,
) -> Image.Image:
    """Detoure un sprite sur fond uni en preservant cheveux, vetements et blancs internes."""
    rgb = rgb_image.convert("RGB")
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    h, w = rgb_u8.shape[:2]

    # Couleur mediane du fond estimee sur une bande de 4 px le long des 4 bords
    border_px = min(4, max(1, min(h, w) // 8))
    border_samples = np.concatenate(
        [
            rgb_u8[:border_px, :, :].reshape(-1, 3),
            rgb_u8[h - border_px :, :, :].reshape(-1, 3),
            rgb_u8[:, :border_px, :].reshape(-1, 3),
            rgb_u8[:, w - border_px :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_samples.astype(np.float32), axis=0)

    rgb_f = rgb_u8.astype(np.float32)
    dist = np.linalg.norm(rgb_f - bg_color[None, None, :], axis=-1)
    bg_candidates = (dist <= float(bg_tolerance)).astype(np.uint8)

    # Ne retenir comme fond QUE les composantes connectees aux bords de l'image
    _, labels = cv2.connectedComponents(bg_candidates, connectivity=8)
    edge_labels = np.unique(
        np.concatenate(
            [
                labels[0, :],
                labels[h - 1, :],
                labels[:, 0],
                labels[:, w - 1],
            ]
        )
    )
    edge_labels = edge_labels[edge_labels != 0]
    is_bg = np.isin(labels, edge_labels)

    # Proteger le coeur interieur de la silhouette 3D si fourni
    if alpha_3d_u8 is not None:
        if alpha_3d_u8.shape != (h, w):
            alpha_resized = np.asarray(
                Image.fromarray(alpha_3d_u8, mode="L").resize((w, h), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
        else:
            alpha_resized = alpha_3d_u8
        fg_bin = (alpha_resized > 127).astype(np.uint8)
        if int(fg_bin.max()) > 0:
            k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            core = cv2.erode(fg_bin, k_core, iterations=1)
            if int(core.max()) > 0:
                is_bg[core > 0] = False

    fg_mask = (~is_bg).astype(np.float32)
    # Anti-aliasing doux limite a une bande de 2 px en bordure
    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate((fg_mask > 0.5).astype(np.uint8), k_edge, iterations=1)
    eroded = cv2.erode((fg_mask > 0.5).astype(np.uint8), k_edge, iterations=1)
    edge_band = (dilated > 0) & (eroded == 0)

    ramp = np.clip(
        (dist - float(bg_tolerance) * 0.55) / max(float(bg_tolerance) * 0.9, 1.0),
        0.0,
        1.0,
    )
    blurred = cv2.GaussianBlur(fg_mask, (5, 5), 1.1)
    edge_alpha = np.clip(0.55 * blurred + 0.45 * ramp, 0.0, 1.0)

    alpha_f = np.where(edge_band, edge_alpha, fg_mask)
    alpha_f = np.where(is_bg & ~edge_band, 0.0, alpha_f)
    alpha_f = np.where(~is_bg & ~edge_band, 1.0, alpha_f)
    alpha_out = np.round(np.clip(alpha_f, 0.0, 1.0) * 255.0).astype(np.uint8)

    out = rgb.copy()
    out.putalpha(Image.fromarray(alpha_out, mode="L"))
    return out


def refine_alpha_from_3d_mask(
    rgb_image: Image.Image,
    alpha_3d_u8: UInt8Array,
    mode: CutoutModeType = "trimap_matting",
    erode_px: int = 4,
    dilate_px: int = 12,
) -> Image.Image:
    """Combine image RGB et masque 3D pour produire un detourage RGBA propre."""
    if mode == "solid_bg_matting":
        return extract_alpha_from_solid_bg(rgb_image, alpha_3d_u8=alpha_3d_u8)

    rgb = rgb_image.convert("RGB")
    w, h = rgb.size
    if alpha_3d_u8.shape != (h, w):
        alpha_resized = np.asarray(
            Image.fromarray(alpha_3d_u8, mode="L").resize((w, h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    else:
        alpha_resized = alpha_3d_u8

    if mode == "alpha_3d_strict":
        out = rgb.copy()
        out.putalpha(Image.fromarray(alpha_resized, mode="L"))
        return out

    trimap = build_trimap_from_alpha(alpha_resized, erode_px=erode_px, dilate_px=dilate_px)
    has_fg = bool(np.any(trimap == 255))
    has_bg = bool(np.any(trimap == 0))
    has_unk = bool(np.any(trimap == 128))

    if not has_fg:
        out = rgb.copy()
        out.putalpha(Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L"))
        return out

    if not has_bg or not has_unk:
        out = rgb.copy()
        out.putalpha(Image.fromarray(alpha_resized, mode="L"))
        return out

    rgb_f64 = np.asarray(rgb, dtype=np.float64) / 255.0
    final_alpha: UInt8Array | None = None

    try:
        from pymatting import estimate_alpha_cf

        trimap_f64 = trimap.astype(np.float64) / 255.0
        alpha_cf = np.clip(estimate_alpha_cf(rgb_f64, trimap_f64), 0.0, 1.0)
        alpha_cf = np.where(trimap == 255, 1.0, np.where(trimap == 0, 0.0, alpha_cf))
        final_alpha = np.round(alpha_cf * 255.0).astype(np.uint8)
    except Exception:
        final_alpha = None

    if final_alpha is None:
        final_alpha = _local_color_matting_fallback(
            rgb_f=rgb_f64.astype(np.float32),
            alpha_prior_f=(alpha_resized.astype(np.float32) / 255.0),
            trimap=trimap,
        )

    out = rgb.copy()
    out.putalpha(Image.fromarray(final_alpha, mode="L"))
    return out


CUTOUT_REFINERS: dict[str, Callable[..., Image.Image]] = {
    "trimap_matting": refine_alpha_from_3d_mask,
    "alpha_3d_strict": refine_alpha_from_3d_mask,
    "solid_bg_matting": refine_alpha_from_3d_mask,
}
