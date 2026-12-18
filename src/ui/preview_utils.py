"""src/ui/preview_utils.py — Composition de planches et apercus RGBA pour Viser."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.renderer.base import RenderPassBundle

UInt8Array = NDArray[np.uint8]


def make_checkerboard(width: int, height: int, cell_px: int = 12) -> UInt8Array:
    """Genere un damier RGB gris clair/moyen pour visualiser la transparence."""
    ys = np.arange(height, dtype=np.int32)[:, None] // max(1, cell_px)
    xs = np.arange(width, dtype=np.int32)[None, :] // max(1, cell_px)
    even = ((xs + ys) % 2) == 0
    board = np.empty((height, width, 3), dtype=np.uint8)
    board[even] = (210, 210, 210)
    board[~even] = (165, 165, 165)
    return board


def composite_rgba_on_checkerboard(
    rgba: Image.Image,
    max_size: int = 384,
    cell_px: int = 12,
) -> UInt8Array:
    """Redimensionne une image RGBA et la compose sur damier de transparence."""
    img = rgba.convert("RGBA")
    w, h = img.size
    if max(w, h) > max_size:
        scale = float(max_size) / float(max(w, h))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    arr = np.asarray(img, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = (arr[:, :, 3:4] / 255.0)
    board = make_checkerboard(img.width, img.height, cell_px=cell_px).astype(np.float32)
    out = np.clip(rgb * alpha + board * (1.0 - alpha), 0.0, 255.0)
    return out.astype(np.uint8)


def make_placeholder_image(
    label: str,
    width: int = 384,
    height: int = 140,
) -> UInt8Array:
    """Construit une banniere ardoise avec libelle centre pour etat initial Viser."""
    canvas = np.full((height, width, 3), (38, 44, 56), dtype=np.uint8)
    cv2.rectangle(canvas, (2, 2), (width - 3, height - 3), (75, 88, 108), thickness=1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = max(8, (width - tw) // 2)
    ty = max(th + 8, (height + th) // 2)
    cv2.putText(canvas, label, (tx, ty), font, scale, (215, 222, 234), thickness, cv2.LINE_AA)
    return canvas


def _draw_tile_label(tile: UInt8Array, label: str) -> UInt8Array:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 148), 22), (18, 22, 28), thickness=-1)
    cv2.putText(
        out,
        label,
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 244, 250),
        1,
        cv2.LINE_AA,
    )
    return out


def compose_passes_contact_sheet(
    bundle: RenderPassBundle,
    tile_size: int = 192,
) -> UInt8Array:
    """Assemble les 6 passes 3D en une planche RGB 2x3 annotee."""
    specs: list[tuple[str, UInt8Array | None, int]] = []

    depth_rgb: UInt8Array | None = None
    if bundle.depth_u16 is not None:
        d8 = (bundle.depth_u16.astype(np.uint32) // 256).astype(np.uint8)
        depth_rgb = np.stack([d8, d8, d8], axis=-1)
    specs.append(("DEPTH", depth_rgb, cv2.INTER_AREA))
    specs.append(("NORMAL", bundle.normal_rgb, cv2.INTER_AREA))
    specs.append(("SEGMENTATION", bundle.segmentation_rgb, cv2.INTER_NEAREST))

    alpha_rgb = (
        np.stack([bundle.alpha_u8, bundle.alpha_u8, bundle.alpha_u8], axis=-1)
        if bundle.alpha_u8 is not None
        else None
    )
    crease_rgb = (
        np.stack([bundle.crease_u8, bundle.crease_u8, bundle.crease_u8], axis=-1)
        if bundle.crease_u8 is not None
        else None
    )
    specs.append(("ALPHA", alpha_rgb, cv2.INTER_AREA))
    specs.append(("OPENPOSE", bundle.openpose_rgb, cv2.INTER_AREA))
    specs.append(("CREASE", crease_rgb, cv2.INTER_AREA))

    sheet = np.zeros((2 * tile_size, 3 * tile_size, 3), dtype=np.uint8)
    for idx, (label, img_arr, interp) in enumerate(specs):
        row = idx // 3
        col = idx % 3
        if img_arr is None:
            tile = make_placeholder_image(f"{label} (N/A)", width=tile_size, height=tile_size)
        else:
            resized = cv2.resize(img_arr, (tile_size, tile_size), interpolation=interp)
            tile = _draw_tile_label(np.asarray(resized, dtype=np.uint8), label)
        y0, y1 = row * tile_size, (row + 1) * tile_size
        x0, x1 = col * tile_size, (col + 1) * tile_size
        sheet[y0:y1, x0:x1] = tile
        cv2.rectangle(sheet, (x0, y0), (x1 - 1, y1 - 1), (60, 68, 82), thickness=1)

    return sheet


def compose_concept_panel_grid(
    items: Sequence[tuple[str, Path]],
    tile_size: int = 200,
) -> UInt8Array:
    """Assemble les variations de concept RGBA sur damier en grille 2 colonnes."""
    if not items:
        return make_placeholder_image("Aucun concept genere", width=2 * tile_size, height=tile_size)

    cols = 2
    rows = max(1, math.ceil(len(items) / cols))
    grid = np.full((rows * tile_size, cols * tile_size, 3), (32, 36, 44), dtype=np.uint8)

    for idx, (var_id, img_path) in enumerate(items):
        row = idx // cols
        col = idx % cols
        if img_path.is_file():
            with Image.open(img_path) as raw:
                comp = composite_rgba_on_checkerboard(raw, max_size=tile_size, cell_px=10)
            tile = make_checkerboard(tile_size, tile_size, cell_px=10)
            th, tw = comp.shape[:2]
            oy = (tile_size - th) // 2
            ox = (tile_size - tw) // 2
            tile[oy : oy + th, ox : ox + tw] = comp
            tile = _draw_tile_label(tile, var_id)
        else:
            tile = make_placeholder_image(f"{var_id} absent", width=tile_size, height=tile_size)

        y0, y1 = row * tile_size, (row + 1) * tile_size
        x0, x1 = col * tile_size, (col + 1) * tile_size
        grid[y0:y1, x0:x1] = tile
        cv2.rectangle(grid, (x0, y0), (x1 - 1, y1 - 1), (70, 78, 92), thickness=1)

    return grid
