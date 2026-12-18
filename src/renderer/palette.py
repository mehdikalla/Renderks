"""src/renderer/palette.py — Assignation deterministe de couleurs Color ID sans collision."""

from __future__ import annotations

from collections.abc import Sequence

RGBColor = tuple[int, int, int]


def assign_palette(keys: Sequence[str]) -> dict[str, RGBColor]:
    """Assigne a chaque cle semantique une couleur RGB unique non nulle (fond = 0,0,0)."""
    palette: dict[str, RGBColor] = {}
    used: set[RGBColor] = {(0, 0, 0)}

    for idx, key in enumerate(keys, start=1):
        # Dispersion deterministe sur l'espace RGB avec pas premiers pour haut contraste
        step = idx
        while True:
            r = (step * 97 + 41) % 230 + 20
            g = (step * 173 + 83) % 230 + 20
            b = (step * 211 + 137) % 230 + 20
            candidate = (r, g, b)
            if candidate not in used:
                used.add(candidate)
                palette[key] = candidate
                break
            step += 1

    return palette
