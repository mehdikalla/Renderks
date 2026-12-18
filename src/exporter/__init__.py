"""src/exporter/__init__.py — Exportation d'assets et scripts .rpy vers Ren'Py."""

from src.exporter.anchor_aligner import align_sprite_to_renpy_canvas
from src.exporter.base import BaseExporter
from src.exporter.renpy_exporter import RenPyExporter

EXPORTERS: dict[str, type[BaseExporter]] = {
    "renpy": RenPyExporter,
}

__all__ = [
    "BaseExporter",
    "EXPORTERS",
    "RenPyExporter",
    "align_sprite_to_renpy_canvas",
]
