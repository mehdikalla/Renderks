"""src/ui/__init__.py — Interface 3D interactive decouplee (Viser + Studio)."""

from src.ui.controller import (
    EffectorState,
    PhysicsSandboxController,
    ViewportSnapshot,
    semantic_color_for_tag,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from src.ui.preview_utils import (
    compose_concept_panel_grid,
    compose_passes_contact_sheet,
    composite_rgba_on_checkerboard,
    make_checkerboard,
    make_placeholder_image,
)
from src.ui.viser_app import ViserPhysicsApp
from src.ui.workspace_bridge import WorkspaceBridge

__all__ = [
    "EffectorState",
    "PhysicsSandboxController",
    "ViewportSnapshot",
    "ViserPhysicsApp",
    "WorkspaceBridge",
    "composite_rgba_on_checkerboard",
    "compose_concept_panel_grid",
    "compose_passes_contact_sheet",
    "make_checkerboard",
    "make_placeholder_image",
    "semantic_color_for_tag",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
