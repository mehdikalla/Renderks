"""src/renderer/base.py — Contrats et conteneurs de passes de rendu 3D alignees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import trimesh
from numpy.typing import NDArray
from PIL import Image

from src.core3d.graph.dag import KinematicGraph
from src.schemas.config import PassType
from src.schemas.contracts import RenderPassMeta
from src.schemas.scene import CameraSpec
from src.utils.io_utils import ensure_dir, write_json_atomic

UInt8Array = NDArray[np.uint8]
UInt16Array = NDArray[np.uint16]


@dataclass(frozen=True)
class RenderMeshEntry:
    """Maillage monde individuel associe a sa cle unique et son etiquette semantique."""

    key: str
    semantic_tag: str
    mesh: trimesh.Trimesh


@dataclass(frozen=True)
class PosedSceneSnapshot:
    """Instantanee geometrique deterministe transmis par core3d au moteur de rendu."""

    scene_id: str
    meshes: list[RenderMeshEntry]
    graphs: dict[str, KinematicGraph]
    camera: CameraSpec


@dataclass(frozen=True)
class RenderPassBundle:
    """Lot immuable de passes geometriques alignees au pixel pres."""

    meta: RenderPassMeta
    depth_u16: UInt16Array | None = None
    normal_rgb: UInt8Array | None = None
    segmentation_rgb: UInt8Array | None = None
    alpha_u8: UInt8Array | None = None
    openpose_rgb: UInt8Array | None = None
    crease_u8: UInt8Array | None = None

    def save_to_dir(self, output_dir: Path) -> dict[PassType, Path]:
        """Sauvegarde toutes les passes disponibles en PNG sans perte + pass_meta.json."""
        ensure_dir(output_dir)
        saved: dict[PassType, Path] = {}

        if self.depth_u16 is not None:
            p = output_dir / "depth.png"
            cv2.imwrite(str(p), self.depth_u16)
            saved["depth"] = p

        if self.normal_rgb is not None:
            p = output_dir / "normal.png"
            Image.fromarray(self.normal_rgb, mode="RGB").save(p)
            saved["normal"] = p

        if self.segmentation_rgb is not None:
            p = output_dir / "segmentation.png"
            Image.fromarray(self.segmentation_rgb, mode="RGB").save(p)
            saved["segmentation"] = p

        if self.alpha_u8 is not None:
            p = output_dir / "alpha.png"
            Image.fromarray(self.alpha_u8, mode="L").save(p)
            saved["alpha"] = p

        if self.openpose_rgb is not None:
            p = output_dir / "openpose.png"
            Image.fromarray(self.openpose_rgb, mode="RGB").save(p)
            saved["openpose"] = p

        if self.crease_u8 is not None:
            p = output_dir / "crease.png"
            Image.fromarray(self.crease_u8, mode="L").save(p)
            saved["crease"] = p

        write_json_atomic(output_dir / "pass_meta.json", self.meta.model_dump(mode="json"))
        return saved


class BasePassRenderer(Protocol):
    """Protocole de moteur de rendu offscreen des passes de conditionnement."""

    name: str

    def render(
        self,
        snapshot: PosedSceneSnapshot,
        passes: Sequence[PassType] | None = None,
    ) -> RenderPassBundle: ...

    def release(self) -> None: ...
