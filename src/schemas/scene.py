"""src/schemas/scene.py — Schemas d'etat leger d'une scene 3D et d'export Ren'Py."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.schemas.config import CutoutModeType
from src.schemas.kinematics import QuatXYZW, Vec3
from src.schemas.project import validate_slug

FramingPreset = Literal["custom", "closeup", "bust", "waist", "full_body", "three_quarter"]


class EffectorTarget(BaseModel):
    """Cible cinématique inverse ou de regard pour un noeud du rig."""

    model_config = ConfigDict(extra="forbid")

    effector_node: str = Field(min_length=1)
    kind: Literal["pose", "position", "look_at"] = "position"
    target_position: Vec3
    target_rotation_xyzw: QuatXYZW | None = None
    pole_vector: Vec3 | None = None
    weight: float = Field(default=1.0, gt=0.0)


class SocketAttachment(BaseModel):
    """Attachement d'une instance d'entite dans un socket d'une autre instance."""

    model_config = ConfigDict(extra="forbid")

    parent_instance_id: str = Field(min_length=1)
    socket_id: str = Field(min_length=1)


class SceneEntityInstance(BaseModel):
    """Instance d'une entite du projet positionnee et posee dans une scene."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str = Field(min_length=1)
    entity_id: str
    world_root_translation: Vec3 = (0.0, 0.0, 0.0)
    world_root_rotation_xyzw: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
    expression_tag: str = "neutral"
    fk_overrides: dict[str, QuatXYZW] = Field(default_factory=dict)
    ik_targets: list[EffectorTarget] = Field(default_factory=list)
    attachment: SocketAttachment | None = None

    @field_validator("entity_id")
    @classmethod
    def _validate_entity_id(cls, value: str) -> str:
        return validate_slug(value, "entity_id")


class CameraSpec(BaseModel):
    """Parametres deterministes de la camera pin-hole et resolution des passes."""

    model_config = ConfigDict(extra="forbid")

    framing_preset: FramingPreset = "bust"
    target_instance_id: str | None = None
    position: Vec3 = (0.0, 1.44, 1.85)
    look_at: Vec3 = (0.0, 1.40, 0.0)
    fov_y_deg: float = Field(default=35.0, gt=1.0, lt=179.0)
    near: float = Field(default=0.1, gt=0.0)
    far: float = Field(default=20.0, gt=0.0)
    resolution: tuple[int, int] = (1024, 1024)

    @field_validator("resolution")
    @classmethod
    def _validate_resolution(cls, res: tuple[int, int]) -> tuple[int, int]:
        if res[0] < 64 or res[1] < 64:
            raise ValueError(f"Resolution de camera invalide (< 64 px) : {res}.")
        return res

    @model_validator(mode="after")
    def _validate_clip_planes(self) -> CameraSpec:
        if self.far <= self.near:
            raise ValueError(
                f"Le plan far ({self.far}) doit etre strictement superieur a near ({self.near})."
            )
        return self


class RenderOverrides(BaseModel):
    """Surcharges artistiques et ControlNet specifiques a la scene."""

    model_config = ConfigDict(extra="forbid")

    scene_prompt_delta: str = ""
    controlnet_weights: dict[str, float] = Field(
        default_factory=lambda: {"depth": 0.75, "normal": 0.55, "openpose": 0.60}
    )
    cutout_mode: CutoutModeType = "trimap_matting"


class RenpyExportMeta(BaseModel):
    """Metadonnees d'exportation vers l'arborescence Ren'Py."""

    model_config = ConfigDict(extra="forbid")

    asset_role: Literal["character_sprite", "prop_sprite", "background"] = "character_sprite"
    image_tag: str = Field(min_length=1)
    anchor_alignment: Literal["bottom_center", "center"] = "bottom_center"


class SceneStateSchema(BaseModel):
    """Etat complet et leger d'une scene (source de verite JSON pour le re-rendu)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    scene_id: str
    project_id: str
    scene_hash: str = ""
    last_rendered_style_hash: str | None = None
    render_seed: int = Field(default=1337, ge=0)
    entities: list[SceneEntityInstance] = Field(default_factory=list)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    render_overrides: RenderOverrides = Field(default_factory=RenderOverrides)
    renpy_export: RenpyExportMeta

    @field_validator("scene_id")
    @classmethod
    def _validate_scene_id(cls, value: str) -> str:
        return validate_slug(value, "scene_id")

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str) -> str:
        return validate_slug(value, "project_id")

    @model_validator(mode="after")
    def _validate_unique_instances(self) -> SceneStateSchema:
        seen: set[str] = set()
        for inst in self.entities:
            if inst.instance_id in seen:
                raise ValueError(
                    f"Identifiant d'instance duplique dans la scene : '{inst.instance_id}'."
                )
            seen.add(inst.instance_id)
        for inst in self.entities:
            if inst.attachment is not None and inst.attachment.parent_instance_id not in seen:
                raise ValueError(
                    f"L'instance '{inst.instance_id}' reference un parent inexistant "
                    f"'{inst.attachment.parent_instance_id}'."
                )
        return self
