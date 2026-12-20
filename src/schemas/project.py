"""src/schemas/project.py — Schemas de projet et de style global Ren'Py."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def validate_slug(value: str, field_name: str = "identifiant") -> str:
    """Valide qu'une chaine respecte le format slug (minuscules, chiffres, - et _)."""
    if not SLUG_PATTERN.match(value):
        raise ValueError(
            f"Le champ '{field_name}' ('{value}') doit correspondre au motif ^[a-z0-9][a-z0-9_-]*$."
        )
    return value


class RenpyTargetConfig(BaseModel):
    """Parametres d'export cibles pour le projet Ren'Py."""

    model_config = ConfigDict(extra="forbid")

    canvas_width: int = Field(default=1920, ge=64)
    canvas_height: int = Field(default=1080, ge=64)
    image_format: Literal["webp", "png"] = "webp"
    pixels_per_meter: float = Field(default=520.0, gt=0.0)
    output_dir: str = "exports/renpy"


class GlobalStyleSchema(BaseModel):
    """Style artistique global partage par toutes les entites et scenes du projet."""

    model_config = ConfigDict(extra="forbid")

    style_version: int = Field(default=1, ge=1)
    style_hash: str = ""
    positive_prompt: str = (
        "clean anime cel shading, crisp dark ink lineart, soft studio lighting"
    )
    negative_prompt: str = (
        "3d render, photorealistic, blurry, deformed hands, watermark, lowres"
    )
    style_ref_images: list[str] = Field(default_factory=list)
    ip_adapter_style_weight: float = Field(default=0.65, ge=0.0, le=2.0)
    lora_path: str | None = None
    lora_weight: float = Field(default=0.75, ge=0.0, le=2.0)
    default_ai_backend: Literal["diffusers_sdxl", "gemini_image", "mock"] = "diffusers_sdxl"
    default_steps: int = Field(default=28, ge=1)
    default_cfg: float = Field(default=6.5, ge=0.0)
    default_sampler: str = "dpmpp_2m_sde"


class ProjectSchema(BaseModel):
    """Definition complete d'un projet Renderks (sauvegarde dans project.yaml)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    project_id: str
    name: str = Field(min_length=1)
    renpy_target: RenpyTargetConfig = Field(default_factory=RenpyTargetConfig)
    global_style: GlobalStyleSchema = Field(default_factory=GlobalStyleSchema)
    entity_ids: list[str] = Field(default_factory=list)

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str) -> str:
        return validate_slug(value, "project_id")

    @field_validator("entity_ids")
    @classmethod
    def _validate_entity_ids(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        for item in values:
            validate_slug(item, "entity_ids")
            if item in seen:
                raise ValueError(f"Doublon detecte dans entity_ids : '{item}'.")
            seen.add(item)
        return values
