"""src/schemas/entity.py — Schemas d'entite (personnage, objet, decor) et morphologie."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.project import validate_slug

EntityCategory = Literal["character", "prop", "decor"]
EntityStatus = Literal["draft", "validated"]


class MorphologicalParams(BaseModel):
    """Parametres morphologiques et presets de silhouette du proxy 3D."""

    model_config = ConfigDict(extra="forbid")

    height_m: float = Field(default=1.68, gt=0.05, le=20.0)
    head_to_body_ratio: float = Field(default=6.8, ge=2.0, le=12.0)
    shoulder_width_ratio: float = Field(default=0.23, gt=0.05, le=0.6)
    hip_width_ratio: float = Field(default=0.20, gt=0.05, le=0.6)
    hair_volume_preset: str = "short_layered"
    outfit_silhouette_preset: str = "none"


class EntityConceptSpec(BaseModel):
    """Donnees de concept fournies par l'utilisateur lors de la creation d'entite."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = ""
    input_ref_images: list[str] = Field(default_factory=list)
    selected_variation_id: str | None = None
    concept_seed: int = Field(default=42, ge=0)


class CanonicalRefsSpec(BaseModel):
    """References 2D canoniques validees pour le conditionnement identitaire IA."""

    model_config = ConfigDict(extra="forbid")

    primary_image: str | None = None
    face_crop_image: str | None = None
    ip_adapter_identity_weight: float = Field(default=0.75, ge=0.0, le=2.0)
    identity_lora_path: str | None = None
    identity_lora_weight: float = Field(default=0.80, ge=0.0, le=2.0)


class EntityRigSpec(BaseModel):
    """Reference vers l'archetype de rig et les parametres morphologiques de l'entite."""

    model_config = ConfigDict(extra="forbid")

    template_id: str = "humanoid_anime"
    graph_path: str = "rig/graph.json"
    morphology: MorphologicalParams = Field(default_factory=MorphologicalParams)


class RenpyEntityMeta(BaseModel):
    """Metadonnees specifiques a la generation des scripts .rpy pour cette entite."""

    model_config = ConfigDict(extra="forbid")

    character_var: str | None = None
    name_color: str = "#ffffff"


class EntitySchema(BaseModel):
    """Definition complete d'une entite enregistree dans le registre du projet."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    entity_id: str
    display_name: str = Field(min_length=1)
    category: EntityCategory = "character"
    status: EntityStatus = "draft"
    entity_hash: str = ""
    concept: EntityConceptSpec = Field(default_factory=EntityConceptSpec)
    canonical_refs: CanonicalRefsSpec = Field(default_factory=CanonicalRefsSpec)
    rig_spec: EntityRigSpec = Field(default_factory=EntityRigSpec)
    semantic_part_prompts: dict[str, str] = Field(default_factory=dict)
    renpy_meta: RenpyEntityMeta = Field(default_factory=RenpyEntityMeta)

    @field_validator("entity_id")
    @classmethod
    def _validate_entity_id(cls, value: str) -> str:
        return validate_slug(value, "entity_id")
