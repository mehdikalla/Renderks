"""src/schemas/contracts.py — Contrats d'interface (DTOs) entre les modules du pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.config import CutoutModeType, PassType
from src.schemas.kinematics import QuatXYZW, Vec3
from src.schemas.scene import FramingPreset


class HeuristicIssue(BaseModel):
    """Alerte ou correction produite par une regle heuristique deterministe."""

    model_config = ConfigDict(extra="forbid")

    rule_name: str
    severity: Literal["info", "warning", "corrected", "error"]
    message: str
    affected_nodes: list[str] = Field(default_factory=list)


class HeuristicReport(BaseModel):
    """Rapport agrege des heuristiques appliquees a un graphe pose."""

    model_config = ConfigDict(extra="forbid")

    passed: bool = True
    issues: list[HeuristicIssue] = Field(default_factory=list)


class SolveReport(BaseModel):
    """Resultat d'execution d'un solveur de cinematique inverse."""

    model_config = ConfigDict(extra="forbid")

    solver_name: str
    converged: bool
    iterations: int = Field(ge=0)
    max_position_error_m: float = Field(ge=0.0)
    effector_errors: dict[str, float] = Field(default_factory=dict)
    joint_rotations_xyzw: dict[str, QuatXYZW] = Field(default_factory=dict)


class KinematicCommand(BaseModel):
    """Commande cinematique unitaire produite par la UI ou l'IntentCompiler."""

    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "set_ik_target",
        "set_look_at",
        "set_fk_rotation",
        "apply_pose_preset",
        "set_framing",
        "attach_socket",
        "set_expression",
    ]
    instance_id: str = Field(min_length=1)
    node_id: str | None = None
    socket_id: str | None = None
    target_position: Vec3 | None = None
    target_rotation_xyzw: QuatXYZW | None = None
    pole_vector: Vec3 | None = None
    preset_name: str | None = None
    framing_preset: FramingPreset | None = None
    expression_tag: str | None = None


class KinematicCommandBatch(BaseModel):
    """Lot de commandes cinematiques validees avant application au noyau 3D."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["ui", "rule_compiler", "llm_compiler", "cli"]
    raw_prompt: str | None = None
    commands: list[KinematicCommand] = Field(default_factory=list)


class RenderPassMeta(BaseModel):
    """Metadonnees d'un lot de passes geometriques produites par le moteur 3D."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    width: int = Field(ge=64)
    height: int = Field(ge=64)
    passes_present: list[PassType] = Field(default_factory=list)
    segmentation_palette: dict[str, tuple[int, int, int]] = Field(default_factory=dict)


class LoraEntry(BaseModel):
    """Entree LoRA additionnelle (style ou identite personnage) pour le rendu SDXL."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    weight: float = Field(default=0.75, ge=0.0, le=2.0)
    adapter_name: str = Field(default="lora", min_length=1)


class RenderRequest(BaseModel):
    """Requete immuable transmise au backend artistique IA."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    positive_prompt: str
    negative_prompt: str
    steps: int = Field(ge=1)
    guidance_scale: float = Field(ge=0.0)
    seed: int = Field(ge=0)
    width: int = Field(ge=64)
    height: int = Field(ge=64)
    controlnet_weights: dict[str, float] = Field(default_factory=dict)
    style_ref_paths: list[str] = Field(default_factory=list)
    identity_ref_paths: list[str] = Field(default_factory=list)
    ip_adapter_style_weight: float = Field(default=0.65, ge=0.0, le=2.0)
    ip_adapter_identity_weight: float = Field(default=0.75, ge=0.0, le=2.0)
    pass_paths: dict[PassType, str] = Field(default_factory=dict)
    lora_path: str | None = None
    lora_weight: float = Field(default=0.75, ge=0.0, le=2.0)
    extra_loras: list[LoraEntry] = Field(default_factory=list)
    cutout_mode: CutoutModeType = "trimap_matting"
    trimap_erode_px: int = Field(default=4, ge=0)
    trimap_dilate_px: int = Field(default=12, ge=0)
    regional_prompts: dict[str, str] = Field(default_factory=dict)
    segmentation_palette: dict[str, tuple[int, int, int]] = Field(default_factory=dict)


class ConceptRequest(BaseModel):
    """Requete de generation du panel de variations de style pour une entite."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    positive_prompt: str
    negative_prompt: str
    num_variations: int = Field(default=4, ge=1, le=12)
    base_seed: int = Field(default=42, ge=0)
    steps: int = Field(default=28, ge=1)
    guidance_scale: float = Field(default=6.5, ge=0.0)
    width: int = Field(default=1024, ge=64)
    height: int = Field(default=1024, ge=64)
    style_ref_paths: list[str] = Field(default_factory=list)
    input_ref_paths: list[str] = Field(default_factory=list)
    ip_adapter_style_weight: float = Field(default=0.65, ge=0.0, le=2.0)
    lora_path: str | None = None
    lora_weight: float = Field(default=0.75, ge=0.0, le=2.0)
    pass_paths: dict[PassType, str] = Field(default_factory=dict)
    controlnet_weights: dict[str, float] = Field(default_factory=dict)
    cutout_mode: CutoutModeType = "trimap_matting"
    trimap_erode_px: int = Field(default=4, ge=0)
    trimap_dilate_px: int = Field(default=12, ge=0)


class ConceptCandidate(BaseModel):
    """Candidate 2D generee dans le panel de concept d'une entite."""

    model_config = ConfigDict(extra="forbid")

    variation_id: str
    image_path: str
    seed: int
    backend_name: str


class RenderResultMeta(BaseModel):
    """Metadonnees d'une image 2D rendue par le pipeline IA."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    backend_name: str
    used_seed: int
    output_rgba_path: str
    duration_sec: float = Field(ge=0.0)
    vram_peak_mb: float | None = None


class ExportedAssetEntry(BaseModel):
    """Entree individuelle dans le manifeste d'export Ren'Py."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    scene_hash: str
    style_hash: str
    image_tag: str
    sprite_rel_path: str
    used_seed: int


class ExportManifest(BaseModel):
    """Manifeste complet des assets exportes vers Ren'Py."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    project_id: str
    exported_rpy_files: list[str] = Field(default_factory=list)
    assets: list[ExportedAssetEntry] = Field(default_factory=list)
