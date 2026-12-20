"""src/api/schemas.py — Contrats DTO REST et WebSocket pour le studio web Renderks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas import (
    AIBackendType,
    ConceptCandidate,
    CutoutModeType,
    EntityCategory,
    EntitySchema,
    ExportManifest,
    FramingPreset,
    HeuristicIssue,
    KinematicCommandBatch,
    LLMProviderType,
    MorphologicalParams,
    PassType,
    RenderResultMeta,
)

FileNodeKind = Literal[
    "project",
    "folder",
    "project_config",
    "entity",
    "concept_image",
    "canonical_ref",
    "scene",
    "export_sprite",
    "rpy_script",
    "file",
]


class ProjectSummary(BaseModel):
    """Resume synthetique d'un projet pour le menu et la barre superieure."""

    model_config = ConfigDict(extra="forbid")

    project_id: str
    name: str
    style_version: int
    style_hash: str
    entity_count: int
    validated_entity_count: int
    scene_count: int
    dirty_scene_ids: list[str] = Field(default_factory=list)
    active: bool = False


class CreateProjectRequest(BaseModel):
    """Requete de creation d'un nouveau projet."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(min_length=1)
    name: str = ""
    positive_prompt: str | None = None
    negative_prompt: str | None = None
    overwrite: bool = False


class UpdateStyleRequest(BaseModel):
    """Mise a jour partielle du style global du projet actif."""

    model_config = ConfigDict(extra="forbid")

    positive_prompt: str | None = None
    negative_prompt: str | None = None
    ip_adapter_style_weight: float | None = Field(default=None, ge=0.0, le=2.0)
    lora_path: str | None = None
    lora_weight: float | None = Field(default=None, ge=0.0, le=2.0)
    default_ai_backend: AIBackendType | None = None
    default_steps: int | None = Field(default=None, ge=1)
    default_cfg: float | None = Field(default=None, ge=0.0)
    default_sampler: str | None = None


class FileTreeNode(BaseModel):
    """Noeud de l'arborescence fichiers exposee dans le panneau gauche du studio."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    kind: FileNodeKind
    rel_path: str | None = None
    project_id: str
    entity_id: str | None = None
    scene_id: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    children: list[FileTreeNode] = Field(default_factory=list)


class CreateEntityConceptRequest(BaseModel):
    """Requete de creation d'une entite et generation de son panel de concepts."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(min_length=1)
    display_name: str = ""
    category: EntityCategory = "character"
    template_id: str | None = None
    prompt: str = ""
    num_variations: int = Field(default=4, ge=1, le=8)
    ai_backend: AIBackendType | None = None
    fast_dev_run: bool | None = None


class ValidateConceptRequest(BaseModel):
    """Validation d'une variation de concept comme reference canonique."""

    model_config = ConfigDict(extra="forbid")

    variation_id: str = Field(min_length=1)


class UpdateEntityLoraRequest(BaseModel):
    """Mise a jour du LoRA d'identite associe a une entite."""

    model_config = ConfigDict(extra="forbid")

    identity_lora_path: str | None = None
    identity_lora_weight: float = Field(default=0.80, ge=0.0, le=2.0)


class ConceptGenerationResponse(BaseModel):
    """Reponse apres generation du panel de variations de style d'une entite."""

    model_config = ConfigDict(extra="forbid")

    entity: EntitySchema
    candidates: list[ConceptCandidate]
    grid_data_url: str


class ValidateConceptResponse(BaseModel):
    """Reponse apres validation d'une entite et extraction du face crop."""

    model_config = ConfigDict(extra="forbid")

    entity: EntitySchema
    face_preview_data_url: str | None = None


class SaveSceneRequest(BaseModel):
    """Requete de sauvegarde de l'etat courant du viewport comme scene JSON."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(min_length=1)
    image_tag: str = ""
    framing: FramingPreset = "bust"
    prompt_delta: str = ""
    cutout_mode: CutoutModeType = "trimap_matting"
    render_seed: int | None = None


class RenderSceneRequest(BaseModel):
    """Requete de rendu 2D + detourage + export Ren'Py de la scene courante."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(min_length=1)
    image_tag: str = ""
    framing: FramingPreset = "bust"
    prompt_delta: str = ""
    ai_backend: AIBackendType | None = None
    cutout_mode: CutoutModeType | None = None
    fast_dev_run: bool | None = None


class RenderSceneResponse(BaseModel):
    """Resultat complet d'un rendu + export Ren'Py avec apercu RGBA sur damier."""

    model_config = ConfigDict(extra="forbid")

    render_result: RenderResultMeta
    manifest: ExportManifest
    preview_data_url: str
    rpy_text: str


class BatchRerenderRequest(BaseModel):
    """Options d'execution d'un re-rendu batch des scenes obsoletes."""

    model_config = ConfigDict(extra="forbid")

    ai_backend: AIBackendType | None = None
    cutout_mode: CutoutModeType | None = None
    fast_dev_run: bool | None = None
    force_all: bool = False


class PassesPreviewRequest(BaseModel):
    """Requete de rendu temps reel des passes geometriques ModernGL."""

    model_config = ConfigDict(extra="forbid")

    framing: FramingPreset | None = None
    resolution: tuple[int, int] = (256, 256)


class PassesPreviewResponse(BaseModel):
    """Planche contact 6 passes ModernGL encodee en data URL."""

    model_config = ConfigDict(extra="forbid")

    width: int
    height: int
    passes_present: list[PassType]
    segmentation_palette: dict[str, tuple[int, int, int]]
    sheet_data_url: str


class ViewportMeshDTO(BaseModel):
    """Maillage triangulaire serialise a plat pour Three.js BufferGeometry."""

    model_config = ConfigDict(extra="forbid")

    name: str
    vertices: list[float]
    faces: list[int]
    color: tuple[int, int, int]


class ViewportEffectorDTO(BaseModel):
    """Etat d'un effecteur IK ou de regard dans le viewport."""

    model_config = ConfigDict(extra="forbid")

    key: str
    node_id: str
    kind: Literal["position", "look_at"]
    enabled: bool
    target_position: tuple[float, float, float]


class ViewportSocketDTO(BaseModel):
    """Repere 3D d'un socket d'attachement dans le monde."""

    model_config = ConfigDict(extra="forbid")

    socket_id: str
    position: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]


class ViewportCameraDTO(BaseModel):
    """Parametres de la camera pin-hole Ren'Py."""

    model_config = ConfigDict(extra="forbid")

    framing_preset: FramingPreset
    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov_y_deg: float
    near: float
    far: float
    aspect: float


class ViewportStateDTO(BaseModel):
    """Etat complet du viewport 3D synchronise entre noyau Python et Three.js."""

    model_config = ConfigDict(extra="forbid")

    template_id: str
    morphology: MorphologicalParams
    solver_name: str
    grounding_enabled: bool
    balance_enabled: bool
    balance_mode: str
    collision_enabled: bool
    attach_prop_enabled: bool
    active_project_id: str | None
    active_entity_id: str | None
    active_scene_id: str | None
    active_framing: FramingPreset
    meshes: list[ViewportMeshDTO]
    skeleton_segments: list[float]
    com_world: tuple[float, float, float]
    com_floor: tuple[float, float, float]
    is_balanced: bool
    support_segments: list[float]
    sockets: list[ViewportSocketDTO]
    effectors: list[ViewportEffectorDTO]
    movable_nodes: list[str]
    camera: ViewportCameraDTO
    diagnostic_markdown: str
    issues: list[HeuristicIssue]
    can_undo: bool
    can_redo: bool


class ViewportActionRequest(BaseModel):
    """Action interactive envoyee au controleur 3D via REST ou WebSocket."""

    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """Message dans l'historique du chat d'intention 3D."""

    model_config = ConfigDict(extra="forbid")

    id: str
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: str
    commands_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    preview_data_url: str | None = None


class ChatPromptRequest(BaseModel):
    """Instruction utilisateur envoyee au compilateur d'intention depuis le chat."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    fallback_to_rule: bool = True


class ChatPromptResponse(BaseModel):
    """Reponse du chat apres compilation deterministe et mise a jour 3D."""

    model_config = ConfigDict(extra="forbid")

    user_message: ChatMessage
    assistant_message: ChatMessage
    batch: KinematicCommandBatch
    warnings: list[str]
    active_framing: FramingPreset
    viewport_state: ViewportStateDTO


class TestLLMRequest(BaseModel):
    """Parametres optionnels pour tester la connexion API LLM depuis l'UI."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProviderType | None = None
    model: str | None = None
    base_url: str | None = None
