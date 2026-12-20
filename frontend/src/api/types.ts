export type FramingPreset =
  | "custom"
  | "closeup"
  | "bust"
  | "waist"
  | "full_body"
  | "three_quarter";

export type EntityCategory = "character" | "prop" | "decor";
export type AIBackendType = "diffusers_sdxl" | "gemini_image" | "mock";
export type SchedulerType = "euler_a" | "dpmpp_2m_karras";
export type CutoutModeType = "trimap_matting" | "alpha_3d_strict" | "solid_bg_matting";
export type IntentCompilerType = "rule" | "llm";
export type LLMProviderType = "openai" | "gemini";
export type IKSolverType = "dls" | "fabrik" | "ccd";
export type ImageFormatType = "webp" | "png";

export type FileNodeKind =
  | "project"
  | "folder"
  | "project_config"
  | "entity"
  | "concept_image"
  | "canonical_ref"
  | "scene"
  | "export_sprite"
  | "rpy_script"
  | "file";

export interface GlobalStyleSchema {
  style_version: number;
  style_hash: string;
  positive_prompt: string;
  negative_prompt: string;
  style_ref_images: string[];
  ip_adapter_style_weight: number;
  lora_path: string | null;
  lora_weight: number;
  default_ai_backend: AIBackendType;
  default_steps: number;
  default_cfg: number;
  default_sampler: string;
}

export interface RenpyTargetConfig {
  canvas_width: number;
  canvas_height: number;
  image_format: ImageFormatType;
  pixels_per_meter: number;
  output_dir: string;
}

export interface ProjectSchema {
  schema_version: string;
  project_id: string;
  name: string;
  renpy_target: RenpyTargetConfig;
  global_style: GlobalStyleSchema;
  entity_ids: string[];
}

export interface ProjectSummary {
  project_id: string;
  name: string;
  style_version: number;
  style_hash: string;
  entity_count: number;
  validated_entity_count: number;
  scene_count: number;
  dirty_scene_ids: string[];
  active: boolean;
}

export interface FileTreeNode {
  id: string;
  name: string;
  kind: FileNodeKind;
  rel_path: string | null;
  project_id: string;
  entity_id: string | null;
  scene_id: string | null;
  mime_type: string | null;
  size_bytes: number | null;
  meta: Record<string, unknown>;
  children: FileTreeNode[];
}

export interface MorphologicalParams {
  height_m: number;
  head_to_body_ratio: number;
  shoulder_width_ratio: number;
  hip_width_ratio: number;
  hair_volume_preset: string;
  outfit_silhouette_preset: string;
}

export interface EntitySchema {
  schema_version: string;
  entity_id: string;
  display_name: string;
  category: EntityCategory;
  status: "draft" | "validated";
  entity_hash: string;
  concept: {
    prompt: string;
    input_ref_images: string[];
    selected_variation_id: string | null;
    concept_seed: number;
  };
  canonical_refs: {
    primary_image: string | null;
    face_crop_image: string | null;
    ip_adapter_identity_weight: number;
    identity_lora_path?: string | null;
    identity_lora_weight?: number;
  };
  rig_spec: {
    template_id: string;
    graph_path: string;
    morphology: MorphologicalParams;
  };
  semantic_part_prompts: Record<string, string>;
  renpy_meta: {
    character_var: string | null;
    name_color: string;
  };
}

export interface ConceptCandidate {
  variation_id: string;
  image_path: string;
  seed: number;
  backend_name: string;
}

export interface ConceptGenerationResponse {
  entity: EntitySchema;
  candidates: ConceptCandidate[];
  grid_data_url: string;
}

export interface ValidateConceptResponse {
  entity: EntitySchema;
  face_preview_data_url: string | null;
}

export interface SceneStateSchema {
  schema_version: string;
  scene_id: string;
  project_id: string;
  scene_hash: string;
  last_rendered_style_hash: string | null;
  render_seed: number;
  camera: {
    framing_preset: FramingPreset;
    target_instance_id: string | null;
    position: [number, number, number];
    look_at: [number, number, number];
    fov_y_deg: number;
    near: number;
    far: number;
    resolution: [number, number];
  };
  render_overrides: {
    scene_prompt_delta: string;
    controlnet_weights: Record<string, number>;
    cutout_mode: CutoutModeType;
  };
  renpy_export: {
    asset_role: "character_sprite" | "prop_sprite" | "background";
    image_tag: string;
    anchor_alignment: "bottom_center" | "center";
  };
}

export interface PassesPreviewResponse {
  width: number;
  height: number;
  passes_present: string[];
  segmentation_palette: Record<string, [number, number, number]>;
  sheet_data_url: string;
}

export interface RenderSceneResponse {
  render_result: {
    scene_id: string;
    backend_name: string;
    used_seed: number;
    output_rgba_path: string;
    duration_sec: number;
    vram_peak_mb: number | null;
  };
  manifest: {
    schema_version: string;
    project_id: string;
    exported_rpy_files: string[];
    assets: Array<{
      scene_id: string;
      scene_hash: string;
      style_hash: string;
      image_tag: string;
      sprite_rel_path: string;
      used_seed: number;
    }>;
  };
  preview_data_url: string;
  rpy_text: string;
}

export interface BatchRerenderReport {
  project_id: string;
  style_version: number;
  rendered_scene_ids: string[];
  skipped_count: number;
  failed_scene_ids?: string[];
}

export interface HeuristicIssue {
  rule_name: string;
  severity: "info" | "warning" | "corrected" | "error";
  message: string;
  affected_nodes: string[];
}

export interface ViewportMeshDTO {
  name: string;
  vertices: number[];
  faces: number[];
  color: [number, number, number];
}

export interface ViewportEffectorDTO {
  key: string;
  node_id: string;
  kind: "position" | "look_at";
  enabled: boolean;
  target_position: [number, number, number];
}

export interface ViewportSocketDTO {
  socket_id: string;
  position: [number, number, number];
  rotation_xyzw: [number, number, number, number];
}

export interface ViewportCameraDTO {
  framing_preset: FramingPreset;
  position: [number, number, number];
  look_at: [number, number, number];
  fov_y_deg: number;
  near: number;
  far: number;
  aspect: number;
}

export interface ViewportStateDTO {
  template_id: string;
  morphology: MorphologicalParams;
  solver_name: string;
  grounding_enabled: boolean;
  balance_enabled: boolean;
  balance_mode: string;
  collision_enabled: boolean;
  attach_prop_enabled: boolean;
  active_project_id: string | null;
  active_entity_id: string | null;
  active_scene_id: string | null;
  active_framing: FramingPreset;
  meshes: ViewportMeshDTO[];
  skeleton_segments: number[];
  com_world: [number, number, number];
  com_floor: [number, number, number];
  is_balanced: boolean;
  support_segments: number[];
  sockets: ViewportSocketDTO[];
  effectors: ViewportEffectorDTO[];
  movable_nodes: string[];
  camera: ViewportCameraDTO;
  diagnostic_markdown: string;
  issues: HeuristicIssue[];
  can_undo: boolean;
  can_redo: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: string;
  commands_count: number;
  warnings: string[];
  preview_data_url: string | null;
}

export interface ChatPromptResponse {
  user_message: ChatMessage;
  assistant_message: ChatMessage;
  batch: {
    source: string;
    raw_prompt: string | null;
    commands: Array<{
      action: string;
      instance_id: string;
      node_id?: string | null;
      socket_id?: string | null;
      preset_name?: string | null;
      framing_preset?: FramingPreset | null;
      expression_tag?: string | null;
    }>;
  };
  warnings: string[];
  active_framing: FramingPreset;
  viewport_state: ViewportStateDTO;
}

export interface SecretStatus {
  name: string;
  configured: boolean;
  masked_preview: string | null;
}

export interface AppSettingsView {
  intent_compiler: IntentCompilerType;
  llm_provider: LLMProviderType;
  llm_model: string;
  llm_base_url: string | null;
  gemini_model: string;
  api_timeout_s: number;
  ai_backend: AIBackendType;
  base_model_id: string;
  vae_id: string | null;
  clip_skip: number;
  sdxl_scheduler: SchedulerType;
  enable_face_detailer: boolean;
  hires_fix_enabled: boolean;
  hires_fix_scale: number;
  hires_fix_denoise: number;
  gemini_image_model: string;
  fast_dev_run: boolean;
  cutout_mode: CutoutModeType;
  render_width: number;
  render_height: number;
  num_inference_steps: number;
  guidance_scale: number;
  ik_solver: IKSolverType;
  grounding_enabled: boolean;
  balance_enabled: boolean;
  collision_enabled: boolean;
  image_format: ImageFormatType;
  canvas_width: number;
  canvas_height: number;
  pixels_per_meter: number;
  secrets: SecretStatus[];
}

export interface AppSettingsUpdate {
  intent_compiler?: IntentCompilerType;
  llm_provider?: LLMProviderType;
  llm_model?: string;
  llm_base_url?: string | null;
  gemini_model?: string;
  api_timeout_s?: number;
  ai_backend?: AIBackendType;
  base_model_id?: string;
  vae_id?: string | null;
  clip_skip?: number;
  sdxl_scheduler?: SchedulerType;
  enable_face_detailer?: boolean;
  hires_fix_enabled?: boolean;
  hires_fix_scale?: number;
  hires_fix_denoise?: number;
  gemini_image_model?: string;
  fast_dev_run?: boolean;
  cutout_mode?: CutoutModeType;
  render_width?: number;
  render_height?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  ik_solver?: IKSolverType;
  grounding_enabled?: boolean;
  balance_enabled?: boolean;
  collision_enabled?: boolean;
  image_format?: ImageFormatType;
  canvas_width?: number;
  canvas_height?: number;
  pixels_per_meter?: number;
  secrets?: Record<string, string | null>;
}

export interface ConnectionTestResult {
  ok: boolean;
  provider: string;
  model: string;
  detail: string;
}

export interface UpdateStyleRequest {
  positive_prompt?: string;
  negative_prompt?: string;
  ip_adapter_style_weight?: number;
  lora_path?: string | null;
  lora_weight?: number;
  default_ai_backend?: AIBackendType;
  default_steps?: number;
  default_cfg?: number;
  default_sampler?: string;
}
