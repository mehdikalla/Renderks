import type {
  AIBackendType,
  AppSettingsUpdate,
  AppSettingsView,
  BatchRerenderReport,
  ChatMessage,
  ChatPromptResponse,
  ConceptGenerationResponse,
  ConnectionTestResult,
  CutoutModeType,
  EntityCategory,
  EntitySchema,
  FileTreeNode,
  FramingPreset,
  LLMProviderType,
  PassesPreviewResponse,
  ProjectSchema,
  ProjectSummary,
  RenderSceneResponse,
  SceneStateSchema,
  UpdateStyleRequest,
  ValidateConceptResponse,
  ViewportStateDTO,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!resp.ok) {
    let detail = `Erreur HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: string };
      if (errBody?.detail) {
        detail = errBody.detail;
      }
    } catch {
      const text = await resp.text().catch(() => "");
      if (text) {
        detail = text;
      }
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const apiClient = {
  // Reglages API & .env
  getSettings(): Promise<AppSettingsView> {
    return requestJson<AppSettingsView>("/api/settings");
  },
  updateSettings(patch: AppSettingsUpdate): Promise<AppSettingsView> {
    return requestJson<AppSettingsView>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
  },
  testLlmConnection(params?: {
    provider?: LLMProviderType;
    model?: string;
    base_url?: string | null;
  }): Promise<ConnectionTestResult> {
    return requestJson<ConnectionTestResult>("/api/settings/test-llm", {
      method: "POST",
      body: JSON.stringify(params ?? {}),
    });
  },

  // Projets, Style & Arborescence
  listProjects(): Promise<ProjectSummary[]> {
    return requestJson<ProjectSummary[]>("/api/projects");
  },
  createProject(payload: {
    project_id: string;
    name: string;
    positive_prompt?: string;
    negative_prompt?: string;
    overwrite?: boolean;
  }): Promise<ProjectSchema> {
    return requestJson<ProjectSchema>("/api/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  openProject(projectId: string): Promise<ProjectSchema> {
    return requestJson<ProjectSchema>(`/api/projects/${encodeURIComponent(projectId)}/open`, {
      method: "POST",
    });
  },
  getProject(projectId: string): Promise<ProjectSchema> {
    return requestJson<ProjectSchema>(`/api/projects/${encodeURIComponent(projectId)}`);
  },
  updateProjectStyle(projectId: string, payload: UpdateStyleRequest): Promise<ProjectSchema> {
    return requestJson<ProjectSchema>(`/api/projects/${encodeURIComponent(projectId)}/style`, {
      method: "PUT",
      body: JSON.stringify(payload),
    });
  },
  deleteProject(projectId: string): Promise<{ deleted: boolean }> {
    return requestJson<{ deleted: boolean }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    });
  },
  getProjectTree(projectId: string): Promise<FileTreeNode> {
    return requestJson<FileTreeNode>(`/api/projects/${encodeURIComponent(projectId)}/tree`);
  },
  getProjectFileUrl(projectId: string, relPath: string): string {
    return `/api/projects/${encodeURIComponent(projectId)}/files?path=${encodeURIComponent(relPath)}`;
  },
  async getProjectFileText(projectId: string, relPath: string): Promise<string> {
    const resp = await fetch(
      `/api/projects/${encodeURIComponent(projectId)}/files/text?path=${encodeURIComponent(relPath)}`,
    );
    if (!resp.ok) {
      throw new Error(`Impossible de lire '${relPath}' (HTTP ${resp.status}).`);
    }
    return resp.text();
  },

  // Entites & Concepts
  listEntities(projectId: string): Promise<EntitySchema[]> {
    return requestJson<EntitySchema[]>(`/api/projects/${encodeURIComponent(projectId)}/entities`);
  },
  generateConcept(
    projectId: string,
    payload: {
      entity_id: string;
      display_name: string;
      category: EntityCategory;
      template_id?: string;
      prompt: string;
      num_variations: number;
      ai_backend?: AIBackendType;
      fast_dev_run?: boolean;
    },
  ): Promise<ConceptGenerationResponse> {
    return requestJson<ConceptGenerationResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/entities/concept`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },
  validateConcept(
    projectId: string,
    entityId: string,
    variationId: string,
  ): Promise<ValidateConceptResponse> {
    return requestJson<ValidateConceptResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/entities/${encodeURIComponent(entityId)}/validate`,
      {
        method: "POST",
        body: JSON.stringify({ variation_id: variationId }),
      },
    );
  },
  loadEntity(projectId: string, entityId: string): Promise<ViewportStateDTO> {
    return requestJson<ViewportStateDTO>(
      `/api/projects/${encodeURIComponent(projectId)}/entities/${encodeURIComponent(entityId)}/load`,
      { method: "POST" },
    );
  },
  deleteEntity(projectId: string, entityId: string): Promise<{ deleted: boolean }> {
    return requestJson<{ deleted: boolean }>(
      `/api/projects/${encodeURIComponent(projectId)}/entities/${encodeURIComponent(entityId)}`,
      { method: "DELETE" },
    );
  },

  // Scenes, Passes, Rendu & Batch
  listScenes(projectId: string): Promise<SceneStateSchema[]> {
    return requestJson<SceneStateSchema[]>(
      `/api/projects/${encodeURIComponent(projectId)}/scenes`,
    );
  },
  saveScene(
    projectId: string,
    payload: {
      scene_id: string;
      image_tag: string;
      framing: FramingPreset;
      prompt_delta: string;
      cutout_mode: CutoutModeType;
    },
  ): Promise<SceneStateSchema> {
    return requestJson<SceneStateSchema>(
      `/api/projects/${encodeURIComponent(projectId)}/scenes`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },
  loadScene(projectId: string, sceneId: string): Promise<ViewportStateDTO> {
    return requestJson<ViewportStateDTO>(
      `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}/load`,
      { method: "POST" },
    );
  },
  deleteScene(projectId: string, sceneId: string): Promise<{ deleted: boolean }> {
    return requestJson<{ deleted: boolean }>(
      `/api/projects/${encodeURIComponent(projectId)}/scenes/${encodeURIComponent(sceneId)}`,
      { method: "DELETE" },
    );
  },
  previewPasses(
    framing?: FramingPreset,
    resolution: [number, number] = [256, 256],
  ): Promise<PassesPreviewResponse> {
    return requestJson<PassesPreviewResponse>("/api/viewport/passes-preview", {
      method: "POST",
      body: JSON.stringify({ framing: framing ?? null, resolution }),
    });
  },
  renderAndExport(
    projectId: string,
    payload: {
      scene_id: string;
      image_tag: string;
      framing: FramingPreset;
      prompt_delta: string;
      ai_backend?: AIBackendType;
      cutout_mode?: CutoutModeType;
      fast_dev_run?: boolean;
    },
  ): Promise<RenderSceneResponse> {
    return requestJson<RenderSceneResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/render`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },
  runBatchRerender(
    projectId: string,
    payload: {
      ai_backend?: AIBackendType;
      cutout_mode?: CutoutModeType;
      fast_dev_run?: boolean;
      force_all?: boolean;
    },
  ): Promise<BatchRerenderReport> {
    return requestJson<BatchRerenderReport>(
      `/api/projects/${encodeURIComponent(projectId)}/batch`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },

  // Viewport 3D REST fallback
  getViewportState(): Promise<ViewportStateDTO> {
    return requestJson<ViewportStateDTO>("/api/viewport/state");
  },
  postViewportAction(
    action: string,
    payload: Record<string, unknown> = {},
  ): Promise<ViewportStateDTO> {
    return requestJson<ViewportStateDTO>("/api/viewport/action", {
      method: "POST",
      body: JSON.stringify({ action, payload }),
    });
  },

  // Chat
  getChatHistory(projectId?: string | null): Promise<ChatMessage[]> {
    const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return requestJson<ChatMessage[]>(`/api/chat/history${query}`);
  },
  clearChatHistory(projectId?: string | null): Promise<{ cleared: boolean }> {
    const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return requestJson<{ cleared: boolean }>(`/api/chat/history${query}`, {
      method: "DELETE",
    });
  },
  sendChatPrompt(
    prompt: string,
    projectId?: string | null,
    fallbackToRule = true,
  ): Promise<ChatPromptResponse> {
    const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return requestJson<ChatPromptResponse>(`/api/chat${query}`, {
      method: "POST",
      body: JSON.stringify({ prompt, fallback_to_rule: fallbackToRule }),
    });
  },
};
