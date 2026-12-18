import { useCallback, useEffect, useState } from "react";
import {
  Box,
  Eye,
  FileText,
  Film,
  MessageSquare,
  Palette,
  Sliders,
  Sparkles,
  X,
} from "lucide-react";
import { apiClient } from "./api/client";
import type {
  AppSettingsUpdate,
  AppSettingsView,
  ChatMessage,
  FileTreeNode,
  FramingPreset,
  PassesPreviewResponse,
  ProjectSchema,
  ProjectSummary,
  UpdateStyleRequest,
} from "./api/types";
import { useViewportSocket } from "./api/useViewportSocket";
import { ChatPanel } from "./components/ChatPanel";
import { ConceptPanel } from "./components/ConceptPanel";
import { FilePreviewPanel } from "./components/FilePreviewPanel";
import { FileTree } from "./components/FileTree";
import { InspectorPanel } from "./components/InspectorPanel";
import { NewProjectModal } from "./components/NewProjectModal";
import { RenderExportPanel } from "./components/RenderExportPanel";
import { SettingsModal } from "./components/SettingsModal";
import { StylePanel } from "./components/StylePanel";
import { TopBar } from "./components/TopBar";
import { Viewport3DPanel } from "./components/Viewport3DPanel";

type CenterTab = "viewport" | "concept" | "passes" | "render" | "file";
type RightTab = "chat" | "inspector" | "style";

export function App() {
  const {
    state: viewport,
    status: wsStatus,
    lastError: wsError,
    setViewportState,
    sendAction,
  } = useViewportSocket();

  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectSchema | null>(null);
  const [tree, setTree] = useState<FileTreeNode | null>(null);
  const [settings, setSettings] = useState<AppSettingsView | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [passesPreview, setPassesPreview] = useState<PassesPreviewResponse | null>(null);

  const [centerTab, setCenterTab] = useState<CenterTab>("viewport");
  const [rightTab, setRightTab] = useState<RightTab>("chat");
  const [selectedNode, setSelectedNode] = useState<FileTreeNode | null>(null);

  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: "error" | "info"; text: string } | null>(null);

  const notifyError = useCallback((err: unknown, fallback: string) => {
    setBanner({
      kind: "error",
      text: err instanceof Error ? err.message : fallback,
    });
  }, []);

  const refreshProjectWorkspace = useCallback(async (projectId: string | null) => {
    const list = await apiClient.listProjects();
    setProjects(list);
    if (!projectId) {
      setActiveProject(null);
      setTree(null);
      setChatMessages(await apiClient.getChatHistory(null));
      return;
    }
    const [proj, treeNode, history] = await Promise.all([
      apiClient.getProject(projectId),
      apiClient.getProjectTree(projectId),
      apiClient.getChatHistory(projectId),
    ]);
    setActiveProject(proj);
    setTree(treeNode);
    setChatMessages(history);
  }, []);

  useEffect(() => {
    let cancelled = false;
    const bootstrap = async () => {
      try {
        const [projList, appSettings, initialVp] = await Promise.all([
          apiClient.listProjects(),
          apiClient.getSettings(),
          apiClient.getViewportState(),
        ]);
        if (cancelled) {
          return;
        }
        setProjects(projList);
        setSettings(appSettings);
        setViewportState(initialVp);

        const preferred =
          projList.find((p) => p.active)?.project_id ?? projList[0]?.project_id ?? null;
        if (preferred) {
          await apiClient.openProject(preferred);
          if (!cancelled) {
            await refreshProjectWorkspace(preferred);
          }
        } else {
          setChatMessages(await apiClient.getChatHistory(null));
        }
      } catch (err) {
        if (!cancelled) {
          notifyError(err, "Echec initialisation du studio.");
        }
      }
    };
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [notifyError, refreshProjectWorkspace, setViewportState]);

  const activeProjectId = activeProject?.project_id ?? null;

  const handleSelectProject = async (projectId: string) => {
    setBusyLabel("Ouverture projet...");
    try {
      await apiClient.openProject(projectId);
      await refreshProjectWorkspace(projectId);
      setSelectedNode(null);
    } catch (err) {
      notifyError(err, "Impossible d'ouvrir le projet.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleCreateProject = async (payload: {
    project_id: string;
    name: string;
    positive_prompt: string;
    negative_prompt: string;
  }) => {
    setBusyLabel("Creation projet...");
    try {
      const created = await apiClient.createProject(payload);
      await refreshProjectWorkspace(created.project_id);
      setSelectedNode(null);
      setBanner({ kind: "info", text: `Projet '${created.name}' cree.` });
    } finally {
      setBusyLabel(null);
    }
  };

  const handleDeleteProject = async (projectId: string) => {
    setBusyLabel("Suppression...");
    try {
      await apiClient.deleteProject(projectId);
      const remaining = await apiClient.listProjects();
      const nextId = remaining[0]?.project_id ?? null;
      if (nextId) {
        await apiClient.openProject(nextId);
      }
      await refreshProjectWorkspace(nextId);
      setSelectedNode(null);
    } catch (err) {
      notifyError(err, "Erreur suppression projet.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleLoadEntity = async (entityId: string) => {
    if (!activeProjectId) {
      return;
    }
    setBusyLabel("Chargement 3D...");
    try {
      const vp = await apiClient.loadEntity(activeProjectId, entityId);
      setViewportState(vp);
      setCenterTab("viewport");
    } catch (err) {
      notifyError(err, "Erreur chargement entite.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleLoadScene = async (sceneId: string) => {
    if (!activeProjectId) {
      return;
    }
    setBusyLabel("Chargement scene...");
    try {
      const vp = await apiClient.loadScene(activeProjectId, sceneId);
      setViewportState(vp);
      setCenterTab("viewport");
    } catch (err) {
      notifyError(err, "Erreur chargement scene.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleDeleteEntity = async (entityId: string) => {
    if (!activeProjectId) {
      return;
    }
    try {
      await apiClient.deleteEntity(activeProjectId, entityId);
      await refreshProjectWorkspace(activeProjectId);
      if (selectedNode?.entity_id === entityId) {
        setSelectedNode(null);
      }
    } catch (err) {
      notifyError(err, "Erreur suppression entite.");
    }
  };

  const handleDeleteScene = async (sceneId: string) => {
    if (!activeProjectId) {
      return;
    }
    try {
      await apiClient.deleteScene(activeProjectId, sceneId);
      await refreshProjectWorkspace(activeProjectId);
      if (selectedNode?.scene_id === sceneId) {
        setSelectedNode(null);
      }
    } catch (err) {
      notifyError(err, "Erreur suppression scene.");
    }
  };

  const handlePreviewPasses = async (framing?: FramingPreset) => {
    setBusyLabel("Passes ModernGL...");
    try {
      const res = await apiClient.previewPasses(
        framing ?? viewport?.active_framing ?? "bust",
        [256, 256],
      );
      setPassesPreview(res);
      setCenterTab("passes");
    } catch (err) {
      notifyError(err, "Erreur rendu passes ModernGL.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleRunBatchQuick = async () => {
    if (!activeProjectId || !settings) {
      return;
    }
    setBusyLabel("Batch en cours...");
    try {
      const report = await apiClient.runBatchRerender(activeProjectId, {
        ai_backend: settings.ai_backend,
        cutout_mode: settings.cutout_mode,
        fast_dev_run: settings.fast_dev_run,
      });
      await refreshProjectWorkspace(activeProjectId);
      setBanner({
        kind: "info",
        text: `Batch termine : ${report.rendered_scene_ids.length} scene(s) re-rendue(s).`,
      });
    } catch (err) {
      notifyError(err, "Erreur execution batch.");
    } finally {
      setBusyLabel(null);
    }
  };

  const handleSaveStyle = async (projectId: string, patch: UpdateStyleRequest) => {
    await apiClient.updateProjectStyle(projectId, patch);
    await refreshProjectWorkspace(projectId);
  };

  const handleSaveSettings = async (patch: AppSettingsUpdate) => {
    const next = await apiClient.updateSettings(patch);
    setSettings(next);
    setViewportState(await apiClient.getViewportState());
  };

  const handleSendChat = async (prompt: string) => {
    const res = await apiClient.sendChatPrompt(prompt, activeProjectId, true);
    setChatMessages((prev) => [...prev, res.user_message, res.assistant_message]);
    setViewportState(res.viewport_state);
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-zinc-950 text-zinc-100">
      <TopBar
        projects={projects}
        activeProjectId={activeProjectId}
        wsStatus={wsStatus}
        canUndo={viewport?.can_undo ?? false}
        canRedo={viewport?.can_redo ?? false}
        busyLabel={busyLabel}
        onSelectProject={(pid) => void handleSelectProject(pid)}
        onOpenNewProject={() => setNewProjectOpen(true)}
        onDeleteProject={(pid) => void handleDeleteProject(pid)}
        onRunBatch={() => void handleRunBatchQuick()}
        onUndo={() => void sendAction("undo")}
        onRedo={() => void sendAction("redo")}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      {(banner || wsError) && (
        <div
          className={`flex items-center justify-between border-b px-4 py-1.5 text-xs ${
            banner?.kind === "info"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : "border-red-500/30 bg-red-500/10 text-red-200"
          }`}
        >
          <span>{banner?.text ?? wsError}</span>
          <button
            type="button"
            onClick={() => setBanner(null)}
            className="rounded p-0.5 hover:bg-white/10"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <FileTree
          tree={tree}
          selectedNodeId={selectedNode?.id ?? null}
          activeEntityId={viewport?.active_entity_id ?? null}
          activeSceneId={viewport?.active_scene_id ?? null}
          onSelectNode={(node) => {
            setSelectedNode(node);
            if (node.rel_path) {
              setCenterTab("file");
            }
          }}
          onLoadEntity={(eid) => void handleLoadEntity(eid)}
          onLoadScene={(sid) => void handleLoadScene(sid)}
          onDeleteEntity={(eid) => void handleDeleteEntity(eid)}
          onDeleteScene={(sid) => void handleDeleteScene(sid)}
          onRefresh={() => void refreshProjectWorkspace(activeProjectId)}
          onNewCharacter={() => setCenterTab("concept")}
        />

        <main className="flex min-w-0 flex-1 flex-col overflow-hidden bg-zinc-950">
          <div className="flex shrink-0 items-center border-b border-zinc-800 bg-zinc-900/50 px-2 text-xs">
            {(
              [
                { id: "viewport", label: "Viewport 3D", icon: Box },
                { id: "concept", label: "Concept", icon: Sparkles },
                { id: "passes", label: "Passes 3D", icon: Eye },
                { id: "render", label: "Rendu & Ren'Py", icon: Film },
                { id: "file", label: "Fichier", icon: FileText },
              ] as const
            ).map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setCenterTab(tab.id)}
                  className={`flex items-center gap-1.5 border-b-2 px-3 py-2 font-medium transition ${
                    centerTab === tab.id
                      ? "border-sky-500 text-sky-300"
                      : "border-transparent text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          <div className="min-h-0 flex-1 overflow-hidden">
            {centerTab === "viewport" && (
              <Viewport3DPanel
                viewport={viewport}
                onSendAction={sendAction}
                onPreviewPasses={() => void handlePreviewPasses()}
              />
            )}

            {centerTab === "concept" && (
              <ConceptPanel
                activeProjectId={activeProjectId}
                defaultAiBackend={settings?.ai_backend ?? "mock"}
                defaultFastDevRun={settings?.fast_dev_run ?? true}
                onGenerateConcept={async (payload) => {
                  const res = await apiClient.generateConcept(activeProjectId!, payload);
                  await refreshProjectWorkspace(activeProjectId);
                  return res;
                }}
                onValidateConcept={async (eid, vid) => {
                  const res = await apiClient.validateConcept(activeProjectId!, eid, vid);
                  await refreshProjectWorkspace(activeProjectId);
                  return res;
                }}
                onLoadEntity={handleLoadEntity}
              />
            )}

            {centerTab === "passes" && (
              <div className="flex h-full flex-col gap-3 overflow-y-auto p-4 text-xs">
                <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
                  <div>
                    <h3 className="font-semibold text-zinc-100">
                      Passes geometriques deterministes (ModernGL)
                    </h3>
                    <p className="text-[11px] text-zinc-400">
                      Depth 16-bit, Normals, Color ID sans anti-aliasing, Alpha, OpenPose, Crease
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handlePreviewPasses()}
                    className="flex items-center gap-1.5 rounded bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    <span>Actualiser les 6 passes</span>
                  </button>
                </div>

                {passesPreview ? (
                  <>
                    <div className="flex items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
                      <img
                        src={passesPreview.sheet_data_url}
                        alt="Planche 6 passes"
                        className="max-h-[460px] object-contain"
                      />
                    </div>
                    <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
                      <div className="mb-2 font-semibold text-zinc-300">
                        Palette Color ID ({Object.keys(passesPreview.segmentation_palette).length}{" "}
                        segments)
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {Object.entries(passesPreview.segmentation_palette).map(([segKey, rgb]) => (
                          <div
                            key={segKey}
                            className="flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-[11px]"
                          >
                            <span
                              className="inline-block h-3 w-3 rounded-xs border border-white/20"
                              style={{ backgroundColor: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})` }}
                            />
                            <span>{segKey}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="flex flex-1 items-center justify-center rounded border border-dashed border-zinc-800 p-8 text-zinc-500">
                    Cliquez sur &quot;Actualiser les 6 passes&quot; pour generer les passes du rig.
                  </div>
                )}
              </div>
            )}

            {centerTab === "render" && (
              <RenderExportPanel
                activeProjectId={activeProjectId}
                activeFraming={viewport?.active_framing ?? "bust"}
                defaultAiBackend={settings?.ai_backend ?? "mock"}
                defaultCutoutMode={settings?.cutout_mode ?? "trimap_matting"}
                defaultFastDevRun={settings?.fast_dev_run ?? true}
                passesPreview={passesPreview}
                onPreviewPasses={(f) => handlePreviewPasses(f)}
                onSaveScene={async (payload) => {
                  await apiClient.saveScene(activeProjectId!, payload);
                  await refreshProjectWorkspace(activeProjectId);
                }}
                onRenderAndExport={async (payload) => {
                  const res = await apiClient.renderAndExport(activeProjectId!, payload);
                  await refreshProjectWorkspace(activeProjectId);
                  return res;
                }}
                onRunBatch={async (payload) => {
                  const report = await apiClient.runBatchRerender(activeProjectId!, payload);
                  await refreshProjectWorkspace(activeProjectId);
                  return report;
                }}
              />
            )}

            {centerTab === "file" && (
              <FilePreviewPanel
                node={selectedNode}
                onLoadEntity={(eid) => void handleLoadEntity(eid)}
                onLoadScene={(sid) => void handleLoadScene(sid)}
                onValidateConceptVariation={(eid, vid) => {
                  if (!activeProjectId) {
                    return;
                  }
                  void apiClient
                    .validateConcept(activeProjectId, eid, vid)
                    .then(() => refreshProjectWorkspace(activeProjectId))
                    .then(() =>
                      setBanner({ kind: "info", text: `Variation '${vid}' validee pour '${eid}'.` }),
                    )
                    .catch((err) => notifyError(err, "Erreur validation variation."));
                }}
              />
            )}
          </div>
        </main>

        <aside className="flex h-full w-96 shrink-0 flex-col border-l border-zinc-800 bg-zinc-900/70">
          <div className="flex shrink-0 border-b border-zinc-800 bg-zinc-950/60 px-2 text-xs">
            {(
              [
                { id: "chat", label: "Chat", icon: MessageSquare },
                { id: "inspector", label: "Inspecteur 3D", icon: Sliders },
                { id: "style", label: "Style", icon: Palette },
              ] as const
            ).map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setRightTab(tab.id)}
                  className={`flex flex-1 items-center justify-center gap-1.5 border-b-2 py-2 font-medium transition ${
                    rightTab === tab.id
                      ? "border-sky-500 text-sky-300"
                      : "border-transparent text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          <div className="min-h-0 flex-1 overflow-hidden">
            {rightTab === "chat" && (
              <ChatPanel
                messages={chatMessages}
                compilerMode={settings?.intent_compiler ?? "rule"}
                llmProvider={settings?.llm_provider ?? "openai"}
                canUndo={viewport?.can_undo ?? false}
                onSendPrompt={handleSendChat}
                onClearHistory={async () => {
                  await apiClient.clearChatHistory(activeProjectId);
                  setChatMessages([]);
                }}
                onUndo={() => sendAction("undo")}
              />
            )}
            {rightTab === "inspector" && (
              <InspectorPanel viewport={viewport} onSendAction={sendAction} />
            )}
            {rightTab === "style" && (
              <StylePanel project={activeProject} onSaveStyle={handleSaveStyle} />
            )}
          </div>
        </aside>
      </div>

      <NewProjectModal
        open={newProjectOpen}
        onClose={() => setNewProjectOpen(false)}
        onCreate={handleCreateProject}
      />

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveSettings}
        onTestConnection={(params) => apiClient.testLlmConnection(params)}
      />
    </div>
  );
}
export default App;
