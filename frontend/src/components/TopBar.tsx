import {
  FolderPlus,
  Layers,
  Redo2,
  RefreshCw,
  Settings,
  Trash2,
  Undo2,
  Wifi,
  WifiOff,
} from "lucide-react";
import type { ProjectSummary } from "../api/types";
import type { SocketStatus } from "../api/useViewportSocket";

interface TopBarProps {
  projects: ProjectSummary[];
  activeProjectId: string | null;
  wsStatus: SocketStatus;
  canUndo: boolean;
  canRedo: boolean;
  busyLabel: string | null;
  onSelectProject: (projectId: string) => void;
  onOpenNewProject: () => void;
  onDeleteProject: (projectId: string) => void;
  onRunBatch: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onOpenSettings: () => void;
}

export function TopBar({
  projects,
  activeProjectId,
  wsStatus,
  canUndo,
  canRedo,
  busyLabel,
  onSelectProject,
  onOpenNewProject,
  onDeleteProject,
  onRunBatch,
  onUndo,
  onRedo,
  onOpenSettings,
}: TopBarProps) {
  const activeSummary = projects.find((p) => p.project_id === activeProjectId) ?? null;
  const dirtyCount = activeSummary?.dirty_scene_ids.length ?? 0;

  return (
    <header className="flex h-12 shrink-0 items-center justify-between border-b border-zinc-800 bg-zinc-900/95 px-3">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2 pr-2">
          <Layers className="h-4 w-4 text-sky-400" />
          <span className="text-xs font-semibold tracking-wider text-zinc-100 uppercase">
            Renderks Studio
          </span>
        </div>

        <div className="h-5 w-px bg-zinc-800" />

        <div className="flex items-center gap-1.5">
          <label htmlFor="project-selector" className="text-xs text-zinc-400">
            Projet
          </label>
          <select
            id="project-selector"
            value={activeProjectId ?? ""}
            onChange={(e) => {
              if (e.target.value) {
                onSelectProject(e.target.value);
              }
            }}
            className="h-7 rounded border border-zinc-700 bg-zinc-950 px-2 text-xs text-zinc-100 outline-none focus:border-sky-500"
          >
            {projects.length === 0 && <option value="">(aucun projet)</option>}
            {projects.map((p) => (
              <option key={p.project_id} value={p.project_id}>
                {p.name} ({p.project_id})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={onOpenNewProject}
            className="flex h-7 items-center gap-1 rounded border border-sky-500/40 bg-sky-500/15 px-2.5 text-xs font-medium text-sky-300 transition hover:bg-sky-500/25"
            title="Creer un nouveau projet"
          >
            <FolderPlus className="h-3.5 w-3.5" />
            <span>Nouveau</span>
          </button>

          {activeSummary && (
            <button
              type="button"
              onClick={() => {
                if (
                  window.confirm(
                    `Supprimer definitivement le projet "${activeSummary.name}" (${activeSummary.project_id}) ?`,
                  )
                ) {
                  onDeleteProject(activeSummary.project_id);
                }
              }}
              className="flex h-7 items-center justify-center rounded border border-zinc-700 bg-zinc-950 px-2 text-zinc-400 transition hover:border-red-500/50 hover:text-red-400"
              title="Supprimer le projet actif"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {activeSummary && (
          <div className="hidden items-center gap-2 md:flex">
            <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
              Style v{activeSummary.style_version}
            </span>
            <button
              type="button"
              disabled={dirtyCount === 0 || busyLabel !== null}
              onClick={onRunBatch}
              className={`flex h-6 items-center gap-1 rounded border px-2 text-[11px] font-medium transition ${
                dirtyCount > 0
                  ? "border-amber-500/50 bg-amber-500/15 text-amber-300 hover:bg-amber-500/25"
                  : "border-zinc-800 bg-zinc-950 text-zinc-500"
              }`}
              title="Re-rendre en batch les scenes obsoletes"
            >
              <RefreshCw className={`h-3 w-3 ${busyLabel ? "animate-spin" : ""}`} />
              <span>
                {dirtyCount > 0
                  ? `${dirtyCount} obsolete(s) - Batch`
                  : "Scenes a jour"}
              </span>
            </button>
          </div>
        )}
      </div>

      <div className="flex items-center gap-2">
        {busyLabel && (
          <span className="rounded bg-sky-500/15 px-2 py-0.5 text-[11px] text-sky-300">
            {busyLabel}
          </span>
        )}

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            className="flex h-7 items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 text-xs text-zinc-200 transition hover:border-zinc-500 disabled:opacity-40"
            title="Annuler (Undo)"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={onRedo}
            className="flex h-7 items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 text-xs text-zinc-200 transition hover:border-zinc-500 disabled:opacity-40"
            title="Retablir (Redo)"
          >
            <Redo2 className="h-3.5 w-3.5" />
          </button>
        </div>

        <div
          className={`flex h-7 items-center gap-1.5 rounded border px-2 text-[11px] ${
            wsStatus === "connected"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
              : "border-amber-500/30 bg-amber-500/10 text-amber-300"
          }`}
          title="Etat de la synchronisation temps reel WebSocket 3D"
        >
          {wsStatus === "connected" ? (
            <Wifi className="h-3.5 w-3.5" />
          ) : (
            <WifiOff className="h-3.5 w-3.5" />
          )}
          <span className="hidden sm:inline">
            {wsStatus === "connected"
              ? "3D Connecte"
              : wsStatus === "reconnecting"
                ? "Reconnexion..."
                : "Hors ligne"}
          </span>
        </div>

        <button
          type="button"
          onClick={onOpenSettings}
          className="flex h-7 items-center gap-1.5 rounded border border-zinc-700 bg-zinc-950 px-2.5 text-xs font-medium text-zinc-200 transition hover:border-sky-500 hover:text-sky-300"
        >
          <Settings className="h-3.5 w-3.5" />
          <span>Parametres API</span>
        </button>
      </div>
    </header>
  );
}
