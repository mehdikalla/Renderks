import { useState } from "react";
import {
  Box,
  ChevronDown,
  ChevronRight,
  Clapperboard,
  FileCode,
  FileText,
  Folder,
  FolderOpen,
  Image as ImageIcon,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  User,
} from "lucide-react";
import type { FileTreeNode } from "../api/types";

interface FileTreeProps {
  tree: FileTreeNode | null;
  selectedNodeId: string | null;
  activeEntityId: string | null;
  activeSceneId: string | null;
  onSelectNode: (node: FileTreeNode) => void;
  onLoadEntity: (entityId: string) => void;
  onLoadScene: (sceneId: string) => void;
  onDeleteEntity: (entityId: string) => void;
  onDeleteScene: (sceneId: string) => void;
  onRefresh: () => void;
  onNewCharacter: () => void;
}

function renderNodeIcon(node: FileTreeNode, expanded: boolean) {
  if (node.id.startsWith("entity_dir:") && node.entity_id) {
    return node.meta.category === "character" ? (
      <User className="h-3.5 w-3.5 shrink-0 text-sky-400" />
    ) : (
      <Box className="h-3.5 w-3.5 shrink-0 text-amber-400" />
    );
  }
  switch (node.kind) {
    case "project":
    case "folder":
      return expanded ? (
        <FolderOpen className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
      ) : (
        <Folder className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
      );
    case "entity":
      return <User className="h-3.5 w-3.5 shrink-0 text-sky-300" />;
    case "concept_image":
    case "canonical_ref":
    case "export_sprite":
      return <ImageIcon className="h-3.5 w-3.5 shrink-0 text-emerald-400" />;
    case "scene":
      return <Clapperboard className="h-3.5 w-3.5 shrink-0 text-violet-400" />;
    case "rpy_script":
      return <FileCode className="h-3.5 w-3.5 shrink-0 text-amber-300" />;
    default:
      return <FileText className="h-3.5 w-3.5 shrink-0 text-zinc-400" />;
  }
}

export function FileTree({
  tree,
  selectedNodeId,
  activeEntityId,
  activeSceneId,
  onSelectNode,
  onLoadEntity,
  onLoadScene,
  onDeleteEntity,
  onDeleteScene,
  onRefresh,
  onNewCharacter,
}: FileTreeProps) {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});

  const toggleExpand = (id: string) => {
    setCollapsed((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const renderTree = (node: FileTreeNode, depth: number) => {
    const hasChildren = node.children.length > 0 || node.kind === "folder";
    const isExpanded = !collapsed[node.id];
    const isSelected = selectedNodeId === node.id;
    const isActiveEntity =
      node.entity_id !== null &&
      node.entity_id === activeEntityId &&
      (node.kind === "entity" || node.id.startsWith("entity_dir:"));
    const isActiveScene =
      node.scene_id !== null && node.scene_id === activeSceneId && node.kind === "scene";

    const isDirtyScene = node.kind === "scene" && Boolean(node.meta.dirty);
    const entityStatus = typeof node.meta.status === "string" ? node.meta.status : null;
    const isEntityFolder = node.id.startsWith("entity_dir:") && node.entity_id !== null;

    return (
      <div key={node.id}>
        <div
          className={`group flex items-center justify-between rounded px-1.5 py-1 text-xs transition ${
            isSelected
              ? "bg-sky-500/20 text-sky-100"
              : isActiveEntity || isActiveScene
                ? "bg-zinc-800/80 text-zinc-100"
                : "text-zinc-300 hover:bg-zinc-800/60"
          }`}
          style={{ paddingLeft: `${depth * 12 + 6}px` }}
        >
          <button
            type="button"
            onClick={() => {
              if (node.kind === "folder" || node.kind === "project") {
                toggleExpand(node.id);
              } else {
                onSelectNode(node);
              }
            }}
            className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
          >
            {hasChildren ? (
              isExpanded ? (
                <ChevronDown className="h-3 w-3 shrink-0 text-zinc-500" />
              ) : (
                <ChevronRight className="h-3 w-3 shrink-0 text-zinc-500" />
              )
            ) : (
              <span className="inline-block w-3 shrink-0" />
            )}

            {renderNodeIcon(node, isExpanded)}
            <span className="truncate">{node.name}</span>

            {isEntityFolder && entityStatus === "validated" && (
              <span className="ml-1 shrink-0 rounded bg-emerald-500/15 px-1 text-[10px] text-emerald-300">
                valide
              </span>
            )}
            {isEntityFolder && entityStatus === "draft" && (
              <span className="ml-1 shrink-0 rounded bg-amber-500/15 px-1 text-[10px] text-amber-300">
                brouillon
              </span>
            )}
            {isDirtyScene && (
              <span className="ml-1 shrink-0 rounded bg-orange-500/20 px-1 text-[10px] text-orange-300">
                obsolete
              </span>
            )}
          </button>

          <div className="ml-1 flex shrink-0 items-center gap-0.5 opacity-80 group-hover:opacity-100">
            {(isEntityFolder || node.kind === "entity") && node.entity_id && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onLoadEntity(node.entity_id!);
                }}
                className="rounded p-0.5 text-zinc-400 hover:bg-zinc-700 hover:text-sky-300"
                title="Charger dans le viewport 3D"
              >
                <Play className="h-3 w-3" />
              </button>
            )}
            {node.kind === "scene" && node.scene_id && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onLoadScene(node.scene_id!);
                }}
                className="rounded p-0.5 text-zinc-400 hover:bg-zinc-700 hover:text-violet-300"
                title="Charger la scene dans le viewport"
              >
                <Play className="h-3 w-3" />
              </button>
            )}
            {isEntityFolder && node.entity_id && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  if (window.confirm(`Supprimer l'entite "${node.entity_id}" ?`)) {
                    onDeleteEntity(node.entity_id!);
                  }
                }}
                className="rounded p-0.5 text-zinc-500 hover:bg-zinc-700 hover:text-red-400"
                title="Supprimer l'entite"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            )}
            {node.kind === "scene" && node.scene_id && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  if (window.confirm(`Supprimer la scene "${node.scene_id}" ?`)) {
                    onDeleteScene(node.scene_id!);
                  }
                }}
                className="rounded p-0.5 text-zinc-500 hover:bg-zinc-700 hover:text-red-400"
                title="Supprimer la scene"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>

        {hasChildren &&
          isExpanded &&
          node.children.map((child) => renderTree(child, depth + 1))}
      </div>
    );
  };

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-zinc-800 bg-zinc-900/70">
      <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2">
        <span className="text-[11px] font-semibold tracking-wider text-zinc-400 uppercase">
          Explorateur Projet
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onNewCharacter}
            className="flex h-6 items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 text-[11px] text-zinc-200 hover:border-sky-500 hover:text-sky-300"
            title="Creer un personnage / entite"
          >
            <Plus className="h-3 w-3" />
            <span>Perso</span>
          </button>
          <button
            type="button"
            onClick={onRefresh}
            className="flex h-6 w-6 items-center justify-center rounded border border-zinc-700 bg-zinc-950 text-zinc-400 hover:text-zinc-100"
            title="Rafraichir l'arborescence"
          >
            <RefreshCw className="h-3 w-3" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {tree ? (
          tree.children.map((child) => renderTree(child, 0))
        ) : (
          <div className="rounded border border-dashed border-zinc-800 p-4 text-center text-xs text-zinc-500">
            Selectionnez ou creez un projet pour afficher son arborescence.
          </div>
        )}
      </div>
    </aside>
  );
}
