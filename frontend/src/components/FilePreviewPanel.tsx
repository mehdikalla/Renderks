import { useEffect, useState } from "react";
import { Check, FileCode, FileText, Image as ImageIcon, Play } from "lucide-react";
import { apiClient } from "../api/client";
import type { FileTreeNode } from "../api/types";

interface FilePreviewPanelProps {
  node: FileTreeNode | null;
  onLoadEntity: (entityId: string) => void;
  onLoadScene: (sceneId: string) => void;
  onValidateConceptVariation: (entityId: string, variationId: string) => void;
}

export function FilePreviewPanel({
  node,
  onLoadEntity,
  onLoadScene,
  onValidateConceptVariation,
}: FilePreviewPanelProps) {
  const [textContent, setTextContent] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isImage =
    node?.kind === "concept_image" ||
    node?.kind === "canonical_ref" ||
    node?.kind === "export_sprite";

  useEffect(() => {
    if (!node || !node.rel_path || isImage) {
      setTextContent(null);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    void apiClient
      .getProjectFileText(node.project_id, node.rel_path)
      .then((txt) => {
        if (!cancelled) {
          setTextContent(txt);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Erreur lecture fichier.");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [node, isImage]);

  if (!node || !node.rel_path) {
    return (
      <div className="flex h-full items-center justify-center p-6 text-xs text-zinc-500">
        Selectionnez un fichier dans l'explorateur a gauche pour l'afficher.
      </div>
    );
  }

  const fileUrl = apiClient.getProjectFileUrl(node.project_id, node.rel_path);
  const variationId =
    node.kind === "concept_image" ? node.name.replace(/\.[^.]+$/, "") : null;

  return (
    <div className="flex h-full flex-col bg-zinc-950 p-4 text-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2.5">
        <div className="flex items-center gap-2">
          {isImage ? (
            <ImageIcon className="h-4 w-4 text-emerald-400" />
          ) : node.kind === "rpy_script" ? (
            <FileCode className="h-4 w-4 text-amber-300" />
          ) : (
            <FileText className="h-4 w-4 text-sky-400" />
          )}
          <div>
            <div className="font-semibold text-zinc-100">{node.name}</div>
            <div className="font-mono text-[11px] text-zinc-400">{node.rel_path}</div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {node.entity_id && (node.kind === "entity" || node.kind === "canonical_ref") && (
            <button
              type="button"
              onClick={() => onLoadEntity(node.entity_id!)}
              className="flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-sky-200 hover:bg-sky-500/25"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Charger entite dans 3D</span>
            </button>
          )}
          {node.scene_id && node.kind === "scene" && (
            <button
              type="button"
              onClick={() => onLoadScene(node.scene_id!)}
              className="flex items-center gap-1 rounded border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-violet-200 hover:bg-violet-500/25"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Charger scene dans 3D</span>
            </button>
          )}
          {node.kind === "concept_image" && node.entity_id && variationId && (
            <button
              type="button"
              onClick={() => onValidateConceptVariation(node.entity_id!, variationId)}
              className="flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
            >
              <Check className="h-3.5 w-3.5" />
              <span>Valider {variationId}</span>
            </button>
          )}
        </div>
      </div>

      {isImage ? (
        <div className="checkerboard-bg flex flex-1 items-center justify-center overflow-auto rounded-lg border border-zinc-800 p-4">
          <img
            src={fileUrl}
            alt={node.name}
            className="max-h-full max-w-full object-contain"
          />
        </div>
      ) : loading ? (
        <div className="p-4 text-zinc-400">Chargement du contenu...</div>
      ) : error ? (
        <div className="rounded border border-red-500/40 bg-red-500/10 p-3 text-red-300">
          {error}
        </div>
      ) : (
        <pre className="flex-1 overflow-auto rounded-lg border border-zinc-800 bg-zinc-900/70 p-3 font-mono text-[11px] leading-relaxed text-zinc-200">
          {textContent}
        </pre>
      )}
    </div>
  );
}
