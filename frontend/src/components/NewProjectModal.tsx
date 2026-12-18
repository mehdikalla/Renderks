import { useState, type FormEvent } from "react";
import { FolderPlus, X } from "lucide-react";

interface NewProjectModalProps {
  open: boolean;
  onClose: () => void;
  onCreate: (payload: {
    project_id: string;
    name: string;
    positive_prompt: string;
    negative_prompt: string;
  }) => Promise<void>;
}

function slugify(raw: string): string {
  return raw
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

export function NewProjectModal({ open, onClose, onCreate }: NewProjectModalProps) {
  const [name, setName] = useState("Nouveau Visual Novel");
  const [projectId, setProjectId] = useState("nouveau_vn");
  const [idManuallyEdited, setIdManuallyEdited] = useState(false);
  const [positivePrompt, setPositivePrompt] = useState(
    "clean anime cel shading, crisp dark ink lineart, soft studio lighting",
  );
  const [negativePrompt, setNegativePrompt] = useState(
    "3d render, photorealistic, blurry, deformed hands, watermark, lowres",
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) {
    return null;
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await onCreate({
        project_id: projectId.trim(),
        name: name.trim(),
        positive_prompt: positivePrompt.trim(),
        negative_prompt: negativePrompt.trim(),
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur creation projet.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-lg border border-zinc-700 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <FolderPlus className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-zinc-100">Creer un nouveau projet</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3 p-4 text-xs">
          <div>
            <label className="mb-1 block text-zinc-300">Nom du projet</label>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => {
                const nextName = e.target.value;
                setName(nextName);
                if (!idManuallyEdited) {
                  setProjectId(slugify(nextName) || "projet_vn");
                }
              }}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-zinc-300">Identifiant disque (slug)</label>
            <input
              type="text"
              required
              value={projectId}
              onChange={(e) => {
                setIdManuallyEdited(true);
                setProjectId(e.target.value.toLowerCase());
              }}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-zinc-300">Style global positif</label>
            <textarea
              rows={2}
              value={positivePrompt}
              onChange={(e) => setPositivePrompt(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-zinc-300">Style global negatif</label>
            <textarea
              rows={2}
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>

          {error && (
            <div className="rounded border border-red-500/40 bg-red-500/10 px-3 py-2 text-red-300">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              Annuler
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              {submitting ? "Creation..." : "Creer le projet"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
