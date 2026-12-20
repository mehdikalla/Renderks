import { useState, type FormEvent } from "react";
import { Check, Play, Sparkles } from "lucide-react";
import type {
  AIBackendType,
  ConceptGenerationResponse,
  EntityCategory,
  ValidateConceptResponse,
} from "../api/types";

interface ConceptPanelProps {
  activeProjectId: string | null;
  defaultAiBackend: AIBackendType;
  defaultFastDevRun: boolean;
  onGenerateConcept: (payload: {
    entity_id: string;
    display_name: string;
    category: EntityCategory;
    template_id: string;
    prompt: string;
    num_variations: number;
    ai_backend: AIBackendType;
    fast_dev_run: boolean;
  }) => Promise<ConceptGenerationResponse>;
  onValidateConcept: (entityId: string, variationId: string) => Promise<ValidateConceptResponse>;
  onLoadEntity: (entityId: string) => Promise<void>;
}

export function ConceptPanel({
  activeProjectId,
  defaultAiBackend,
  defaultFastDevRun,
  onGenerateConcept,
  onValidateConcept,
  onLoadEntity,
}: ConceptPanelProps) {
  const [entityId, setEntityId] = useState("char_alice");
  const [displayName, setDisplayName] = useState("Alice");
  const [category, setCategory] = useState<EntityCategory>("character");
  const [templateId, setTemplateId] = useState("humanoid_anime");
  const [prompt, setPrompt] = useState("young detective, short navy bob hair, amber eyes");
  const [numVariations, setNumVariations] = useState(4);
  const [fastDevRun, setFastDevRun] = useState(defaultFastDevRun);
  const [aiBackend, setAiBackend] = useState<AIBackendType>(defaultAiBackend);

  const [genResult, setGenResult] = useState<ConceptGenerationResponse | null>(null);
  const [selectedVar, setSelectedVar] = useState("var_01");
  const [valResult, setValResult] = useState<ValidateConceptResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!activeProjectId) {
    return (
      <div className="flex h-full items-center justify-center p-6 text-xs text-zinc-500">
        Ouvrez ou creez un projet avant de generer des concepts d'entites.
      </div>
    );
  }

  const handleGenerate = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await onGenerateConcept({
        entity_id: entityId.trim(),
        display_name: displayName.trim() || entityId.trim(),
        category,
        template_id: templateId,
        prompt: prompt.trim(),
        num_variations: numVariations,
        ai_backend: aiBackend,
        fast_dev_run: fastDevRun,
      });
      setGenResult(res);
      setValResult(null);
      if (res.candidates.length > 0) {
        setSelectedVar(res.candidates[0].variation_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur generation concept.");
    } finally {
      setLoading(false);
    }
  };

  const handleValidate = async () => {
    if (!genResult) {
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await onValidateConcept(genResult.entity.entity_id, selectedVar);
      setValResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur validation concept.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid h-full grid-cols-1 gap-4 overflow-y-auto p-4 lg:grid-cols-12">
      <form
        onSubmit={handleGenerate}
        className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 text-xs lg:col-span-5"
      >
        <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
          <Sparkles className="h-4 w-4 text-sky-400" />
          <h3 className="font-semibold text-zinc-100">Nouvelle entite & Concept</h3>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">ID Entite (slug)</label>
            <input
              type="text"
              required
              value={entityId}
              onChange={(e) => setEntityId(e.target.value.toLowerCase())}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Nom affiche</label>
            <input
              type="text"
              required
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">Categorie</label>
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value as EntityCategory)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
            >
              <option value="character">character</option>
              <option value="prop">prop</option>
              <option value="decor">decor</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Template Rig 3D</label>
            <select
              value={templateId}
              onChange={(e) => setTemplateId(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
            >
              <option value="humanoid_anime">humanoid_anime</option>
              <option value="humanoid_cartoon">humanoid_cartoon</option>
              <option value="humanoid_realistic">humanoid_realistic</option>
              <option value="prop_articulated">prop_articulated</option>
              <option value="prop_rigid">prop_rigid</option>
              <option value="decor_stage">decor_stage</option>
            </select>
          </div>
        </div>

        <div>
          <label className="mb-1 block text-zinc-400">Description visuelle (prompt)</label>
          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">Variations ({numVariations})</label>
            <input
              type="range"
              min={1}
              max={6}
              value={numVariations}
              onChange={(e) => setNumVariations(Number(e.target.value))}
              className="w-full accent-sky-500"
            />
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Backend IA</label>
            <select
              value={aiBackend}
              onChange={(e) => {
                const next = e.target.value as AIBackendType;
                setAiBackend(next);
                if (next === "gemini_image") {
                  setFastDevRun(false);
                }
              }}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
            >
              <option value="mock">mock (CPU rapide)</option>
              <option value="gemini_image">gemini_image (Nano Banana 2.1 - API)</option>
              <option value="diffusers_sdxl">diffusers_sdxl (GPU)</option>
            </select>
          </div>
        </div>

        <label className="flex items-center gap-2 text-zinc-300">
          <input
            type="checkbox"
            checked={fastDevRun}
            onChange={(e) => setFastDevRun(e.target.checked)}
            className="accent-sky-500"
          />
          <span>Mode rapide CPU (fast_dev_run)</span>
        </label>

        {error && (
          <div className="rounded border border-red-500/40 bg-red-500/10 p-2 text-red-300">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="flex w-full items-center justify-center gap-1.5 rounded bg-sky-600 px-3 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
        >
          <Sparkles className="h-3.5 w-3.5" />
          <span>{loading ? "Generation..." : "Generer panel de concepts"}</span>
        </button>
      </form>

      <div className="flex flex-col gap-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 text-xs lg:col-span-7">
        <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
          <h3 className="font-semibold text-zinc-100">Panel de variations & Validation</h3>
          {genResult && (
            <span className="font-mono text-[11px] text-zinc-400">
              {genResult.entity.entity_id} ({genResult.candidates.length} variations)
            </span>
          )}
        </div>

        {!genResult ? (
          <div className="flex flex-1 items-center justify-center rounded border border-dashed border-zinc-800 p-8 text-zinc-500">
            Generez un panel pour selectionner et valider la reference canonique 2D.
          </div>
        ) : (
          <>
            <div className="checkerboard-bg flex items-center justify-center overflow-hidden rounded border border-zinc-800 p-2">
              <img
                src={genResult.grid_data_url}
                alt="Panel de variations"
                className="max-h-80 object-contain"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {genResult.candidates.map((cand) => (
                  <button
                    key={cand.variation_id}
                    type="button"
                    onClick={() => setSelectedVar(cand.variation_id)}
                    className={`rounded border px-2.5 py-1 font-mono text-[11px] transition ${
                      selectedVar === cand.variation_id
                        ? "border-sky-500 bg-sky-500/20 text-sky-200"
                        : "border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-500"
                    }`}
                  >
                    {cand.variation_id}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void handleValidate()}
                  className="flex items-center gap-1 rounded bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  <Check className="h-3.5 w-3.5" />
                  <span>Valider {selectedVar}</span>
                </button>
                <button
                  type="button"
                  onClick={() => void onLoadEntity(genResult.entity.entity_id)}
                  className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-zinc-200 hover:border-sky-500"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Charger 3D</span>
                </button>
              </div>
            </div>

            {valResult && (
              <div className="flex items-center gap-4 rounded border border-emerald-500/30 bg-emerald-500/10 p-3">
                {valResult.face_preview_data_url && (
                  <img
                    src={valResult.face_preview_data_url}
                    alt="Face crop"
                    className="h-20 w-20 rounded border border-zinc-700 object-cover"
                  />
                )}
                <div className="space-y-1">
                  <div className="font-medium text-emerald-300">
                    Entite &quot;{valResult.entity.display_name}&quot; validee
                  </div>
                  <div className="font-mono text-[11px] text-zinc-300">
                    Ref canonique : {valResult.entity.canonical_refs.primary_image}
                  </div>
                  {valResult.entity.canonical_refs.face_crop_image && (
                    <div className="font-mono text-[11px] text-zinc-400">
                      Face crop : {valResult.entity.canonical_refs.face_crop_image}
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
