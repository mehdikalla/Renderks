import { useState, type FormEvent } from "react";
import { Download, Eye, Film, RefreshCw, Save } from "lucide-react";
import type {
  AIBackendType,
  BatchRerenderReport,
  CutoutModeType,
  FramingPreset,
  PassesPreviewResponse,
  RenderSceneResponse,
} from "../api/types";

interface RenderExportPanelProps {
  activeProjectId: string | null;
  activeFraming: FramingPreset;
  defaultAiBackend: AIBackendType;
  defaultCutoutMode: CutoutModeType;
  defaultFastDevRun: boolean;
  passesPreview: PassesPreviewResponse | null;
  onPreviewPasses: (framing: FramingPreset) => Promise<void>;
  onSaveScene: (payload: {
    scene_id: string;
    image_tag: string;
    framing: FramingPreset;
    prompt_delta: string;
    cutout_mode: CutoutModeType;
  }) => Promise<void>;
  onRenderAndExport: (payload: {
    scene_id: string;
    image_tag: string;
    framing: FramingPreset;
    prompt_delta: string;
    ai_backend: AIBackendType;
    cutout_mode: CutoutModeType;
    fast_dev_run: boolean;
  }) => Promise<RenderSceneResponse>;
  onRunBatch: (payload: {
    ai_backend: AIBackendType;
    cutout_mode: CutoutModeType;
    fast_dev_run: boolean;
  }) => Promise<BatchRerenderReport>;
}

export function RenderExportPanel({
  activeProjectId,
  activeFraming,
  defaultAiBackend,
  defaultCutoutMode,
  defaultFastDevRun,
  passesPreview,
  onPreviewPasses,
  onSaveScene,
  onRenderAndExport,
  onRunBatch,
}: RenderExportPanelProps) {
  const [sceneId, setSceneId] = useState("scene_01");
  const [imageTag, setImageTag] = useState("alice neutral");
  const [framing, setFraming] = useState<FramingPreset>(activeFraming);
  const [promptDelta, setPromptDelta] = useState("");
  const [aiBackend, setAiBackend] = useState<AIBackendType>(defaultAiBackend);
  const [cutoutMode, setCutoutMode] = useState<CutoutModeType>(defaultCutoutMode);
  const [fastDevRun, setFastDevRun] = useState(defaultFastDevRun);

  const [renderResult, setRenderResult] = useState<RenderSceneResponse | null>(null);
  const [batchReport, setBatchReport] = useState<BatchRerenderReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSave = async () => {
    if (!activeProjectId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onSaveScene({
        scene_id: sceneId.trim(),
        image_tag: imageTag.trim(),
        framing,
        prompt_delta: promptDelta.trim(),
        cutout_mode: cutoutMode,
      });
      setStatusMessage(`Scene '${sceneId.trim()}' sauvegardee en JSON.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur sauvegarde scene.");
    } finally {
      setBusy(false);
    }
  };

  const handleRender = async (e: FormEvent) => {
    e.preventDefault();
    if (!activeProjectId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await onRenderAndExport({
        scene_id: sceneId.trim(),
        image_tag: imageTag.trim(),
        framing,
        prompt_delta: promptDelta.trim(),
        ai_backend: aiBackend,
        cutout_mode: cutoutMode,
        fast_dev_run: fastDevRun,
      });
      setRenderResult(res);
      setStatusMessage(
        `Rendu '${res.render_result.backend_name}' termine en ${res.render_result.duration_sec.toFixed(2)}s.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur rendu & export.");
    } finally {
      setBusy(false);
    }
  };

  const handleBatch = async () => {
    if (!activeProjectId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const report = await onRunBatch({
        ai_backend: aiBackend,
        cutout_mode: cutoutMode,
        fast_dev_run: fastDevRun,
      });
      setBatchReport(report);
      setStatusMessage(
        `Batch Style v${report.style_version} : ${report.rendered_scene_ids.length} re-rendue(s), ${report.skipped_count} deja a jour.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur batch rerender.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid h-full grid-cols-1 gap-4 overflow-y-auto p-4 lg:grid-cols-12">
      <form
        onSubmit={handleRender}
        className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 text-xs lg:col-span-5"
      >
        <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
          <Film className="h-4 w-4 text-violet-400" />
          <h3 className="font-semibold text-zinc-100">Scene JSON, Rendu & Export Ren'Py</h3>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">ID Scene (slug)</label>
            <input
              type="text"
              required
              value={sceneId}
              onChange={(e) => setSceneId(e.target.value.toLowerCase())}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Image tag Ren'Py</label>
            <input
              type="text"
              required
              value={imageTag}
              onChange={(e) => setImageTag(e.target.value)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">Cadrage</label>
            <select
              value={framing}
              onChange={(e) => setFraming(e.target.value as FramingPreset)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
            >
              <option value="closeup">closeup</option>
              <option value="bust">bust</option>
              <option value="waist">waist</option>
              <option value="full_body">full_body</option>
              <option value="three_quarter">three_quarter</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Detourage</label>
            <select
              value={cutoutMode}
              onChange={(e) => setCutoutMode(e.target.value as CutoutModeType)}
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
            >
              <option value="solid_bg_matting">solid_bg_matting (fond uni - preserve cheveux)</option>
              <option value="trimap_matting">trimap_matting</option>
              <option value="alpha_3d_strict">alpha_3d_strict</option>
            </select>
          </div>
        </div>

        <div>
          <label className="mb-1 block text-zinc-400">Prompt delta scene (optionnel)</label>
          <textarea
            rows={2}
            value={promptDelta}
            onChange={(e) => setPromptDelta(e.target.value)}
            placeholder="warm rim light, smiling expression..."
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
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
              <option value="mock">mock (CPU)</option>
              <option value="gemini_image">gemini_image (Nano Banana 2.1 - API)</option>
              <option value="diffusers_sdxl">diffusers_sdxl (GPU)</option>
            </select>
          </div>
          <label className="flex items-end gap-2 pb-1.5 text-zinc-300">
            <input
              type="checkbox"
              checked={fastDevRun}
              onChange={(e) => setFastDevRun(e.target.checked)}
              className="accent-sky-500"
            />
            <span>fast_dev_run</span>
          </label>
        </div>

        {error && (
          <div className="rounded border border-red-500/40 bg-red-500/10 p-2 text-red-300">
            {error}
          </div>
        )}
        {statusMessage && (
          <div className="rounded border border-emerald-500/30 bg-emerald-500/10 p-2 text-emerald-300">
            {statusMessage}
          </div>
        )}

        <div className="grid grid-cols-2 gap-2 pt-1">
          <button
            type="button"
            disabled={!activeProjectId || busy}
            onClick={() => void handleSave()}
            className="flex items-center justify-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-zinc-200 hover:border-zinc-500 disabled:opacity-40"
          >
            <Save className="h-3.5 w-3.5" />
            <span>Sauver JSON</span>
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void onPreviewPasses(framing)}
            className="flex items-center justify-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-2 text-zinc-200 hover:border-sky-500 disabled:opacity-40"
          >
            <Eye className="h-3.5 w-3.5" />
            <span>Passes ModernGL</span>
          </button>
        </div>

        <button
          type="submit"
          disabled={!activeProjectId || busy}
          className="flex w-full items-center justify-center gap-1.5 rounded bg-violet-600 px-3 py-2 font-medium text-white hover:bg-violet-500 disabled:opacity-40"
        >
          <Download className="h-3.5 w-3.5" />
          <span>{busy ? "Traitement..." : "Rendre & Exporter Ren'Py"}</span>
        </button>

        <button
          type="button"
          disabled={!activeProjectId || busy}
          onClick={() => void handleBatch()}
          className="flex w-full items-center justify-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-amber-200 hover:bg-amber-500/20 disabled:opacity-40"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <span>Re-rendre scenes obsoletes (Batch)</span>
        </button>

        {batchReport && (
          <div className="rounded border border-zinc-800 bg-zinc-950 p-2 font-mono text-[11px] text-zinc-300">
            Re-rendues: {batchReport.rendered_scene_ids.join(", ") || "(aucune)"} | Ignorees:{" "}
            {batchReport.skipped_count}
          </div>
        )}
      </form>

      <div className="flex flex-col gap-3 rounded-lg border border-zinc-800 bg-zinc-900/60 p-4 text-xs lg:col-span-7">
        <div className="border-b border-zinc-800 pb-2 font-semibold text-zinc-100">
          Apercu Sprite Ren'Py & Passes 3D
        </div>

        {renderResult ? (
          <div className="space-y-3">
            <div className="checkerboard-bg flex items-center justify-center rounded border border-zinc-800 p-3">
              <img
                src={renderResult.preview_data_url}
                alt="Sprite Ren'Py RGBA"
                className="max-h-72 object-contain"
              />
            </div>
            <div>
              <div className="mb-1 text-[11px] font-medium text-zinc-400">
                Script genere (images_renderks.rpy)
              </div>
              <pre className="max-h-40 overflow-auto rounded border border-zinc-800 bg-zinc-950 p-2.5 font-mono text-[11px] text-emerald-300">
                {renderResult.rpy_text || "(vide)"}
              </pre>
            </div>
          </div>
        ) : passesPreview ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-[11px] text-zinc-400">
              <span>
                Planche 6 passes ModernGL ({passesPreview.width}x{passesPreview.height})
              </span>
              <span>
                {Object.keys(passesPreview.segmentation_palette).length} segments Color ID
              </span>
            </div>
            <div className="flex items-center justify-center rounded border border-zinc-800 bg-zinc-950 p-2">
              <img
                src={passesPreview.sheet_data_url}
                alt="Passes 3D"
                className="max-h-80 object-contain"
              />
            </div>
          </div>
        ) : (
          <div className="flex flex-1 items-center justify-center rounded border border-dashed border-zinc-800 p-8 text-zinc-500">
            Lancez un apercu Passes ModernGL ou un Rendu & Export Ren'Py pour visualiser le resultat.
          </div>
        )}
      </div>
    </div>
  );
}
