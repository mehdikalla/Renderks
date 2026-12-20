import { useEffect, useState, type FormEvent } from "react";
import { CheckCircle2, Key, Plug, Save, Settings, ShieldAlert, Trash2, X } from "lucide-react";
import type {
  AIBackendType,
  AppSettingsUpdate,
  AppSettingsView,
  ConnectionTestResult,
  CutoutModeType,
  IKSolverType,
  ImageFormatType,
  IntentCompilerType,
  LLMProviderType,
  SchedulerType,
} from "../api/types";

interface SettingsModalProps {
  open: boolean;
  settings: AppSettingsView | null;
  onClose: () => void;
  onSave: (patch: AppSettingsUpdate) => Promise<void>;
  onTestConnection: (params: {
    provider?: LLMProviderType;
    model?: string;
    base_url?: string | null;
  }) => Promise<ConnectionTestResult>;
}

type SettingsTab = "llm" | "secrets" | "render";

export function SettingsModal({
  open,
  settings,
  onClose,
  onSave,
  onTestConnection,
}: SettingsModalProps) {
  const [tab, setTab] = useState<SettingsTab>("llm");
  const [intentCompiler, setIntentCompiler] = useState<IntentCompilerType>("rule");
  const [llmProvider, setLlmProvider] = useState<LLMProviderType>("openai");
  const [llmModel, setLlmModel] = useState("gpt-4o-mini");
  const [llmBaseUrl, setLlmBaseUrl] = useState("");
  const [geminiModel, setGeminiModel] = useState("gemini-2.5-flash");
  const [apiTimeoutS, setApiTimeoutS] = useState(30);

  const [aiBackend, setAiBackend] = useState<AIBackendType>("mock");
  const [baseModelId, setBaseModelId] = useState("stabilityai/stable-diffusion-xl-base-1.0");
  const [vaeId, setVaeId] = useState("madebyollin/sdxl-vae-fp16-fix");
  const [sdxlScheduler, setSdxlScheduler] = useState<SchedulerType>("euler_a");
  const [clipSkip, setClipSkip] = useState(2);
  const [enableFaceDetailer, setEnableFaceDetailer] = useState(true);
  const [hiresFixEnabled, setHiresFixEnabled] = useState(false);
  const [hiresFixScale, setHiresFixScale] = useState(1.5);
  const [hiresFixDenoise, setHiresFixDenoise] = useState(0.32);
  const [geminiImageModel, setGeminiImageModel] = useState("gemini-nano-banana-2.1");
  const [fastDevRun, setFastDevRun] = useState(true);
  const [cutoutMode, setCutoutMode] = useState<CutoutModeType>("trimap_matting");
  const [renderWidth, setRenderWidth] = useState(1024);
  const [renderHeight, setRenderHeight] = useState(1024);
  const [steps, setSteps] = useState(28);
  const [cfgScale, setCfgScale] = useState(6.5);
  const [ikSolver, setIkSolver] = useState<IKSolverType>("dls");
  const [imageFormat, setImageFormat] = useState<ImageFormatType>("webp");
  const [canvasWidth, setCanvasWidth] = useState(1920);
  const [canvasHeight, setCanvasHeight] = useState(1080);

  const [secretInputs, setSecretInputs] = useState<Record<string, string>>({});
  const [clearSecrets, setClearSecrets] = useState<Record<string, boolean>>({});
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ConnectionTestResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !settings) {
      return;
    }
    setIntentCompiler(settings.intent_compiler);
    setLlmProvider(settings.llm_provider);
    setLlmModel(settings.llm_model);
    setLlmBaseUrl(settings.llm_base_url ?? "");
    setGeminiModel(settings.gemini_model);
    setApiTimeoutS(settings.api_timeout_s);
    setAiBackend(settings.ai_backend);
    setBaseModelId(settings.base_model_id);
    setVaeId(settings.vae_id ?? "");
    setSdxlScheduler(settings.sdxl_scheduler);
    setClipSkip(settings.clip_skip);
    setEnableFaceDetailer(settings.enable_face_detailer);
    setHiresFixEnabled(settings.hires_fix_enabled);
    setHiresFixScale(settings.hires_fix_scale);
    setHiresFixDenoise(settings.hires_fix_denoise);
    setGeminiImageModel(settings.gemini_image_model);
    setFastDevRun(settings.fast_dev_run);
    setCutoutMode(settings.cutout_mode);
    setRenderWidth(settings.render_width);
    setRenderHeight(settings.render_height);
    setSteps(settings.num_inference_steps);
    setCfgScale(settings.guidance_scale);
    setIkSolver(settings.ik_solver);
    setImageFormat(settings.image_format);
    setCanvasWidth(settings.canvas_width);
    setCanvasHeight(settings.canvas_height);
    setSecretInputs({});
    setClearSecrets({});
    setTestResult(null);
    setError(null);
  }, [open, settings]);

  if (!open || !settings) {
    return null;
  }

  const buildPatch = (): AppSettingsUpdate => {
    const secretsPatch: Record<string, string | null> = {};
    for (const sec of settings.secrets) {
      if (clearSecrets[sec.name]) {
        secretsPatch[sec.name] = "";
      } else if ((secretInputs[sec.name] ?? "").trim()) {
        secretsPatch[sec.name] = secretInputs[sec.name].trim();
      }
    }

    return {
      intent_compiler: intentCompiler,
      llm_provider: llmProvider,
      llm_model: llmModel.trim(),
      llm_base_url: llmBaseUrl.trim() ? llmBaseUrl.trim() : null,
      gemini_model: geminiModel.trim(),
      api_timeout_s: apiTimeoutS,
      ai_backend: aiBackend,
      base_model_id: baseModelId.trim(),
      vae_id: vaeId.trim() ? vaeId.trim() : null,
      sdxl_scheduler: sdxlScheduler,
      clip_skip: clipSkip,
      enable_face_detailer: enableFaceDetailer,
      hires_fix_enabled: hiresFixEnabled,
      hires_fix_scale: hiresFixScale,
      hires_fix_denoise: hiresFixDenoise,
      gemini_image_model: geminiImageModel.trim(),
      fast_dev_run: fastDevRun,
      cutout_mode: cutoutMode,
      render_width: renderWidth,
      render_height: renderHeight,
      num_inference_steps: steps,
      guidance_scale: cfgScale,
      ik_solver: ikSolver,
      image_format: imageFormat,
      canvas_width: canvasWidth,
      canvas_height: canvasHeight,
      secrets: secretsPatch,
    };
  };

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await onSave(buildPatch());
      setSecretInputs({});
      setClearSecrets({});
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur sauvegarde parametres.");
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setError(null);
    try {
      await onSave(buildPatch());
      setSecretInputs({});
      setClearSecrets({});
      const res = await onTestConnection({
        provider: llmProvider,
        model: llmProvider === "gemini" ? geminiModel.trim() : llmModel.trim(),
        base_url: llmBaseUrl.trim() ? llmBaseUrl.trim() : null,
      });
      setTestResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur test connexion.");
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
      <div className="flex max-h-[90vh] w-full max-w-2xl flex-col rounded-lg border border-zinc-700 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <Settings className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-zinc-100">
              Parametres API, Secrets (.env) & Rendu
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex border-b border-zinc-800 bg-zinc-950/60 px-4 text-xs">
          {(
            [
              { id: "llm", label: "API & Chat LLM" },
              { id: "secrets", label: "Cles secretes (.env)" },
              { id: "render", label: "Rendu IA & Ren'Py" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`border-b-2 px-3 py-2 font-medium transition ${
                tab === item.id
                  ? "border-sky-500 text-sky-300"
                  : "border-transparent text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <form onSubmit={handleSave} className="flex flex-1 flex-col overflow-hidden text-xs">
          <div className="flex-1 space-y-3 overflow-y-auto p-4">
            {tab === "llm" && (
              <>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Mode IntentCompiler</label>
                    <select
                      value={intentCompiler}
                      onChange={(e) => setIntentCompiler(e.target.value as IntentCompilerType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                    >
                      <option value="rule">rule (deterministe offline)</option>
                      <option value="llm">llm (API externe)</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Fournisseur API LLM</label>
                    <select
                      value={llmProvider}
                      onChange={(e) => setLlmProvider(e.target.value as LLMProviderType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                    >
                      <option value="openai">openai (ou compatible)</option>
                      <option value="gemini">gemini</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Modele OpenAI / Compatible</label>
                    <input
                      type="text"
                      value={llmModel}
                      onChange={(e) => setLlmModel(e.target.value)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Modele Gemini</label>
                    <input
                      type="text"
                      value={geminiModel}
                      onChange={(e) => setGeminiModel(e.target.value)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div className="col-span-2">
                    <label className="mb-1 block text-zinc-400">
                      Base URL personnalisee (OpenRouter, Ollama, vLLM...)
                    </label>
                    <input
                      type="text"
                      value={llmBaseUrl}
                      onChange={(e) => setLlmBaseUrl(e.target.value)}
                      placeholder="https://api.openai.com/v1 (defaut)"
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Timeout API (s)</label>
                    <input
                      type="number"
                      min={1}
                      max={180}
                      value={apiTimeoutS}
                      onChange={(e) => setApiTimeoutS(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950 p-3">
                  <span className="text-zinc-400">
                    Enregistre d'abord les changements et teste le endpoint configure.
                  </span>
                  <button
                    type="button"
                    disabled={testing}
                    onClick={() => void handleTest()}
                    className="flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
                  >
                    <Plug className="h-3.5 w-3.5" />
                    <span>{testing ? "Test..." : "Tester la connexion"}</span>
                  </button>
                </div>

                {testResult && (
                  <div
                    className={`flex items-start gap-2 rounded border p-3 ${
                      testResult.ok
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                        : "border-red-500/40 bg-red-500/10 text-red-200"
                    }`}
                  >
                    {testResult.ok ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                    ) : (
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                    )}
                    <div>
                      <div className="font-semibold">
                        {testResult.provider} / {testResult.model}
                      </div>
                      <div>{testResult.detail}</div>
                    </div>
                  </div>
                )}
              </>
            )}

            {tab === "secrets" && (
              <div className="space-y-3">
                <div className="rounded border border-zinc-800 bg-zinc-950 p-2.5 text-zinc-400">
                  Les cles sont stockees localement dans <code className="text-zinc-200">.env</code>{" "}
                  (mode 0600, ignore par Git) et ne sont jamais renvoyees en clair au navigateur.
                </div>

                {settings.secrets.map((sec) => (
                  <div
                    key={sec.name}
                    className="rounded border border-zinc-800 bg-zinc-950/70 p-3"
                  >
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="flex items-center gap-1.5 font-mono font-semibold text-zinc-200">
                        <Key className="h-3.5 w-3.5 text-amber-300" />
                        {sec.name}
                      </span>
                      <div className="flex items-center gap-2">
                        {sec.configured && !clearSecrets[sec.name] ? (
                          <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                            {sec.masked_preview ?? "configuree"}
                          </span>
                        ) : (
                          <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400">
                            {clearSecrets[sec.name] ? "sera effacee" : "non configuree"}
                          </span>
                        )}
                        {sec.configured && (
                          <button
                            type="button"
                            onClick={() =>
                              setClearSecrets((prev) => ({
                                ...prev,
                                [sec.name]: !prev[sec.name],
                              }))
                            }
                            className="rounded border border-zinc-700 p-1 text-zinc-400 hover:text-red-400"
                            title="Effacer cette cle"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="password"
                      autoComplete="off"
                      value={secretInputs[sec.name] ?? ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        setSecretInputs((prev) => ({ ...prev, [sec.name]: val }));
                        if (val.trim()) {
                          setClearSecrets((prev) => ({ ...prev, [sec.name]: false }));
                        }
                      }}
                      placeholder="Saisir une nouvelle cle pour remplacer..."
                      className="w-full rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-zinc-100 outline-none focus:border-sky-500"
                    />
                  </div>
                ))}
              </div>
            )}

            {tab === "render" && (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Backend artistique par defaut</label>
                    <select
                      value={aiBackend}
                      onChange={(e) => setAiBackend(e.target.value as AIBackendType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                    >
                      <option value="mock">mock (CPU)</option>
                      <option value="gemini_image">gemini_image (Nano Banana 2.1 - API)</option>
                      <option value="diffusers_sdxl">diffusers_sdxl (GPU / Vast.ai)</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Mode detourage</label>
                    <select
                      value={cutoutMode}
                      onChange={(e) => setCutoutMode(e.target.value as CutoutModeType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                    >
                      <option value="solid_bg_matting">
                        solid_bg_matting (fond uni - preserve cheveux)
                      </option>
                      <option value="trimap_matting">trimap_matting</option>
                      <option value="alpha_3d_strict">alpha_3d_strict</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label className="mb-1 block text-zinc-400">
                    Modele SDXL (ID HuggingFace ou chemin .safetensors local)
                  </label>
                  <input
                    type="text"
                    value={baseModelId}
                    onChange={(e) => setBaseModelId(e.target.value)}
                    placeholder="/workspace/models/pony_cartoon.safetensors"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                  />
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div className="col-span-2">
                    <label className="mb-1 block text-zinc-400">
                      VAE SDXL (vide pour VAE integre)
                    </label>
                    <input
                      type="text"
                      value={vaeId}
                      onChange={(e) => setVaeId(e.target.value)}
                      placeholder="madebyollin/sdxl-vae-fp16-fix"
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">CLIP Skip</label>
                    <input
                      type="number"
                      min={1}
                      max={4}
                      value={clipSkip}
                      onChange={(e) => setClipSkip(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Scheduler SDXL</label>
                    <select
                      value={sdxlScheduler}
                      onChange={(e) => setSdxlScheduler(e.target.value as SchedulerType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
                    >
                      <option value="euler_a">euler_a (Cartoon/Anime)</option>
                      <option value="dpmpp_2m_karras">dpmpp_2m_karras</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Hires Scale</label>
                    <input
                      type="number"
                      min={1}
                      max={2}
                      step={0.1}
                      value={hiresFixScale}
                      onChange={(e) => setHiresFixScale(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Hires Denoise</label>
                    <input
                      type="number"
                      min={0.05}
                      max={0.85}
                      step={0.02}
                      value={hiresFixDenoise}
                      onChange={(e) => setHiresFixDenoise(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap gap-4 text-zinc-300">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={enableFaceDetailer}
                      onChange={(e) => setEnableFaceDetailer(e.target.checked)}
                      className="accent-sky-500"
                    />
                    <span>Face Detailer (segmentation tete)</span>
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={hiresFixEnabled}
                      onChange={(e) => setHiresFixEnabled(e.target.checked)}
                      className="accent-sky-500"
                    />
                    <span>Hires-Fix (passe img2img)</span>
                  </label>
                </div>

                <div>
                  <label className="mb-1 block text-zinc-400">
                    Modele Image Gemini (API Interactions)
                  </label>
                  <input
                    type="text"
                    value={geminiImageModel}
                    onChange={(e) => setGeminiImageModel(e.target.value)}
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
                  />
                </div>

                <label className="flex items-center gap-2 text-zinc-300">
                  <input
                    type="checkbox"
                    checked={fastDevRun}
                    onChange={(e) => setFastDevRun(e.target.checked)}
                    className="accent-sky-500"
                  />
                  <span>Activer fast_dev_run par defaut (mode test CPU)</span>
                </label>

                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Solveur IK defaut</label>
                    <select
                      value={ikSolver}
                      onChange={(e) => setIkSolver(e.target.value as IKSolverType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
                    >
                      <option value="dls">dls</option>
                      <option value="fabrik">fabrik</option>
                      <option value="ccd">ccd</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Largeur passes (px)</label>
                    <input
                      type="number"
                      min={64}
                      step={64}
                      value={renderWidth}
                      onChange={(e) => setRenderWidth(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Hauteur passes (px)</label>
                    <input
                      type="number"
                      min={64}
                      step={64}
                      value={renderHeight}
                      onChange={(e) => setRenderHeight(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Steps SDXL</label>
                    <input
                      type="number"
                      min={1}
                      value={steps}
                      onChange={(e) => setSteps(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">CFG Scale</label>
                    <input
                      type="number"
                      min={0}
                      step={0.5}
                      value={cfgScale}
                      onChange={(e) => setCfgScale(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Format sprites Ren'Py</label>
                    <select
                      value={imageFormat}
                      onChange={(e) => setImageFormat(e.target.value as ImageFormatType)}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
                    >
                      <option value="webp">webp</option>
                      <option value="png">png</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-zinc-400">Canvas Ren'Py (L px)</label>
                    <input
                      type="number"
                      min={64}
                      value={canvasWidth}
                      onChange={(e) => setCanvasWidth(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-zinc-400">Canvas Ren'Py (H px)</label>
                    <input
                      type="number"
                      min={64}
                      value={canvasHeight}
                      onChange={(e) => setCanvasHeight(Number(e.target.value))}
                      className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
                    />
                  </div>
                </div>
              </div>
            )}

            {error && (
              <div className="rounded border border-red-500/40 bg-red-500/10 p-2 text-red-300">
                {error}
              </div>
            )}
          </div>

          <div className="flex justify-end gap-2 border-t border-zinc-800 px-4 py-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-zinc-300 hover:bg-zinc-800"
            >
              Fermer
            </button>
            <button
              type="submit"
              disabled={saving}
              className="flex items-center gap-1.5 rounded bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              <span>{saving ? "Enregistrement..." : "Sauvegarder"}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
