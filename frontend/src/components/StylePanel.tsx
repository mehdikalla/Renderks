import { useEffect, useState, type FormEvent } from "react";
import { Palette, Save } from "lucide-react";
import type { AIBackendType, ProjectSchema, UpdateStyleRequest } from "../api/types";

interface StylePanelProps {
  project: ProjectSchema | null;
  onSaveStyle: (projectId: string, patch: UpdateStyleRequest) => Promise<void>;
}

interface StylePresetDef {
  id: string;
  label: string;
  positive: string;
  negative: string;
  steps: number;
  cfg: number;
  sampler: string;
  backend: AIBackendType;
}

const STYLE_PRESETS: StylePresetDef[] = [
  {
    id: "western_cartoon_vn",
    label: "Western Cartoon VN",
    positive:
      "score_9, score_8_up, score_7_up, western comic, cartoon cel shading, bold black lineart, flat 2-tone shading, clean vibrant colors, expressive proportions, adult character",
    negative:
      "score_6, score_5, score_4, 3d render, photorealistic, blurry, muddy shading, extra fingers, bad anatomy, watermark, text",
    steps: 28,
    cfg: 6.0,
    sampler: "euler_a",
    backend: "diffusers_sdxl",
  },
  {
    id: "anime_vn",
    label: "Anime VN",
    positive:
      "masterpiece, best quality, visual novel sprite, anime cel shading, crisp lineart, vibrant eyes, clean flat coloring, studio lighting",
    negative:
      "lowres, bad anatomy, bad hands, blurry, 3d render, realistic skin, watermark, text",
    steps: 28,
    cfg: 6.5,
    sampler: "euler_a",
    backend: "diffusers_sdxl",
  },
  {
    id: "semi_realistic_vn",
    label: "Semi-Realiste VN",
    positive:
      "masterpiece, best quality, semi-realistic digital painting, soft shading, detailed lighting, sharp eyes, rich fabric textures, visual novel character portrait",
    negative:
      "lowres, bad anatomy, bad hands, cartoon outline, flat colors, blurry, watermark, text",
    steps: 32,
    cfg: 5.5,
    sampler: "dpmpp_2m_karras",
    backend: "diffusers_sdxl",
  },
];

export function StylePanel({ project, onSaveStyle }: StylePanelProps) {
  const [positivePrompt, setPositivePrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [ipWeight, setIpWeight] = useState(0.65);
  const [loraPath, setLoraPath] = useState("");
  const [loraWeight, setLoraWeight] = useState(0.75);
  const [defaultBackend, setDefaultBackend] = useState<AIBackendType>("diffusers_sdxl");
  const [defaultSteps, setDefaultSteps] = useState(28);
  const [defaultCfg, setDefaultCfg] = useState(6.5);
  const [defaultSampler, setDefaultSampler] = useState("dpmpp_2m_sde");

  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!project) {
      return;
    }
    const st = project.global_style;
    setPositivePrompt(st.positive_prompt);
    setNegativePrompt(st.negative_prompt);
    setIpWeight(st.ip_adapter_style_weight);
    setLoraPath(st.lora_path ?? "");
    setLoraWeight(st.lora_weight);
    setDefaultBackend(st.default_ai_backend);
    setDefaultSteps(st.default_steps);
    setDefaultCfg(st.default_cfg);
    setDefaultSampler(st.default_sampler);
    setNotice(null);
    setError(null);
  }, [project]);

  if (!project) {
    return (
      <div className="p-4 text-xs text-zinc-500">
        Ouvrez ou creez un projet pour editer son style artistique global.
      </div>
    );
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setNotice(null);
    setError(null);
    try {
      await onSaveStyle(project.project_id, {
        positive_prompt: positivePrompt.trim(),
        negative_prompt: negativePrompt.trim(),
        ip_adapter_style_weight: ipWeight,
        lora_path: loraPath.trim() ? loraPath.trim() : null,
        lora_weight: loraWeight,
        default_ai_backend: defaultBackend,
        default_steps: defaultSteps,
        default_cfg: defaultCfg,
        default_sampler: defaultSampler.trim(),
      });
      setNotice("Style global enregistre (les scenes existantes sont marquees si besoin).");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur sauvegarde style.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="h-full space-y-3 overflow-y-auto p-3 text-xs">
      <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
        <div className="flex items-center gap-1.5 font-semibold text-zinc-100">
          <Palette className="h-3.5 w-3.5 text-amber-300" />
          <span>Style Global Projet</span>
        </div>
        <span className="font-mono text-[11px] text-zinc-400">
          v{project.global_style.style_version}
        </span>
      </div>

      <div className="space-y-1.5">
        <label className="block text-zinc-400">Presets de style (1 clic)</label>
        <div className="grid grid-cols-1 gap-1.5">
          {STYLE_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => {
                setPositivePrompt(preset.positive);
                setNegativePrompt(preset.negative);
                setDefaultSteps(preset.steps);
                setDefaultCfg(preset.cfg);
                setDefaultSampler(preset.sampler);
                setDefaultBackend(preset.backend);
                setNotice(`Preset "${preset.label}" applique. Cliquez sur Enregistrer pour valider.`);
              }}
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-left text-[11px] text-zinc-200 transition hover:border-amber-400/60 hover:bg-zinc-900"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div>
        <label className="mb-1 block text-zinc-400">Prompt positif global</label>
        <textarea
          rows={3}
          value={positivePrompt}
          onChange={(e) => setPositivePrompt(e.target.value)}
          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
        />
      </div>

      <div>
        <label className="mb-1 block text-zinc-400">Prompt negatif global</label>
        <textarea
          rows={3}
          value={negativePrompt}
          onChange={(e) => setNegativePrompt(e.target.value)}
          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
        />
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div>
          <label className="mb-1 block text-zinc-400">
            IP-Adapter Style ({ipWeight.toFixed(2)})
          </label>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={ipWeight}
            onChange={(e) => setIpWeight(Number(e.target.value))}
            className="w-full accent-sky-500"
          />
        </div>
        <div>
          <label className="mb-1 block text-zinc-400">Poids LoRA ({loraWeight.toFixed(2)})</label>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={loraWeight}
            onChange={(e) => setLoraWeight(Number(e.target.value))}
            className="w-full accent-sky-500"
          />
        </div>
      </div>

      <div>
        <label className="mb-1 block text-zinc-400">Chemin / ID LoRA (optionnel)</label>
        <input
          type="text"
          value={loraPath}
          onChange={(e) => setLoraPath(e.target.value)}
          placeholder="ex: ./loras/mon_style.safetensors"
          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-zinc-100"
        />
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div>
          <label className="mb-1 block text-zinc-400">Backend par defaut</label>
          <select
            value={defaultBackend}
            onChange={(e) => setDefaultBackend(e.target.value as AIBackendType)}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
          >
            <option value="diffusers_sdxl">diffusers_sdxl</option>
            <option value="gemini_image">gemini_image (Nano Banana 2.1)</option>
            <option value="mock">mock</option>
          </select>
        </div>
        <div>
          <label className="mb-1 block text-zinc-400">Sampler</label>
          <input
            type="text"
            value={defaultSampler}
            onChange={(e) => setDefaultSampler(e.target.value)}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
          />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <div>
          <label className="mb-1 block text-zinc-400">Steps</label>
          <input
            type="number"
            min={1}
            max={100}
            value={defaultSteps}
            onChange={(e) => setDefaultSteps(Number(e.target.value))}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
          />
        </div>
        <div>
          <label className="mb-1 block text-zinc-400">Guidance (CFG)</label>
          <input
            type="number"
            min={0}
            max={20}
            step={0.5}
            value={defaultCfg}
            onChange={(e) => setDefaultCfg(Number(e.target.value))}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
          />
        </div>
      </div>

      {error && (
        <div className="rounded border border-red-500/40 bg-red-500/10 p-2 text-red-300">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded border border-emerald-500/30 bg-emerald-500/10 p-2 text-emerald-300">
          {notice}
        </div>
      )}

      <button
        type="submit"
        disabled={saving}
        className="flex w-full items-center justify-center gap-1.5 rounded bg-sky-600 px-3 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
      >
        <Save className="h-3.5 w-3.5" />
        <span>{saving ? "Enregistrement..." : "Enregistrer le style global"}</span>
      </button>
    </form>
  );
}
