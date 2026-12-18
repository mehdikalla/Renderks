import { useMemo, useState } from "react";
import { AlertTriangle, Camera, CheckCircle2, Eye, RotateCcw } from "lucide-react";
import type { FramingPreset, ViewportStateDTO } from "../api/types";

interface Viewport3DPanelProps {
  viewport: ViewportStateDTO | null;
  onSendAction: (action: string, payload?: Record<string, unknown>) => Promise<void>;
  onPreviewPasses: () => void;
}

const FRAMING_OPTIONS: Array<{ id: FramingPreset; label: string }> = [
  { id: "closeup", label: "Closeup" },
  { id: "bust", label: "Bust" },
  { id: "waist", label: "Waist" },
  { id: "full_body", label: "Full Body" },
  { id: "three_quarter", label: "3/4" },
];

export function Viewport3DPanel({
  viewport,
  onSendAction,
  onPreviewPasses,
}: Viewport3DPanelProps) {
  const [viewAxis, setViewAxis] = useState<"front" | "side">("front");

  const skeletonLines = useMemo(() => {
    if (!viewport) {
      return [];
    }
    const pts = viewport.skeleton_segments;
    const lines: Array<{
      x1: number;
      y1: number;
      x2: number;
      y2: number;
    }> = [];
    for (let i = 0; i + 5 < pts.length; i += 6) {
      const aH = viewAxis === "front" ? pts[i] : pts[i + 2];
      const aY = pts[i + 1];
      const bH = viewAxis === "front" ? pts[i + 3] : pts[i + 5];
      const bY = pts[i + 4];
      lines.push({ x1: aH, y1: aY, x2: bH, y2: bY });
    }
    return lines;
  }, [viewport, viewAxis]);

  const toSvg = (horiz: number, vertY: number): { cx: number; cy: number } => {
    const scale = 210;
    return {
      cx: 260 + horiz * scale,
      cy: 430 - vertY * scale,
    };
  };

  const comWorldPt = viewport
    ? toSvg(
        viewAxis === "front" ? viewport.com_world[0] : viewport.com_world[2],
        viewport.com_world[1],
      )
    : null;
  const comFloorPt = viewport
    ? toSvg(
        viewAxis === "front" ? viewport.com_floor[0] : viewport.com_floor[2],
        viewport.com_floor[1],
      )
    : null;

  return (
    <div className="flex h-full flex-col bg-zinc-950">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/60 px-3 py-2">
        <div className="flex flex-wrap items-center gap-1">
          <Camera className="mr-1 h-3.5 w-3.5 text-sky-400" />
          {FRAMING_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => void onSendAction("set_framing", { framing: opt.id })}
              className={`rounded border px-2 py-0.5 text-[11px] transition ${
                viewport?.active_framing === opt.id
                  ? "border-sky-500 bg-sky-500/20 text-sky-200"
                  : "border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-500"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setViewAxis((v) => (v === "front" ? "side" : "front"))}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-zinc-200 hover:border-zinc-500"
          >
            {viewAxis === "front" ? "Vue Face (X/Y)" : "Vue Profil (Z/Y)"}
          </button>
          <button
            type="button"
            onClick={() => void onSendAction("reset_pose")}
            className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-zinc-200 hover:border-zinc-500"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            onClick={onPreviewPasses}
            className="flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[11px] text-emerald-200 hover:bg-emerald-500/25"
          >
            <Eye className="h-3 w-3" />
            <span>Passes 3D</span>
          </button>
        </div>
      </div>

      <div className="relative flex flex-1 items-center justify-center overflow-hidden p-4">
        {!viewport ? (
          <div className="text-xs text-zinc-500">Chargement du viewport 3D...</div>
        ) : (
          <svg
            viewBox="0 0 520 460"
            className="h-full max-h-[520px] w-full max-w-[560px] rounded-lg border border-zinc-800 bg-zinc-900/50"
          >
            <line x1="20" y1="430" x2="500" y2="430" stroke="#3f3f46" strokeWidth="1.5" />
            <line
              x1="260"
              y1="20"
              x2="260"
              y2="445"
              stroke="#27272a"
              strokeDasharray="4 4"
              strokeWidth="1"
            />

            {skeletonLines.map((seg, idx) => {
              const p1 = toSvg(seg.x1, seg.y1);
              const p2 = toSvg(seg.x2, seg.y2);
              return (
                <g key={idx}>
                  <line
                    x1={p1.cx}
                    y1={p1.cy}
                    x2={p2.cx}
                    y2={p2.cy}
                    stroke="#eab308"
                    strokeWidth="3.5"
                    strokeLinecap="round"
                  />
                  <circle cx={p1.cx} cy={p1.cy} r="3.5" fill="#f4f4f5" />
                  <circle cx={p2.cx} cy={p2.cy} r="3.5" fill="#f4f4f5" />
                </g>
              );
            })}

            {comWorldPt && comFloorPt && (
              <g>
                <line
                  x1={comWorldPt.cx}
                  y1={comWorldPt.cy}
                  x2={comFloorPt.cx}
                  y2={comFloorPt.cy}
                  stroke={viewport.is_balanced ? "#22c55e" : "#ef4444"}
                  strokeDasharray="4 3"
                  strokeWidth="1.5"
                />
                <circle
                  cx={comWorldPt.cx}
                  cy={comWorldPt.cy}
                  r="6"
                  fill={viewport.is_balanced ? "#22c55e" : "#ef4444"}
                />
                <circle
                  cx={comFloorPt.cx}
                  cy={comFloorPt.cy}
                  r="5"
                  fill="none"
                  stroke={viewport.is_balanced ? "#22c55e" : "#ef4444"}
                  strokeWidth="2"
                />
              </g>
            )}

            {viewport.effectors.map((eff) => {
              const hCoord =
                viewAxis === "front" ? eff.target_position[0] : eff.target_position[2];
              const pt = toSvg(hCoord, eff.target_position[1]);
              return (
                <g key={eff.key}>
                  <circle
                    cx={pt.cx}
                    cy={pt.cy}
                    r={eff.enabled ? 7 : 5}
                    fill={eff.enabled ? "#38bdf8" : "#52525b"}
                    fillOpacity={eff.enabled ? 0.35 : 0.25}
                    stroke={eff.enabled ? "#38bdf8" : "#71717a"}
                    strokeWidth="1.5"
                  />
                  <text
                    x={pt.cx + 9}
                    y={pt.cy + 3}
                    fill={eff.enabled ? "#bae6fd" : "#71717a"}
                    fontSize="10"
                    fontFamily="monospace"
                  >
                    {eff.key}
                  </text>
                </g>
              );
            })}

            <text x="14" y="22" fill="#a1a1aa" fontSize="11" fontFamily="monospace">
              Template: {viewport.template_id} | Solveur: {viewport.solver_name.toUpperCase()} |
              Maillages: {viewport.meshes.length}
            </text>
            <text x="14" y="38" fill="#71717a" fontSize="10" fontFamily="monospace">
              Cadrage: {viewport.active_framing} | Vue orthographique temps reel (Three.js 3D en Etape 4)
            </text>
          </svg>
        )}
      </div>

      {viewport && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-900/60 px-3 py-1.5 text-xs">
          <div className="flex items-center gap-2">
            {viewport.is_balanced && viewport.issues.length === 0 ? (
              <span className="flex items-center gap-1 text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>Equilibre et heuristiques conformes</span>
              </span>
            ) : (
              <span className="flex items-center gap-1 text-amber-300">
                <AlertTriangle className="h-3.5 w-3.5" />
                <span>
                  {viewport.issues.length} alerte(s) physique(s) | Equilibre:{" "}
                  {viewport.is_balanced ? "OK" : "Deporte"}
                </span>
              </span>
            )}
          </div>
          <span className="font-mono text-[11px] text-zinc-400">
            Entite: {viewport.active_entity_id ?? "(aucune)"} | Scene:{" "}
            {viewport.active_scene_id ?? "(brouillon)"}
          </span>
        </div>
      )}
    </div>
  );
}
