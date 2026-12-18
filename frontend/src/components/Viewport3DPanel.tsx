import { useEffect, useState } from "react";
import { AlertTriangle, Camera, CheckCircle2, Crosshair, Eye, Move3D, RotateCcw } from "lucide-react";
import type { FramingPreset, ViewportStateDTO } from "../api/types";
import { ThreeViewportCanvas } from "./ThreeViewportCanvas";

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
  const [selectedEffectorKey, setSelectedEffectorKey] = useState<string | null>(null);
  const [showMeshes, setShowMeshes] = useState(true);
  const [showWireframe, setShowWireframe] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showCom, setShowCom] = useState(true);
  const [showSockets, setShowSockets] = useState(true);
  const [showFrustum, setShowFrustum] = useState(true);
  const [snapCameraTrigger, setSnapCameraTrigger] = useState(0);

  useEffect(() => {
    if (!viewport) {
      return;
    }
    if (
      selectedEffectorKey !== null &&
      !viewport.effectors.some((eff) => eff.key === selectedEffectorKey)
    ) {
      setSelectedEffectorKey(null);
    }
  }, [viewport, selectedEffectorKey]);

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
          <button
            type="button"
            onClick={() => setSnapCameraTrigger((c) => c + 1)}
            className="ml-1 flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-sky-200 hover:border-sky-500"
            title="Cadrer la camera 3D sur la camera Ren'Py"
          >
            <Crosshair className="h-3 w-3" />
            <span>Vue Camera</span>
          </button>
        </div>

        <div className="flex items-center gap-1.5">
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

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-950 px-3 py-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-1">
          <Move3D className="mr-0.5 h-3.5 w-3.5 text-amber-400" />
          <span className="mr-1 text-zinc-400">Gizmo IK :</span>
          <button
            type="button"
            onClick={() => setSelectedEffectorKey(null)}
            className={`rounded border px-1.5 py-0.5 transition ${
              selectedEffectorKey === null
                ? "border-zinc-500 bg-zinc-800 text-zinc-100"
                : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Aucun
          </button>
          {viewport?.effectors.map((eff) => (
            <button
              key={eff.key}
              type="button"
              onClick={() => setSelectedEffectorKey(eff.key)}
              className={`rounded border px-1.5 py-0.5 font-mono transition ${
                selectedEffectorKey === eff.key
                  ? "border-amber-500 bg-amber-500/20 text-amber-200"
                  : eff.enabled
                    ? "border-sky-500/40 bg-sky-500/10 text-sky-300 hover:border-amber-400"
                    : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {eff.key}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-zinc-300">
          {(
            [
              { label: "Maillages", value: showMeshes, toggle: () => setShowMeshes((v) => !v) },
              { label: "Wire", value: showWireframe, toggle: () => setShowWireframe((v) => !v) },
              {
                label: "Squelette",
                value: showSkeleton,
                toggle: () => setShowSkeleton((v) => !v),
              },
              { label: "CoM", value: showCom, toggle: () => setShowCom((v) => !v) },
              { label: "Sockets", value: showSockets, toggle: () => setShowSockets((v) => !v) },
              { label: "Frustum", value: showFrustum, toggle: () => setShowFrustum((v) => !v) },
            ] as const
          ).map((item) => (
            <button
              key={item.label}
              type="button"
              onClick={item.toggle}
              className={`rounded border px-1.5 py-0.5 transition ${
                item.value
                  ? "border-zinc-600 bg-zinc-800 text-zinc-100"
                  : "border-zinc-800 bg-zinc-950 text-zinc-500 hover:text-zinc-300"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="relative min-h-0 flex-1 overflow-hidden">
        <ThreeViewportCanvas
          viewport={viewport}
          selectedEffectorKey={selectedEffectorKey}
          showMeshes={showMeshes}
          showWireframe={showWireframe}
          showSkeleton={showSkeleton}
          showCom={showCom}
          showSockets={showSockets}
          showFrustum={showFrustum}
          snapCameraTrigger={snapCameraTrigger}
          onSelectEffector={setSelectedEffectorKey}
          onSendAction={onSendAction}
        />

        {viewport && (
          <div className="pointer-events-none absolute top-2.5 left-3 rounded border border-zinc-800/80 bg-zinc-950/75 px-2.5 py-1 font-mono text-[10px] text-zinc-300 backdrop-blur-xs">
            {viewport.template_id} | {viewport.solver_name.toUpperCase()} |{" "}
            {viewport.meshes.length} maillages | Orbite: clic gauche, Zoom: molette, Pan: clic droit
          </div>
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
