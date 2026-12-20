import { useEffect, useState } from "react";
import { Activity, Sliders } from "lucide-react";
import type { ViewportStateDTO } from "../api/types";

interface InspectorPanelProps {
  viewport: ViewportStateDTO | null;
  onSendAction: (action: string, payload?: Record<string, unknown>) => Promise<void>;
}

export function InspectorPanel({ viewport, onSendAction }: InspectorPanelProps) {
  const [fkNode, setFkNode] = useState("spine_lower");
  const [fkRx, setFkRx] = useState(0);
  const [fkRy, setFkRy] = useState(0);
  const [fkRz, setFkRz] = useState(0);
  const [fkClamp, setFkClamp] = useState(true);

  useEffect(() => {
    if (viewport && viewport.movable_nodes.length > 0) {
      if (!viewport.movable_nodes.includes(fkNode)) {
        setFkNode(viewport.movable_nodes[0]);
      }
    }
  }, [viewport, fkNode]);

  if (!viewport) {
    return (
      <div className="p-4 text-xs text-zinc-500">En attente de l'etat du viewport 3D...</div>
    );
  }

  const applyFk = (rx: number, ry: number, rz: number, clampVal: boolean) => {
    void onSendAction("set_fk", {
      node_id: fkNode,
      rx_deg: rx,
      ry_deg: ry,
      rz_deg: rz,
      clamp: clampVal,
    });
  };

  return (
    <div className="h-full space-y-4 overflow-y-auto p-3 text-xs">
      <section className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
        <div className="flex items-center gap-1.5 font-semibold text-zinc-200">
          <Sliders className="h-3.5 w-3.5 text-sky-400" />
          <span>Template & Morphologie</span>
        </div>

        <div>
          <label className="mb-1 block text-zinc-400">Template rig</label>
          <select
            value={viewport.template_id}
            onChange={(e) => void onSendAction("load_template", { template_id: e.target.value })}
            className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
          >
            <option value="humanoid_anime">humanoid_anime</option>
            <option value="humanoid_cartoon">humanoid_cartoon</option>
            <option value="humanoid_realistic">humanoid_realistic</option>
            <option value="prop_articulated">prop_articulated</option>
            <option value="prop_rigid">prop_rigid</option>
            <option value="decor_stage">decor_stage</option>
          </select>
        </div>

        <div>
          <label className="mb-1 block text-zinc-400">
            Taille ({viewport.morphology.height_m.toFixed(2)} m)
          </label>
          <input
            type="range"
            min={0.8}
            max={2.2}
            step={0.02}
            value={viewport.morphology.height_m}
            onChange={(e) =>
              void onSendAction("update_morphology", { height_m: Number(e.target.value) })
            }
            className="w-full accent-sky-500"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-zinc-400">Tenue</label>
            <select
              value={viewport.morphology.outfit_silhouette_preset}
              onChange={(e) =>
                void onSendAction("update_morphology", {
                  outfit_silhouette_preset: e.target.value,
                })
              }
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
            >
              <option value="none">none (nu)</option>
              <option value="trench_coat">trench_coat</option>
              <option value="skirt">skirt</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-zinc-400">Coiffure</label>
            <select
              value={viewport.morphology.hair_volume_preset}
              onChange={(e) =>
                void onSendAction("update_morphology", { hair_volume_preset: e.target.value })
              }
              className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
            >
              <option value="short_layered">short_layered</option>
              <option value="bob_short">bob_short</option>
              <option value="long_back">long_back</option>
              <option value="none">none</option>
            </select>
          </div>
        </div>

        <label className="flex items-center gap-2 text-zinc-300">
          <input
            type="checkbox"
            checked={viewport.attach_prop_enabled}
            onChange={(e) =>
              void onSendAction("set_attach_prop", { enabled: e.target.checked })
            }
            className="accent-sky-500"
          />
          <span>Attacher accessoire (hand_r_grip)</span>
        </label>
      </section>

      <section className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-zinc-200">Solveur IK & Effecteurs</span>
          <select
            value={viewport.solver_name}
            onChange={(e) => void onSendAction("set_solver", { solver_name: e.target.value })}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[11px] text-zinc-100"
          >
            <option value="dls">DLS</option>
            <option value="fabrik">FABRIK</option>
            <option value="ccd">CCD</option>
          </select>
        </div>

        <div className="space-y-2">
          {viewport.effectors.map((eff) => (
            <div key={eff.key} className="rounded border border-zinc-800 bg-zinc-950/70 p-2">
              <label className="mb-1.5 flex items-center justify-between text-zinc-200">
                <span className="flex items-center gap-1.5 font-mono text-[11px]">
                  <input
                    type="checkbox"
                    checked={eff.enabled}
                    onChange={(e) =>
                      void onSendAction("set_effector", {
                        key: eff.key,
                        enabled: e.target.checked,
                      })
                    }
                    className="accent-sky-500"
                  />
                  {eff.key} ({eff.kind})
                </span>
              </label>

              <div className="grid grid-cols-3 gap-1">
                {(["X", "Y", "Z"] as const).map((axis, idx) => (
                  <label key={axis} className="flex items-center gap-1 text-[10px] text-zinc-400">
                    <span>{axis}</span>
                    <input
                      type="number"
                      step={0.05}
                      value={Number(eff.target_position[idx].toFixed(2))}
                      onChange={(e) => {
                        const nextPos = [...eff.target_position] as [number, number, number];
                        nextPos[idx] = Number(e.target.value);
                        void onSendAction("set_effector", {
                          key: eff.key,
                          enabled: true,
                          target_position: nextPos,
                        });
                      }}
                      className="w-full rounded border border-zinc-800 bg-zinc-900 px-1 py-0.5 font-mono text-[11px] text-zinc-100"
                    />
                  </label>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
        <div className="flex items-center gap-1.5 font-semibold text-zinc-200">
          <Activity className="h-3.5 w-3.5 text-emerald-400" />
          <span>Heuristiques & Scenarios</span>
        </div>

        <div className="grid grid-cols-2 gap-1.5 text-zinc-300">
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={viewport.grounding_enabled}
              onChange={(e) =>
                void onSendAction("set_heuristics", { grounding: e.target.checked })
              }
              className="accent-sky-500"
            />
            <span>Grounding</span>
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={viewport.balance_enabled}
              onChange={(e) =>
                void onSendAction("set_heuristics", { balance: e.target.checked })
              }
              className="accent-sky-500"
            />
            <span>Equilibre</span>
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={viewport.collision_enabled}
              onChange={(e) =>
                void onSendAction("set_heuristics", { collision: e.target.checked })
              }
              className="accent-sky-500"
            />
            <span>Collision</span>
          </label>
          <select
            value={viewport.balance_mode}
            onChange={(e) =>
              void onSendAction("set_heuristics", { balance_mode: e.target.value })
            }
            className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[11px] text-zinc-100"
          >
            <option value="warn_and_project">warn_and_project</option>
            <option value="warn">warn</option>
          </select>
        </div>

        <div className="grid grid-cols-2 gap-1.5 pt-1">
          <button
            type="button"
            onClick={() => void onSendAction("trigger_scenario", { scenario: "grounding" })}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-200 hover:border-sky-500"
          >
            Test Sol (+0.40m)
          </button>
          <button
            type="button"
            onClick={() => void onSendAction("trigger_scenario", { scenario: "balance" })}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-200 hover:border-sky-500"
          >
            Test Equilibre (80 deg)
          </button>
          <button
            type="button"
            onClick={() => void onSendAction("trigger_scenario", { scenario: "collision" })}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-200 hover:border-sky-500"
          >
            Test Collision
          </button>
          <button
            type="button"
            onClick={() => void onSendAction("trigger_scenario", { scenario: "two_hands" })}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-200 hover:border-sky-500"
          >
            Test 2 Mains + Regard
          </button>
        </div>
      </section>

      <section className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-3">
        <div className="flex items-center justify-between font-semibold text-zinc-200">
          <span>Articulation manuelle (FK)</span>
          <label className="flex items-center gap-1 text-[11px] font-normal text-zinc-400">
            <input
              type="checkbox"
              checked={fkClamp}
              onChange={(e) => {
                setFkClamp(e.target.checked);
                applyFk(fkRx, fkRy, fkRz, e.target.checked);
              }}
              className="accent-sky-500"
            />
            <span>Bornes</span>
          </label>
        </div>

        <select
          value={fkNode}
          onChange={(e) => {
            setFkNode(e.target.value);
            setFkRx(0);
            setFkRy(0);
            setFkRz(0);
          }}
          className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-100"
        >
          {viewport.movable_nodes.map((nid) => (
            <option key={nid} value={nid}>
              {nid}
            </option>
          ))}
        </select>

        {(
          [
            { label: "Rot X", val: fkRx, setter: setFkRx },
            { label: "Rot Y", val: fkRy, setter: setFkRy },
            { label: "Rot Z", val: fkRz, setter: setFkRz },
          ] as const
        ).map((axis) => (
          <div key={axis.label}>
            <div className="flex justify-between text-[11px] text-zinc-400">
              <span>{axis.label}</span>
              <span className="font-mono">{axis.val} deg</span>
            </div>
            <input
              type="range"
              min={-180}
              max={180}
              step={2}
              value={axis.val}
              onChange={(e) => {
                const v = Number(e.target.value);
                axis.setter(v);
                applyFk(
                  axis.label === "Rot X" ? v : fkRx,
                  axis.label === "Rot Y" ? v : fkRy,
                  axis.label === "Rot Z" ? v : fkRz,
                  fkClamp,
                );
              }}
              className="w-full accent-sky-500"
            />
          </div>
        ))}
      </section>

      <section className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
        <div className="mb-1 text-[11px] font-semibold text-zinc-400 uppercase">
          Diagnostic Physique
        </div>
        <pre className="whitespace-pre-wrap font-mono text-[11px] text-zinc-300">
          {viewport.diagnostic_markdown}
        </pre>
      </section>
    </div>
  );
}
