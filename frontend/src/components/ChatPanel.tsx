import { useEffect, useRef, useState, type FormEvent } from "react";
import { MessageSquare, Send, Trash2, Undo2 } from "lucide-react";
import type { ChatMessage, IntentCompilerType } from "../api/types";

interface ChatPanelProps {
  messages: ChatMessage[];
  compilerMode: IntentCompilerType;
  llmProvider: string;
  canUndo: boolean;
  onSendPrompt: (prompt: string) => Promise<void>;
  onClearHistory: () => Promise<void>;
  onUndo: () => Promise<void>;
}

const QUICK_PROMPTS = [
  "Gros plan, sourire, salue",
  "Mains sur les hanches, regarde a gauche",
  "Bras croises, serieux, buste",
  "Pose neutre, plein pied",
];

export function ChatPanel({
  messages,
  compilerMode,
  llmProvider,
  canUndo,
  onSendPrompt,
  onClearHistory,
  onUndo,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  const submitPrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || sending) {
      return;
    }
    setSending(true);
    setError(null);
    try {
      await onSendPrompt(trimmed);
      setInput("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur compilation prompt.");
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitPrompt(input);
  };

  return (
    <div className="flex h-full flex-col text-xs">
      <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2">
        <div className="flex items-center gap-1.5">
          <MessageSquare className="h-3.5 w-3.5 text-sky-400" />
          <span className="font-medium text-zinc-200">
            Compilateur :{" "}
            <span className="font-mono text-sky-300">
              {compilerMode === "llm" ? llmProvider : "rule (offline)"}
            </span>
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={() => void onUndo()}
            className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[11px] text-zinc-300 hover:border-zinc-500 disabled:opacity-40"
            title="Annuler la derniere commande"
          >
            <Undo2 className="h-3 w-3" />
            <span>Undo</span>
          </button>
          <button
            type="button"
            onClick={() => void onClearHistory()}
            className="rounded border border-zinc-700 bg-zinc-950 p-1 text-zinc-400 hover:text-red-400"
            title="Vider l'historique du chat"
          >
            <Trash2 className="h-3 w-3" />
          </button>
        </div>
      </div>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-3">
        {messages.length === 0 ? (
          <div className="rounded border border-dashed border-zinc-800 p-3 text-zinc-500">
            Decrivez une pose, une expression, un regard ou un cadrage en francais ou en anglais.
            Le noyau 3D deterministe resout ensuite les contraintes IK et l'equilibre.
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`rounded-lg border px-3 py-2 ${
                msg.role === "user"
                  ? "ml-6 border-sky-500/30 bg-sky-500/10 text-zinc-100"
                  : "mr-4 border-zinc-800 bg-zinc-900 text-zinc-200"
              }`}
            >
              <div className="mb-1 flex items-center justify-between text-[10px] text-zinc-400">
                <span className="font-semibold uppercase">
                  {msg.role === "user" ? "Vous" : "Renderks 3D"}
                </span>
                <span className="font-mono">{msg.timestamp.slice(11, 19)}</span>
              </div>
              <p className="leading-relaxed whitespace-pre-wrap">{msg.content}</p>
              {msg.warnings.length > 0 && (
                <div className="mt-1.5 rounded border border-amber-500/30 bg-amber-500/10 p-1.5 text-[11px] text-amber-300">
                  {msg.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      <div className="border-t border-zinc-800 bg-zinc-900/50 p-2.5">
        <div className="mb-2 flex flex-wrap gap-1">
          {QUICK_PROMPTS.map((qp) => (
            <button
              key={qp}
              type="button"
              disabled={sending}
              onClick={() => void submitPrompt(qp)}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-300 transition hover:border-sky-500 hover:text-sky-200"
            >
              {qp}
            </button>
          ))}
        </div>

        {error && (
          <div className="mb-2 rounded border border-red-500/40 bg-red-500/10 px-2 py-1 text-[11px] text-red-300">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex gap-1.5">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ex: Gros plan, sourire, leve la main droite..."
            className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 outline-none focus:border-sky-500"
          />
          <button
            type="submit"
            disabled={sending || !input.trim()}
            className="flex items-center gap-1 rounded bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" />
          </button>
        </form>
      </div>
    </div>
  );
}
