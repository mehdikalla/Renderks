import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "./client";
import type { ViewportStateDTO } from "./types";

export type SocketStatus = "connected" | "reconnecting" | "disconnected";

interface UseViewportSocketResult {
  state: ViewportStateDTO | null;
  status: SocketStatus;
  lastError: string | null;
  setViewportState: (next: ViewportStateDTO) => void;
  sendAction: (action: string, payload?: Record<string, unknown>) => Promise<void>;
}

export function useViewportSocket(): UseViewportSocketResult {
  const [state, setState] = useState<ViewportStateDTO | null>(null);
  const [status, setStatus] = useState<SocketStatus>("reconnecting");
  const [lastError, setLastError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const retryRef = useRef<number>(0);
  const unmountedRef = useRef<boolean>(false);

  useEffect(() => {
    unmountedRef.current = false;
    let timerId: number | undefined;

    const connect = () => {
      if (unmountedRef.current) {
        return;
      }
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws/viewport`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (unmountedRef.current) {
          ws.close();
          return;
        }
        retryRef.current = 0;
        setStatus("connected");
        setLastError(null);
      };

      ws.onmessage = (evt: MessageEvent<string>) => {
        try {
          const msg = JSON.parse(evt.data) as {
            type: string;
            data?: ViewportStateDTO;
            detail?: string;
          };
          if (msg.type === "state" && msg.data) {
            setState(msg.data);
          } else if (msg.type === "error" && msg.detail) {
            setLastError(msg.detail);
          }
        } catch {
          // Ignorer trame malformee
        }
      };

      ws.onclose = () => {
        wsRef.current = null;
        if (unmountedRef.current) {
          setStatus("disconnected");
          return;
        }
        setStatus("reconnecting");
        const delayMs = Math.min(4000, 400 * Math.pow(1.5, retryRef.current));
        retryRef.current += 1;
        timerId = window.setTimeout(connect, delayMs);
      };

      ws.onerror = () => {
        // Fallback REST initial si le WebSocket met du temps a joindre
        void apiClient
          .getViewportState()
          .then((vp) => {
            if (!unmountedRef.current) {
              setState(vp);
            }
          })
          .catch(() => undefined);
      };
    };

    connect();

    return () => {
      unmountedRef.current = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, []);

  const sendAction = useCallback(
    async (action: string, payload: Record<string, unknown> = {}) => {
      const ws = wsRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ action, payload }));
        return;
      }
      try {
        const next = await apiClient.postViewportAction(action, payload);
        setState(next);
        setLastError(null);
      } catch (err) {
        setLastError(err instanceof Error ? err.message : "Erreur action viewport.");
      }
    },
    [],
  );

  return {
    state,
    status,
    lastError,
    setViewportState: setState,
    sendAction,
  };
}
