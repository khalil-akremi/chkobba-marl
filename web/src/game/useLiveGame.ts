import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { socketUrl } from "../api/client";
import type { SocketMessage, View } from "../api/types";
import { emptyLiveGame, liveReducer } from "./liveReducer";

export type Connection = "connecting" | "open" | "closed" | "refused";

export type Command =
  | { command: "step" }
  | { command: "pause" }
  | { command: "resume"; delay_ms: number }
  | { command: "state" };

const REFUSED: Record<number, string> = {
  4404: "This game no longer exists on the server (it may have been restarted).",
  4403: "This view is not allowed for this game.",
  4410: "This game was deleted.",
};

/**
 * Subscribes to a game's WebSocket. History is replayed from seq 0 on every
 * (re)connect, then live events stream in. Changing `view` reconnects,
 * because what the server sends depends on who is looking.
 */
export function useLiveGame(gameId: string | undefined, view: View) {
  const [game, dispatch] = useReducer(liveReducer, emptyLiveGame);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [refusal, setRefusal] = useState<string | null>(null);
  const socket = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!gameId) return;
    let stopped = false;
    let retry = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const connect = () => {
      dispatch({ kind: "reset" });
      setConnection("connecting");
      const ws = new WebSocket(socketUrl(gameId, view, 0));
      socket.current = ws;
      ws.onopen = () => {
        retry = 0;
        setConnection("open");
        setRefusal(null);
      };
      ws.onmessage = (e) => dispatch({ kind: "message", message: JSON.parse(e.data) as SocketMessage });
      ws.onclose = (e) => {
        if (socket.current === ws) socket.current = null;
        if (stopped) return;
        if (REFUSED[e.code]) {
          setConnection("refused");
          setRefusal(REFUSED[e.code] ?? null);
          return;
        }
        setConnection("closed");
        retry += 1;
        timer = setTimeout(connect, Math.min(8000, 500 * 2 ** retry));
      };
    };
    connect();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
      socket.current?.close();
      socket.current = null;
    };
  }, [gameId, view]);

  const send = useCallback((cmd: Command) => {
    const ws = socket.current;
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(cmd));
  }, []);

  const clearCommandError = useCallback(() => dispatch({ kind: "clearCommandError" }), []);

  return { game, connection, refusal, send, clearCommandError };
}
