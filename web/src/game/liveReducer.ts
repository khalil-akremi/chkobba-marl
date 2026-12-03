import type { GameEvent, GameState, GameStatus, GameSummary, MoveEvent, SocketMessage } from "../api/types";

/** Client-side mirror of one game, built only from server messages. */
export interface LiveGame {
  summary: GameSummary | null;
  state: GameState | null;
  status: GameStatus | null;
  events: GameEvent[];
  lastMove: MoveEvent | null;
  commandError: string | null;
}

export const emptyLiveGame: LiveGame = {
  summary: null, state: null, status: null, events: [], lastMove: null, commandError: null,
};

export type LiveAction =
  | { kind: "message"; message: SocketMessage }
  | { kind: "reset" }
  | { kind: "clearCommandError" };

export function liveReducer(game: LiveGame, action: LiveAction): LiveGame {
  switch (action.kind) {
    case "reset":
      return emptyLiveGame;
    case "clearCommandError":
      return { ...game, commandError: null };
    case "message":
      return applyMessage(game, action.message);
  }
}

function applyMessage(game: LiveGame, msg: SocketMessage): LiveGame {
  switch (msg.type) {
    case "hello":
      return { ...game, summary: msg.game, state: msg.state, status: msg.game.status };
    case "state":
      return { ...game, state: msg.state, status: msg.status };
    case "command_error":
      return { ...game, commandError: msg.message };
    default:
      return applyEvent(game, msg);
  }
}

export function applyEvent(game: LiveGame, event: GameEvent): LiveGame {
  // Replayed history (?since=0) and live pushes can overlap: keep seq unique.
  const last = game.events[game.events.length - 1];
  if (last && event.seq <= last.seq) return game;
  const next: LiveGame = { ...game, events: [...game.events, event] };
  if ("state" in event && event.state) next.state = event.state;
  switch (event.type) {
    case "move":
      next.lastMove = event;
      break;
    case "round_started":
      next.lastMove = null;
      break;
    case "status":
      next.status = event.status;
      if (event.agent_changed && next.summary) {
        const agents = [...next.summary.agents];
        agents[event.agent_changed.seat] = event.agent_changed;
        next.summary = { ...next.summary, agents };
      }
      break;
    case "game_over":
      next.status = "finished";
      break;
    case "error":
      next.status = "error";
      if (next.summary) next.summary = { ...next.summary, error: event.message };
      break;
  }
  if (next.summary && next.state) {
    next.summary = {
      ...next.summary,
      status: next.status ?? next.summary.status,
      turn: next.state.turn,
      round: next.state.round,
      match_scores: next.state.match_scores,
      winner: next.state.winner,
    };
  }
  return next;
}

export const moveEvents = (events: GameEvent[]): MoveEvent[] =>
  events.filter((e): e is MoveEvent => e.type === "move");
