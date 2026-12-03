import type {
  AgentSpec, AgentType, CheckpointInfo, CreateGameRequest, Decision, EvalPoint, GameEvent,
  GameState, GameStatus, GameSummary, ResultListing, ResultSet, RunInfo, View,
} from "./types";

/** Base URL of the backend. In development Vite proxies /api → :8000. */
export const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(0, "The game server is not reachable. Start it with: python -m api");
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const message = typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail.map((d: { msg?: string; loc?: unknown[] }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ")
        : `Request failed (${res.status})`;
    throw new ApiError(res.status, message);
  }
  return body as T;
}

const q = (params: Record<string, string | number | boolean | undefined>) => {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined) s.set(k, String(v));
  const str = s.toString();
  return str ? `?${str}` : "";
};

export const api = {
  health: () => request<{ status: string; games: number }>("/health"),
  agents: () => request<{ agents: AgentType[] }>("/agents").then((r) => r.agents),
  checkpoints: () => request<{ checkpoints: CheckpointInfo[] }>("/checkpoints").then((r) => r.checkpoints),
  runs: () => request<{ runs: RunInfo[] }>("/runs").then((r) => r.runs),
  runEvaluations: (runId: string) =>
    request<{ evaluations: EvalPoint[] }>(`/runs/${runId}/evaluations`).then((r) => r.evaluations),
  results: () => request<{ results: ResultListing[] }>("/results").then((r) => r.results),
  result: (id: string) => request<ResultSet>(`/results/${id}`),

  listGames: () => request<{ games: GameSummary[] }>("/games").then((r) => r.games),
  game: (id: string) => request<GameSummary>(`/games/${id}`),
  createGame: (body: CreateGameRequest) =>
    request<GameSummary & { state: GameState }>("/games", { method: "POST", body: JSON.stringify(body) }),
  deleteGame: (id: string) => request<void>(`/games/${id}`, { method: "DELETE" }),
  setAgent: (id: string, seat: number, spec: AgentSpec) =>
    request<GameSummary>(`/games/${id}/agents/${seat}`, { method: "PUT", body: JSON.stringify(spec) }),
  step: (id: string, view: View) =>
    request<{ status: GameStatus; events: GameEvent[] }>(`/games/${id}/step${q({ view })}`, { method: "POST" }),
  pause: (id: string) => request<GameSummary>(`/games/${id}/pause`, { method: "POST" }),
  resume: (id: string, delayMs: number) =>
    request<GameSummary>(`/games/${id}/resume`, { method: "POST", body: JSON.stringify({ delay_ms: delayMs }) }),
  state: (id: string, view: View) =>
    request<{ status: GameStatus; state: GameState }>(`/games/${id}/state${q({ view })}`),
  history: (id: string, view: View, includeState = true) =>
    request<{ status: GameStatus; total: number; events: GameEvent[] }>(
      `/games/${id}/history${q({ view, include_state: includeState, limit: 10000 })}`),
  currentDecision: (id: string, view: View) =>
    request<{ decision: (Decision & { player_id: number; team_id: number; turn: number }) | null }>(
      `/games/${id}/decisions/current${q({ view })}`),
};

/** ws(s)://… URL for a game's event stream, relative to API_BASE. */
export function socketUrl(gameId: string, view: View, since?: number): string {
  const base = new URL(API_BASE, window.location.href);
  base.protocol = base.protocol === "https:" ? "wss:" : "ws:";
  const path = `${base.pathname.replace(/\/$/, "")}/games/${gameId}/ws`;
  return `${base.protocol}//${base.host}${path}${q({ view, since })}`;
}
