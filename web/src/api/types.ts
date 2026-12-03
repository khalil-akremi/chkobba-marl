// Types mirroring the backend contract in docs/API.md. The frontend never
// derives game facts itself: everything shown comes from these payloads.

export type Suit = "HEARTS" | "DIAMONDS" | "CLUBS" | "SPADES";
export type Rank = "ACE" | "TWO" | "THREE" | "FOUR" | "FIVE" | "SIX" | "SEVEN" | "QUEEN" | "JACK" | "KING";
export type Seat = 0 | 1 | 2 | 3;
export type Team = 0 | 1;
export type TeamPair<T> = [T, T];
export type SeatQuad<T> = [T, T, T, T];

export interface Card {
  id: number;
  suit: Suit;
  symbol: string;
  rank: Rank;
  value: number;
  label: string;
}

export interface Action {
  card: Card;
  captured: Card[];
  is_capture: boolean;
  label: string;
  index?: number;
}

export interface ScoreBreakdown {
  karta: number;
  dinari: number;
  bermila: number;
  haya: number;
  chkobba: number;
  total: number;
}

export type View = "spectator" | "omniscient" | "player_0" | "player_1" | "player_2" | "player_3";
export const VIEWS: View[] = ["spectator", "omniscient", "player_0", "player_1", "player_2", "player_3"];

export interface GameState {
  view: View;
  turn: number;
  round: number;
  deal: number;
  move: number;
  current_player: Seat | null;
  current_team: Team | null;
  starting_player: Seat;
  table: Card[];
  deck_remaining: number;
  hand_sizes: SeatQuad<number>;
  captured_counts: SeatQuad<number>;
  chkobbas: SeatQuad<number>;
  last_capture_player: Seat | null;
  match_scores: TeamPair<number>;
  target_score: number;
  round_scores: Record<"0" | "1", ScoreBreakdown> | null;
  round_over: boolean;
  match_over: boolean;
  winner: Team | null;
  // player views
  seat?: Seat;
  team?: Team;
  hand?: Card[];
  // player view (on its turn) and omniscient
  legal_actions?: Action[];
  // omniscient only
  hands?: SeatQuad<Card[]>;
  captured?: SeatQuad<Card[]>;
}

export type DecisionKind = "probabilities" | "q_values" | "none";

export interface DecisionAction extends Action {
  index: number;
  value: number | null;
}

export interface Decision {
  agent: string;
  kind: DecisionKind;
  details: {
    type?: string;
    algo?: string;
    checkpoint?: string;
    policy_id?: string;
    deterministic?: boolean;
  };
  chosen_index: number | null;
  actions: DecisionAction[];
}

export interface AgentInfo {
  seat: Seat;
  team: Team;
  type: string;
  label: string;
  seed: number | null;
  checkpoint: string | null;
  algo: string | null;
  deterministic?: boolean;
}

export type GameStatus = "paused" | "running" | "finished" | "error";

export interface GameSummary {
  game_id: string;
  status: GameStatus;
  error: string | null;
  seed: number;
  target_score: number;
  starting_player: Seat;
  allow_omniscient: boolean;
  turn: number;
  round: number;
  match_scores: TeamPair<number>;
  winner: Team | null;
  agents: SeatQuad<AgentInfo> | AgentInfo[];
  events: number;
}

interface EventBase {
  seq: number;
  game_id: string;
  turn: number;
}

export interface GameStartedEvent extends EventBase {
  type: "game_started";
  seed: number;
  target_score: number;
  starting_player: Seat;
  agents: AgentInfo[];
  state?: GameState;
}

export interface RoundStartedEvent extends EventBase {
  type: "round_started";
  round: number;
  starting_player: Seat;
  state?: GameState;
}

export interface MoveEvent extends EventBase {
  type: "move";
  player_id: Seat;
  team_id: Team;
  agent: string;
  round: number;
  deal: number;
  move: number;
  action: Action;
  cards_played: Card[];
  cards_captured: Card[];
  is_chkobba: boolean;
  table_sweep: { player_id: Seat; cards: Card[] }[];
  score_changes: {
    chkobbas: TeamPair<number>;
    match_points: TeamPair<number>;
    round_scores: Record<"0" | "1", ScoreBreakdown> | null;
  };
  new_deal: boolean;
  round_over: boolean;
  match_over: boolean;
  winner: Team | null;
  decision: Decision | null;
  state?: GameState;
}

export interface GameOverEvent extends EventBase {
  type: "game_over";
  winner: Team;
  match_scores: TeamPair<number>;
  rounds: number;
  state?: GameState;
}

export interface StatusEvent extends EventBase {
  type: "status";
  status: "paused" | "running";
  agent_changed?: AgentInfo;
}

export interface ErrorEvent extends EventBase {
  type: "error";
  message: string;
}

export type GameEvent =
  | GameStartedEvent
  | RoundStartedEvent
  | MoveEvent
  | GameOverEvent
  | StatusEvent
  | ErrorEvent;

// WebSocket-only messages
export interface HelloMessage {
  type: "hello";
  view: View;
  game: GameSummary;
  state: GameState;
}
export interface StateMessage {
  type: "state";
  status: GameStatus;
  state: GameState;
}
export interface CommandErrorMessage {
  type: "command_error";
  command: string | null;
  message: string;
}
export type SocketMessage = GameEvent | HelloMessage | StateMessage | CommandErrorMessage;

// ---- catalogue -----------------------------------------------------------

export interface AgentType {
  type: string;
  kind: "baseline" | "trained";
  decision_info: string | null;
  description: string;
}

export interface CheckpointInfo {
  id: string;
  run: string;
  name: string;
  algo: string | null;
  size_bytes: number;
  modified: number;
}

export interface RunInfo {
  id: string;
  algo: string | null;
  run_name: string | null;
  seed: number | null;
  sharing: string | null;
  total_decisions: number | null;
  started: string | null;
  config_hash: string | null;
  has_eval: boolean;
  has_final_eval: boolean;
  checkpoints: string[];
}

export interface EvalOpponent {
  win_rate: number;
  ci95: [number, number];
  avg_score_diff: number;
  avg_score_diff_ci95: [number, number];
  draw_rate: number;
  illegal_actions: number;
  matches: number;
}

export interface EvalPoint {
  update: number;
  decisions: number;
  opponents: Record<string, EvalOpponent>;
}

export interface ResultListing {
  id: string;
  source: "results" | "runs";
  kind: "benchmark" | "checkpoint_evaluation";
  pairings: number;
  checkpoint: string | null;
  started_utc: string | null;
  files: string[];
}

export interface Pairing {
  agent_a: string;
  agent_b: string;
  mirror?: boolean;
  matches: number;
  deals: number;
  a_win_rate: number;
  a_win_rate_ci95: [number, number] | string;
  b_win_rate: number;
  draw_rate: number;
  avg_score_diff: number;
  avg_score_diff_ci95?: [number, number] | string;
  illegal_actions_a?: number;
  illegal_actions_b?: number;
  avg_rounds_per_match?: number;
  [key: string]: unknown;
}

export interface ResultSet {
  id: string;
  run: Record<string, unknown>;
  pairings: Pairing[];
}

// ---- requests ------------------------------------------------------------

export interface AgentSpec {
  type: string;
  checkpoint?: string | null;
  deterministic?: boolean;
  seed?: number | null;
  label?: string | null;
}

export interface CreateGameRequest {
  agents: AgentSpec[];
  seed?: number | null;
  starting_player?: number;
  target_score?: number;
  allow_omniscient?: boolean;
}
