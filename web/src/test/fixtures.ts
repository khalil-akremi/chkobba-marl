// Small hand-built payloads in the exact shape the backend sends (docs/API.md).
import type { Card, Decision, GameState, GameSummary, MoveEvent } from "../api/types";

export const card = (id: number): Card => {
  const suits = ["HEARTS", "DIAMONDS", "CLUBS", "SPADES"] as const;
  const ranks = ["ACE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "QUEEN", "JACK", "KING"] as const;
  const suit = suits[Math.floor(id / 10)]!;
  const rank = ranks[id % 10]!;
  return { id, suit, symbol: "♥♦♣♠"[Math.floor(id / 10)]!, rank, value: (id % 10) + 1, label: `${rank}${suit}` };
};

export const state = (over: Partial<GameState> = {}): GameState => ({
  view: "spectator", turn: 0, round: 1, deal: 1, move: 0, current_player: 0, current_team: 0,
  starting_player: 0, table: [card(0), card(1), card(2), card(3)], deck_remaining: 24,
  hand_sizes: [3, 3, 3, 3], captured_counts: [0, 0, 0, 0], chkobbas: [0, 0, 0, 0],
  last_capture_player: null, match_scores: [0, 0], target_score: 21, round_scores: null,
  round_over: false, match_over: false, winner: null, ...over,
});

export const summary = (over: Partial<GameSummary> = {}): GameSummary => ({
  game_id: "g1", status: "paused", error: null, seed: 7, target_score: 21, starting_player: 0,
  allow_omniscient: true, turn: 0, round: 1, match_scores: [0, 0], winner: null, events: 1,
  agents: [0, 1, 2, 3].map((s) => ({
    seat: s as 0, team: (s % 2) as 0, type: "greedy", label: `A${s}`, seed: s, checkpoint: null, algo: null,
  })),
  ...over,
});

export const decision = (values: (number | null)[], chosen: number, kind: Decision["kind"] = "probabilities"): Decision => ({
  agent: "x", kind, details: {}, chosen_index: chosen,
  actions: values.map((v, i) => ({ card: card(10 + i), captured: [], is_capture: false, label: `a${i}`, index: i, value: v })),
});

export const move = (seq: number, player: 0 | 1 | 2 | 3, over: Partial<MoveEvent> = {}): MoveEvent => ({
  seq, type: "move", game_id: "g1", turn: seq, player_id: player, team_id: (player % 2) as 0 | 1, agent: `A${player}`,
  round: 1, deal: 1, move: seq,
  action: { card: card(20 + seq), captured: [], is_capture: false, label: "play", index: 0 },
  cards_played: [card(20 + seq)], cards_captured: [], is_chkobba: false, table_sweep: [],
  score_changes: { chkobbas: [0, 0], match_points: [0, 0], round_scores: null },
  new_deal: false, round_over: false, match_over: false, winner: null, decision: null,
  state: state({ turn: seq }),
  ...over,
});
