import type { DecisionKind, MoveEvent, Seat } from "../api/types";

export interface SeatSummary {
  seat: Seat;
  agent: string;
  kind: DecisionKind | "hidden";
  moves: number;
  /** moves whose decision is visible to this view */
  visible: number;
  /** probabilities: mean probability of the move played */
  meanChosenProbability: number | null;
  /** share of moves where the played move had the highest value */
  playedTopShare: number | null;
  /** moves with only one legal option (no real choice) */
  forced: number;
}

/** Per-seat summary of the decisions visible in `moves`. Pure; uses only server data. */
export function summariseSeats(moves: MoveEvent[], agents: { label: string }[]): SeatSummary[] {
  return ([0, 1, 2, 3] as Seat[]).map((seat) => {
    const mine = moves.filter((m) => m.player_id === seat);
    const visible = mine.filter((m) => m.decision !== null);
    const kinds = new Set(visible.map((m) => m.decision!.kind));
    const kind: SeatSummary["kind"] = visible.length === 0 ? "hidden" : kinds.has("probabilities") ? "probabilities" : kinds.has("q_values") ? "q_values" : "none";

    let probSum = 0, probN = 0, topN = 0, choiceN = 0, forced = 0;
    for (const m of visible) {
      const d = m.decision!;
      if (d.actions.length === 1) forced += 1;
      const chosen = d.chosen_index === null ? undefined : d.actions[d.chosen_index];
      if (!chosen || chosen.value === null) continue;
      if (d.kind === "probabilities") { probSum += chosen.value; probN += 1; }
      if (d.actions.length > 1) {
        const best = Math.max(...d.actions.map((a) => a.value ?? -Infinity));
        choiceN += 1;
        if (Math.abs(chosen.value - best) < 1e-9) topN += 1;
      }
    }
    return {
      seat,
      agent: agents[seat]?.label ?? `Seat ${seat}`,
      kind,
      moves: mine.length,
      visible: visible.length,
      meanChosenProbability: probN ? probSum / probN : null,
      playedTopShare: choiceN ? topN / choiceN : null,
      forced,
    };
  });
}
