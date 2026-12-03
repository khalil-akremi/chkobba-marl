import type { EvalOpponent, EvalPoint, Pairing, RunInfo } from "../api/types";
import { CORE_VARIANTS, variantByKey, variantOf, type Variant } from "./agents";
import { parseCi } from "./format";

export interface RunEvals {
  run: RunInfo;
  variant: Variant;
  evals: EvalPoint[];
}

export interface SeedResult {
  run: RunInfo;
  decisions: number;
  update: number;
  result: EvalOpponent;
}

export interface VariantSummary {
  variant: Variant;
  runs: RunEvals[];
  /** latest evaluation of each run that has one, against the chosen opponent */
  latest: SeedResult[];
  meanWinRate: number | null;
  minWinRate: number | null;
  maxWinRate: number | null;
  budget: number | null;
}

export function groupRuns(runs: RunInfo[], evals: Map<string, EvalPoint[]>): RunEvals[] {
  return runs
    .filter((r) => r.algo)
    .map((run) => ({ run, variant: variantOf(run.algo, run.sharing), evals: evals.get(run.id) ?? [] }));
}

/** One summary per algorithm variant, core variants always present (even with no data). */
export function summariseVariants(groups: RunEvals[], opponent: string): VariantSummary[] {
  const keys = [...new Set([...CORE_VARIANTS, ...groups.map((g) => g.variant.key)])];
  return keys
    .map((key) => {
      const runs = groups.filter((g) => g.variant.key === key).sort((a, b) => (a.run.seed ?? 0) - (b.run.seed ?? 0));
      const latest: SeedResult[] = [];
      for (const g of runs) {
        const withOpp = g.evals.filter((e) => e.opponents[opponent]);
        const last = withOpp[withOpp.length - 1];
        if (last) latest.push({ run: g.run, decisions: last.decisions, update: last.update, result: last.opponents[opponent]! });
      }
      const rates = latest.map((l) => l.result.win_rate);
      return {
        variant: runs[0]?.variant ?? variantByKey(key),
        runs,
        latest,
        meanWinRate: rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : null,
        minWinRate: rates.length ? Math.min(...rates) : null,
        maxWinRate: rates.length ? Math.max(...rates) : null,
        budget: runs.map((r) => r.run.total_decisions).find((b) => b != null) ?? null,
      };
    })
    .sort((a, b) => a.variant.order - b.variant.order);
}

export function opponentsIn(groups: RunEvals[]): string[] {
  const set = new Set<string>();
  for (const g of groups) for (const e of g.evals) for (const k of Object.keys(e.opponents)) set.add(k);
  const order = ["greedy", "heuristic", "random"];
  return [...set].sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99) || a.localeCompare(b));
}

export interface BaselineRef {
  agent: string;
  opponent: string;
  winRate: number;
  ci: [number, number] | null;
  matches: number;
}

/**
 * Win rates of baseline agents against `opponent`, read from a benchmark
 * result set in either orientation. Mirror pairings are skipped.
 */
export function baselineRefs(pairings: Pairing[], opponent: string): BaselineRef[] {
  const out: BaselineRef[] = [];
  for (const p of pairings) {
    if (p.agent_a === p.agent_b) continue;
    const ci = parseCi(p.a_win_rate_ci95);
    if (p.agent_b === opponent) {
      out.push({ agent: p.agent_a, opponent, winRate: p.a_win_rate, ci, matches: p.matches });
    } else if (p.agent_a === opponent) {
      out.push({ agent: p.agent_b, opponent, winRate: p.b_win_rate, ci: ci ? [1 - ci[1], 1 - ci[0]] : null, matches: p.matches });
    }
  }
  return out;
}
