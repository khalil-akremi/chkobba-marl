import type { AgentInfo, AgentSpec, CheckpointInfo, RunInfo } from "../api/types";

/** Algorithm variant shown to people: MAPPO's independent-actor ablation is its own line. */
export interface Variant {
  key: string;
  label: string;
  color: string;
  order: number;
}

const VARIANTS: Record<string, Variant> = {
  ippo: { key: "ippo", label: "IPPO", color: "var(--algo-ippo)", order: 0 },
  mappo: { key: "mappo", label: "MAPPO", color: "var(--algo-mappo)", order: 1 },
  "mappo-indep": { key: "mappo-indep", label: "MAPPO, independent actors", color: "var(--algo-mappo-indep)", order: 2 },
  dqn: { key: "dqn", label: "DQN", color: "var(--algo-dqn)", order: 3 },
  qmix: { key: "qmix", label: "QMIX", color: "var(--algo-qmix)", order: 4 },
};

export const CORE_VARIANTS = ["ippo", "mappo", "mappo-indep", "dqn", "qmix"];

export function variantOf(algo: string | null | undefined, sharing?: string | null): Variant {
  const a = (algo ?? "").toLowerCase();
  if (a === "mappo" && sharing === "independent") return VARIANTS["mappo-indep"]!;
  return VARIANTS[a] ?? { key: a || "other", label: a ? a.toUpperCase() : "Other", color: "var(--baseline-ref)", order: 9 };
}

export const variantByKey = (key: string): Variant => VARIANTS[key] ?? variantOf(key);

/** "ippo/main_s1/checkpoints/best.pt" → "IPPO main_s1, best" */
export function checkpointLabel(c: Pick<CheckpointInfo, "algo" | "run" | "name">, run?: RunInfo): string {
  const variant = variantOf(c.algo, run?.sharing);
  const runName = c.run.split("/").slice(1).join("/") || c.run;
  return `${variant.label} ${runName}, ${c.name}`;
}

export const BASELINE_LABELS: Record<string, string> = {
  random: "Random",
  greedy: "Greedy",
  heuristic: "Heuristic",
};

export function specLabel(spec: AgentSpec, checkpoints: CheckpointInfo[], runs: RunInfo[]): string {
  if (spec.label) return spec.label;
  if (spec.type === "checkpoint") {
    const c = checkpoints.find((x) => x.id === spec.checkpoint);
    return c ? checkpointLabel(c, runs.find((r) => r.id === c.run)) : "Trained policy";
  }
  return BASELINE_LABELS[spec.type] ?? spec.type;
}

export function agentShortName(a: AgentInfo): string {
  return a.label;
}
