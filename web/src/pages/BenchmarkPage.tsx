import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { EvalPoint, Pairing, ResultSet } from "../api/types";
import { LearningCurves } from "../components/charts/LearningCurves";
import { WinRateDotPlot } from "../components/charts/WinRateDotPlot";
import { PageHeader } from "../components/layout/AppShell";
import { Button, EmptyState, Notice, Panel, Segmented } from "../components/ui";
import { baselineRefs, groupRuns, opponentsIn, summariseVariants } from "../lib/benchmarks";
import { compactNumber, parseCi, pct, pctRange, signed } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import s from "./pages.module.css";

const cap = (x: string) => x.charAt(0).toUpperCase() + x.slice(1);

export function BenchmarkPage() {
  const data = useAsync(async () => {
    const [runs, results] = await Promise.all([api.runs(), api.results()]);
    const evalEntries = await Promise.all(
      runs.filter((r) => r.has_eval).map(async (r) => [r.id, await api.runEvaluations(r.id).catch(() => [])] as [string, EvalPoint[]]),
    );
    const sets = await Promise.all(results.map((r) => api.result(r.id).catch(() => null)));
    return { runs, results, evals: new Map(evalEntries), sets: sets.filter((x): x is ResultSet => x !== null) };
  }, []);

  const groups = useMemo(() => (data.data ? groupRuns(data.data.runs, data.data.evals) : []), [data.data]);
  const opponents = useMemo(() => opponentsIn(groups), [groups]);
  const [opponent, setOpponent] = useState<string | null>(null);
  const opp = opponent ?? opponents[0] ?? "greedy";
  const rows = useMemo(() => summariseVariants(groups, opp), [groups, opp]);

  const benchmark = data.data?.sets.find((x) => x.run?.["script"] === "evaluation/benchmark.py") ?? null;
  const finals = data.data?.sets.filter((x) => x.id.startsWith("runs/")) ?? [];
  const refs = benchmark ? baselineRefs(benchmark.pairings, opp) : [];
  const matchesPerEval = rows.flatMap((r) => r.latest.map((l) => l.result.matches));
  const evalMatches = matchesPerEval.length ? Math.max(...matchesPerEval) : null;

  if (data.error) {
    return (
      <>
        <PageHeader title="Benchmarks" />
        <Notice tone="error" title="Results could not be loaded" action={<Button size="small" onClick={data.reload}>Try again</Button>}>
          {data.error.message}
        </Notice>
      </>
    );
  }
  if (!data.data) return <PageHeader title="Benchmarks" lead="Reading experiment results" />;

  return (
    <>
      <PageHeader
        title="Benchmarks"
        lead="How the trained agents compare, read directly from the experiment files on the game server. Nothing here is estimated or filled in: algorithms without recorded evaluations show as missing."
      >
        {opponents.length > 0 && (
          <Segmented label="Opponent" value={opp} onChange={setOpponent}
            options={opponents.map((o) => ({ value: o, label: `Against ${cap(o)}` }))} />
        )}
        <Button size="small" variant="quiet" onClick={data.reload}>Refresh</Button>
      </PageHeader>

      <div className={s.stack}>
        <Notice title="What these numbers are">
          Training-time evaluations: each point is {evalMatches ?? "a set of"} full matches against the {opp} baseline,
          with the agent playing its highest-scoring move, every deal played twice with the teams swapped.
          They are checkpoints taken during training, not the final 1,000-deal evaluation from the experiment protocol
          {finals.length === 0 ? ", which has not been run for any checkpoint yet" : ""}. With so few matches per point the 95 % intervals are wide, so read differences between algorithms with care.
        </Notice>

        <Panel title={`Latest win rate against ${cap(opp)}`}
          hint="Each dot is one training seed at its most recent evaluation; bars are 95 % intervals and the short vertical mark is the mean over seeds. Dashed lines: baseline agents against the same opponent.">
          <WinRateDotPlot rows={rows} refs={refs} opponent={opp} />
          <SummaryTable rows={rows} />
        </Panel>

        <Panel title="Learning curves" hint={`Win rate against ${cap(opp)} over training decisions. Same axes in every panel. Dashed lines: ${refs.length ? refs.map((r) => `${cap(r.agent)} ${pct(r.winRate, 1)}`).join(", ") : "no baseline reference"}.`}>
          <LearningCurves rows={rows} refs={refs} opponent={opp} />
          {rows.filter((r) => r.runs.length > 0 && r.latest.length === 0).map((r) => (
            <p key={r.variant.key} className={s.muted}>
              {r.variant.label}: {r.runs.length} run{r.runs.length > 1 ? "s" : ""} started, no evaluation recorded yet.
            </p>
          ))}
        </Panel>

        <Panel title="Baseline benchmark" hint={benchmark ? describeRun(benchmark) : undefined}>
          {benchmark ? <PairingTable pairings={benchmark.pairings} /> : (
            <EmptyState title="No baseline benchmark found">
              Run <code>python -m evaluation.benchmark --out results/baselines</code> and refresh.
            </EmptyState>
          )}
        </Panel>

        <Panel title="Final checkpoint evaluations" hint="Written by python -m marl.cli.evaluate into each run's final_eval folder.">
          {finals.length === 0 ? (
            <p className={s.muted}>
              None yet. Evaluate a checkpoint with <code>python -m marl.cli.evaluate --checkpoint runs/ippo/main_s1/checkpoints/best.pt</code>.
            </p>
          ) : finals.map((f) => (
            <div key={f.id} className={s.stack}>
              <h3>{String(f.run?.["checkpoint"] ?? f.id)}</h3>
              <PairingTable pairings={f.pairings} />
            </div>
          ))}
        </Panel>
      </div>
    </>
  );
}

function describeRun(set: ResultSet): string {
  const args = (set.run?.["args"] ?? {}) as Record<string, unknown>;
  const parts = [];
  if (args["deals"]) parts.push(`${args["deals"]} deals per pairing, each played twice with teams swapped`);
  if (set.run?.["started_utc"]) parts.push(`run ${String(set.run["started_utc"]).slice(0, 10)}`);
  return parts.join(", ");
}

function SummaryTable({ rows }: { rows: ReturnType<typeof summariseVariants> }) {
  return (
    <table className={s.dataTable}>
      <caption className="visually-hidden">Latest evaluation per algorithm and seed</caption>
      <thead>
        <tr>
          <th scope="col">Algorithm</th>
          <th scope="col">Seed</th>
          <th scope="col">Training decisions</th>
          <th scope="col">Win rate</th>
          <th scope="col">95 % interval</th>
          <th scope="col">Score difference</th>
          <th scope="col">Matches</th>
        </tr>
      </thead>
      <tbody>
        {rows.flatMap((r) => r.runs.length === 0 ? [
          <tr key={r.variant.key}><th scope="row">{r.variant.label}</th><td colSpan={6} className={s.muted}>No runs found</td></tr>,
        ] : r.runs.map((g, k) => {
          const l = r.latest.find((x) => x.run.id === g.run.id);
          return (
            <tr key={g.run.id}>
              {k === 0 && <th scope="row" rowSpan={r.runs.length}><span className={s.algoSwatch} style={{ background: r.variant.color }} />{r.variant.label}</th>}
              <td>{g.run.seed ?? "?"}</td>
              {l ? (
                <>
                  <td>{compactNumber(l.decisions)}{g.run.total_decisions ? ` of ${compactNumber(g.run.total_decisions)}` : ""}</td>
                  <td>{pct(l.result.win_rate)}</td>
                  <td>{pctRange(l.result.ci95)}</td>
                  <td>{signed(l.result.avg_score_diff)}</td>
                  <td>{l.result.matches}</td>
                </>
              ) : (
                <td colSpan={5} className={s.muted}>No evaluation recorded</td>
              )}
            </tr>
          );
        }))}
      </tbody>
    </table>
  );
}

function PairingTable({ pairings }: { pairings: Pairing[] }) {
  const rows = pairings.filter((p) => p.agent_a !== p.agent_b);
  return (
    <table className={s.dataTable}>
      <thead>
        <tr>
          <th scope="col">Agent</th>
          <th scope="col">Opponent</th>
          <th scope="col">Win rate</th>
          <th scope="col">95 % interval</th>
          <th scope="col">Score difference</th>
          <th scope="col">Matches</th>
          <th scope="col">Illegal moves</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((p) => {
          const ci = parseCi(p.a_win_rate_ci95);
          return (
            <tr key={`${p.agent_a}-${p.agent_b}`}>
              <th scope="row">{cap(p.agent_a)}</th>
              <td>{cap(p.agent_b)}</td>
              <td>{pct(p.a_win_rate)}</td>
              <td>{ci ? pctRange(ci) : "n/a"}</td>
              <td>{signed(p.avg_score_diff)}</td>
              <td>{p.matches.toLocaleString("en")}</td>
              <td>{(p.illegal_actions_a ?? 0) + (p.illegal_actions_b ?? 0)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
