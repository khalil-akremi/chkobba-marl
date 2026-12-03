import { useState } from "react";
import type { BaselineRef, VariantSummary } from "../../lib/benchmarks";
import { compactNumber, pct } from "../../lib/format";
import { useWidth } from "./useWidth";
import c from "./charts.module.css";

const H = 190;
const PAD = { l: 40, r: 34, t: 12, b: 26 };

/**
 * Small multiples: one panel per algorithm, win rate against one opponent
 * over training. Each seed is a line in the algorithm's colour, labelled
 * at its end. Panels share both axes so they can be compared directly.
 */
export function LearningCurves({ rows, refs, opponent }: { rows: VariantSummary[]; refs: BaselineRef[]; opponent: string }) {
  const withData = rows.filter((r) => r.runs.some((g) => g.evals.some((e) => e.opponents[opponent])));
  const maxX = Math.max(1, ...rows.map((r) => r.budget ?? 0),
    ...withData.flatMap((r) => r.runs.flatMap((g) => g.evals.map((e) => e.decisions))));
  if (withData.length === 0) return <p className={c.noDataBlock}>No training-time evaluations against {opponent} yet.</p>;
  return (
    <div className={c.multiples}>
      {withData.map((row) => <CurvePanel key={row.variant.key} row={row} refs={refs} opponent={opponent} maxX={maxX} />)}
    </div>
  );
}

function CurvePanel({ row, refs, opponent, maxX }: { row: VariantSummary; refs: BaselineRef[]; opponent: string; maxX: number }) {
  const [ref, width] = useWidth<HTMLDivElement>(360);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const w = width;
  const pw = w - PAD.l - PAD.r;
  const ph = H - PAD.t - PAD.b;
  const x = (d: number) => PAD.l + (d / maxX) * pw;
  const y = (v: number) => PAD.t + (1 - v) * ph;

  const series = row.runs
    .map((g) => ({
      id: g.run.id,
      seed: g.run.seed,
      pts: g.evals.filter((e) => e.opponents[opponent]).map((e) => ({ d: e.decisions, v: e.opponents[opponent]!.win_rate, n: e.opponents[opponent]!.matches })),
    }))
    .filter((s) => s.pts.length > 0);

  // End labels: keep at least 11px apart vertically so seeds that finish
  // close together stay readable.
  const ends = series
    .map((s) => { const e = s.pts[s.pts.length - 1]!; return { id: s.id, seed: s.seed, x: x(e.d), y: y(e.v) }; })
    .sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) {
    if (ends[k]!.y - ends[k - 1]!.y < 11) ends[k]!.y = ends[k - 1]!.y + 11;
  }
  const xTicks = niceTicks(maxX);

  // Crosshair: nearest evaluation step to the pointer.
  const allD = [...new Set(series.flatMap((s) => s.pts.map((p) => p.d)))].sort((a, b) => a - b);
  const nearest = hoverX === null ? null : allD.reduce((best, d) => (Math.abs(x(d) - hoverX) < Math.abs(x(best) - hoverX) ? d : best), allD[0]!);

  return (
    <figure className={c.panel}>
      <figcaption className={c.panelTitle}>
        <span className={c.swatch} style={{ background: row.variant.color }} aria-hidden />
        {row.variant.label}
        <span className={c.panelSub}>{series.length} seed{series.length === 1 ? "" : "s"}</span>
      </figcaption>
      <div ref={ref} className={c.wrap}>
        <svg width={w} height={H} role="img"
          aria-label={`${row.variant.label}: win rate against ${opponent} during training`}
          onMouseMove={(e) => setHoverX(e.clientX - e.currentTarget.getBoundingClientRect().left)}
          onMouseLeave={() => setHoverX(null)}>
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(t)} y2={y(t)} className={c.grid} />
              <text x={PAD.l - 6} y={y(t) + 4} className={c.tick} textAnchor="end">{pct(t, 0)}</text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={t} x={x(t)} y={H - 6} className={c.tick} textAnchor={t === 0 ? "start" : "middle"}>
              {compactNumber(t)}
            </text>
          ))}
          {refs.map((r) => (
            <line key={r.agent} x1={PAD.l} x2={w - PAD.r} y1={y(r.winRate)} y2={y(r.winRate)} className={c.refLine}>
              <title>{`${r.agent} against ${opponent}: ${pct(r.winRate)} (baseline benchmark)`}</title>
            </line>
          ))}
          {series.map((s) => {
            const d = s.pts.map((p, k) => `${k ? "L" : "M"}${x(p.d).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
            const end = s.pts[s.pts.length - 1]!;
            return (
              <g key={s.id}>
                <path d={d} className={c.line} style={{ stroke: row.variant.color }} />
                <circle cx={x(end.d)} cy={y(end.v)} r={3.5} style={{ fill: row.variant.color }} className={c.endDot} />
              </g>
            );
          })}
          {ends.map((e) => (
            <text key={e.id} x={e.x + 7} y={e.y + 4} className={c.endLabel}>s{e.seed}</text>
          ))}
          {nearest !== null && (
            <line x1={x(nearest)} x2={x(nearest)} y1={PAD.t} y2={H - PAD.b} className={c.crosshair} />
          )}
        </svg>
        {nearest !== null && (
          <div className={c.tooltip} style={{ left: Math.min(x(nearest) + 10, w - 200), top: 8 }} role="status">
            <p className={c.tooltipTitle}>{compactNumber(nearest)} decisions</p>
            {series.map((s) => {
              const p = s.pts.find((q) => q.d === nearest);
              return p ? <p key={s.id}>Seed {s.seed}: {pct(p.v)} of {p.n}</p> : null;
            })}
          </div>
        )}
      </div>
    </figure>
  );
}

/** Round ticks (0, 0.5M, 1M, …) that fit within `max`, at most five. */
export function niceTicks(max: number): number[] {
  const steps = [1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6, 1e7];
  const step = steps.find((s) => max / s <= 4) ?? Math.ceil(max / 4);
  const out: number[] = [];
  for (let t = 0; t <= max + 1e-9; t += step) out.push(t);
  return out;
}
