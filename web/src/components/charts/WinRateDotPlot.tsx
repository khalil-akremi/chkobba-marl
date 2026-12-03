import { useState } from "react";
import type { BaselineRef, VariantSummary } from "../../lib/benchmarks";
import { compactNumber, pct, pctRange } from "../../lib/format";
import { useWidth } from "./useWidth";
import c from "./charts.module.css";

const ROW = 46;
const LABEL_W = 200;
const RIGHT_W = 150;
const TOP = 34;

/**
 * Latest win rate of each seed (dot) with its 95 % CI (whisker), one row
 * per algorithm. Grey dashed rules: an even match and baseline agents
 * against the same opponent, from the baseline benchmark.
 */
export function WinRateDotPlot({ rows, refs, opponent }: { rows: VariantSummary[]; refs: BaselineRef[]; opponent: string }) {
  const [ref, width] = useWidth<HTMLDivElement>(820);
  const [hover, setHover] = useState<{ x: number; y: number; text: string[] } | null>(null);
  const narrow = width < 640;
  const labelW = narrow ? 120 : LABEL_W;
  const rightW = narrow ? 0 : RIGHT_W;
  const plotW = Math.max(120, width - labelW - rightW - 16);
  const height = TOP + rows.length * ROW + 30;
  const x = (v: number) => labelW + v * plotW;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const refLines = [{ agent: "even match", winRate: 0.5 }, ...refs.map((r) => ({ agent: r.agent, winRate: r.winRate }))];

  return (
    <div ref={ref} className={c.wrap}>
      <svg width={width} height={height} role="img"
        aria-label={`Latest win rate against ${opponent} for each algorithm and seed`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={TOP - 6} y2={height - 26} className={c.grid} />
            <text x={x(t)} y={height - 8} className={c.tick} textAnchor="middle">{pct(t, 0)}</text>
          </g>
        ))}
        {refLines.map((r, k) => (
          <g key={r.agent}>
            <line x1={x(r.winRate)} x2={x(r.winRate)} y1={TOP - 6} y2={height - 26} className={c.refLine} />
            <text x={x(r.winRate)} y={k % 2 === 0 ? 12 : 26} className={c.refLabel} textAnchor="middle">
              {r.agent === "even match" ? "50 %" : `${capital(r.agent)} ${pct(r.winRate, 0)}`}
            </text>
          </g>
        ))}

        {rows.map((row, i) => {
          const cy = TOP + i * ROW + ROW / 2;
          return (
            <g key={row.variant.key}>
              <text x={0} y={cy + 4} className={c.rowLabel}>{row.variant.label}</text>
              {row.latest.length === 0 ? (
                <text x={labelW + 6} y={cy + 4} className={c.noData}>
                  {row.runs.length ? `No evaluation recorded yet (${row.runs.length} run${row.runs.length > 1 ? "s" : ""} started)` : "No runs found"}
                </text>
              ) : (
                <>
                  {row.meanWinRate !== null && (
                    <line x1={x(row.meanWinRate)} x2={x(row.meanWinRate)} y1={cy - 13} y2={cy + 13} className={c.meanTick}
                      style={{ stroke: row.variant.color }} />
                  )}
                  {row.latest.map((l, j) => {
                    const dy = (j - (row.latest.length - 1) / 2) * 7;
                    const [lo, hi] = l.result.ci95;
                    const text = [
                      `${row.variant.label}, ${l.run.id}`,
                      `Won ${pct(l.result.win_rate)} of ${l.result.matches} matches against ${opponent}`,
                      `95 % CI ${pctRange(l.result.ci95)}`,
                      `After ${compactNumber(l.decisions)} decisions (update ${l.update})`,
                    ];
                    return (
                      <g key={l.run.id}
                        onMouseEnter={() => setHover({ x: x(l.result.win_rate), y: cy + dy, text })}
                        onMouseLeave={() => setHover(null)}>
                        <line x1={x(lo)} x2={x(hi)} y1={cy + dy} y2={cy + dy} className={c.whisker} style={{ stroke: row.variant.color }} />
                        <circle cx={x(l.result.win_rate)} cy={cy + dy} r={5} className={c.dot} style={{ fill: row.variant.color }} />
                        <circle cx={x(l.result.win_rate)} cy={cy + dy} r={12} className={c.hit} />
                      </g>
                    );
                  })}
                  {!narrow && row.meanWinRate !== null && (
                    <text x={labelW + plotW + 14} y={cy + 4} className={c.rowValue}>
                      {pct(row.meanWinRate)} <tspan className={c.rowValueSub}>mean of {row.latest.length}</tspan>
                    </text>
                  )}
                </>
              )}
            </g>
          );
        })}
      </svg>
      {hover && (
        <div className={c.tooltip} style={{ left: Math.min(hover.x, width - 260), top: hover.y + 14 }} role="status">
          {hover.text.map((t, k) => <p key={k} className={k === 0 ? c.tooltipTitle : undefined}>{t}</p>)}
        </div>
      )}
    </div>
  );
}

const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
