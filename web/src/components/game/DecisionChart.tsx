import type { Decision, DecisionAction } from "../../api/types";
import { entropy, pct } from "../../lib/format";
import { CardLabel } from "../cards/PlayingCard";
import s from "./game.module.css";

const KIND_TEXT = {
  probabilities: "Policy probability of each legal move",
  q_values: "Estimated value (Q) of each legal move",
  none: "This agent does not report scores for its moves",
} as const;

function ActionText({ a }: { a: DecisionAction }) {
  return (
    <span className={s.actionText}>
      <CardLabel card={a.card} />
      {a.captured.length > 0 ? (
        <>
          <span className={s.takes}>takes</span>
          {a.captured.map((c) => <CardLabel key={c.id} card={c} />)}
        </>
      ) : (
        <span className={s.takes}>on the table</span>
      )}
    </span>
  );
}

export function decisionStats(d: Decision) {
  const values = d.actions.map((a) => a.value).filter((v): v is number => v !== null);
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => b - a);
  const best = sorted[0] ?? 0;
  const second = sorted[1];
  const chosen = d.chosen_index !== null ? d.actions[d.chosen_index]?.value ?? null : null;
  return {
    best,
    margin: second === undefined ? null : best - second,
    entropy: d.kind === "probabilities" ? entropy(values) : null,
    chosen,
    chosenIsBest: chosen !== null && Math.abs(chosen - best) < 1e-9,
    count: values.length,
  };
}

/**
 * One row per legal move: a thin bar for the agent's probability or
 * Q-value, the value as text, and the chosen move marked in words as well
 * as colour. Q-values are drawn from a zero baseline (they can be negative).
 */
export function DecisionChart({ decision, onHover }: { decision: Decision; onHover?: (a: DecisionAction | null) => void }) {
  const values = decision.actions.map((a) => a.value ?? 0);
  const isQ = decision.kind === "q_values";
  const lo = isQ ? Math.min(0, ...values) : 0;
  const hi = isQ ? Math.max(0, ...values) : 1;
  const span = hi - lo || 1;
  const zero = ((0 - lo) / span) * 100;
  const stats = decisionStats(decision);

  return (
    <figure className={s.decision}>
      <figcaption className={s.decisionCaption}>
        {KIND_TEXT[decision.kind]}
        {decision.details.algo && <> ({decision.details.algo.toUpperCase()}{decision.details.deterministic === false ? ", sampling" : ", plays the highest"})</>}
      </figcaption>

      {stats && (
        <dl className={s.decisionStats}>
          {decision.kind === "probabilities" ? (
            <>
              <div><dt>Top move</dt><dd>{pct(stats.best)}</dd></div>
              <div><dt>Lead over the next</dt><dd>{stats.margin === null ? "only move" : pct(stats.margin)}</dd></div>
              <div><dt>Entropy</dt><dd>{stats.entropy!.toFixed(2)} nats</dd></div>
            </>
          ) : (
            <>
              <div><dt>Best Q</dt><dd>{stats.best.toFixed(3)}</dd></div>
              <div><dt>Gap to the next</dt><dd>{stats.margin === null ? "only move" : stats.margin.toFixed(3)}</dd></div>
            </>
          )}
          <div><dt>Legal moves</dt><dd>{decision.actions.length}</dd></div>
        </dl>
      )}

      <ul className={s.bars}>
        {decision.actions.map((a) => {
          const chosen = a.index === decision.chosen_index;
          const v = a.value;
          const left = v === null ? 0 : ((Math.min(v, 0) - lo) / span) * 100;
          const width = v === null ? 0 : (Math.abs(v) / span) * 100;
          return (
            <li
              key={a.index}
              className={s.barRow}
              data-chosen={chosen || undefined}
              onMouseEnter={() => onHover?.(a)}
              onMouseLeave={() => onHover?.(null)}
              onFocus={() => onHover?.(a)}
              onBlur={() => onHover?.(null)}
              tabIndex={onHover ? 0 : undefined}
            >
              <ActionText a={a} />
              <span className={s.barTrack}>
                {isQ && <span className={s.zeroLine} style={{ left: `${zero}%` }} aria-hidden />}
                {v !== null && (
                  <span
                    className={s.bar}
                    data-negative={v < 0 || undefined}
                    style={{ left: `${left}%`, width: `max(${width}%, 2px)` }}
                  />
                )}
              </span>
              <span className={s.barValue}>
                {v === null ? "n/a" : isQ ? v.toFixed(3) : pct(v)}
              </span>
              <span className={s.chosenTag}>{chosen ? "Chosen" : ""}</span>
            </li>
          );
        })}
      </ul>
    </figure>
  );
}
