import { motion, useReducedMotion } from "motion/react";
import type { GameState, Team } from "../../api/types";
import { teamSeatsLabel } from "../../game/seats";
import { TeamChip } from "../ui";
import s from "./game.module.css";

const CATEGORIES: { key: "karta" | "dinari" | "bermila" | "haya" | "chkobba"; label: string; hint: string }[] = [
  { key: "karta", label: "Karta", hint: "most cards" },
  { key: "dinari", label: "Dinari", hint: "most diamonds" },
  { key: "bermila", label: "Bermila", hint: "sevens, then sixes" },
  { key: "haya", label: "Haya", hint: "seven of diamonds" },
  { key: "chkobba", label: "Chkobba", hint: "table sweeps" },
];

export function ScoreBoard({ state }: { state: GameState }) {
  const reduce = useReducedMotion();
  const teams: Team[] = [0, 1];
  return (
    <div className={s.scoreboard}>
      <div className={s.scoreRow}>
        {teams.map((t) => {
          const score = state.match_scores[t];
          const won = state.winner === t;
          return (
            <div key={t} className={s.teamScore} data-team={t} data-won={won || undefined}>
              <TeamChip team={t}>Team {t}</TeamChip>
              <motion.span
                key={score}
                className={s.bigScore}
                initial={reduce ? false : { y: -8, opacity: 0.2 }}
                animate={{ y: 0, opacity: 1 }}
                transition={{ duration: 0.3 }}
              >
                {score}
              </motion.span>
              <span className={s.scoreSub}>{teamSeatsLabel(t)}{won ? ", wins the match" : ""}</span>
              <div className={s.track} aria-hidden>
                <span style={{ width: `${Math.min(100, (score / state.target_score) * 100)}%` }} />
              </div>
            </div>
          );
        })}
      </div>
      <p className={s.scoreMeta}>
        First to {state.target_score}. Round {state.round}, deal {state.deal}, move {state.move} of this round.
      </p>

      {state.round_scores && (
        <table className={s.roundTable}>
          <caption>Round {state.round} result</caption>
          <thead>
            <tr><th scope="col">Category</th><th scope="col">Team 0</th><th scope="col">Team 1</th></tr>
          </thead>
          <tbody>
            {CATEGORIES.map((c) => (
              <tr key={c.key}>
                <th scope="row">{c.label} <span>{c.hint}</span></th>
                <td>{state.round_scores!["0"][c.key]}</td>
                <td>{state.round_scores!["1"][c.key]}</td>
              </tr>
            ))}
            <tr className={s.totalRow}>
              <th scope="row">Points this round</th>
              <td>{state.round_scores["0"].total}</td>
              <td>{state.round_scores["1"].total}</td>
            </tr>
          </tbody>
        </table>
      )}
    </div>
  );
}
