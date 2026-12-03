import { AnimatePresence, motion } from "motion/react";
import type { AgentInfo, GameState, MoveEvent, Seat } from "../../api/types";
import { teamOf, type Side } from "../../game/seats";
import { PlayingCard } from "../cards/PlayingCard";
import { StarIcon } from "../ui/Icons";
import type { CardHighlight } from "./GameTable";
import s from "./table.module.css";

interface Props {
  seat: Seat;
  side: Side;
  state: GameState;
  agent?: AgentInfo;
  active: boolean;
  lastMove: MoveEvent | null;
  tempo: number;
  highlights?: Map<number, CardHighlight>;
}

/** Whose cards are visible to this view: own hand (player view) or all (omniscient). */
function visibleHand(state: GameState, seat: Seat) {
  if (state.hands) return state.hands[seat];
  if (state.seat === seat && state.hand) return state.hand;
  return null;
}

export function agentCaption(agent?: AgentInfo): string {
  if (!agent) return "";
  if (agent.type === "checkpoint") {
    const mode = agent.deterministic === false ? "sampling" : "greedy";
    return `${(agent.algo ?? "trained").toUpperCase()} policy, ${mode}`;
  }
  return "Baseline";
}

export function SeatPanel({ seat, side, state, agent, active, lastMove, tempo, highlights }: Props) {
  const team = teamOf(seat);
  const hand = visibleHand(state, seat);
  const size = side === "bottom" ? "m" : "s";
  const justPlayed = lastMove?.player_id === seat;

  return (
    <div className={s.seat} data-side={side} data-team={team} data-active={active || undefined}>
      <div className={s.plate}>
        <span className={s.seatNo} aria-hidden>{seat}</span>
        <div className={s.plateText}>
          <span className={s.agentName} title={agent?.checkpoint ?? undefined}>{agent?.label ?? `Seat ${seat}`}</span>
          <span className={s.agentKind}>
            Player {seat}, team {team}{agent ? `. ${agentCaption(agent)}` : ""}
          </span>
        </div>
        {active && <span className={s.toPlay}>To play</span>}
      </div>

      <div className={s.hand} aria-label={`Player ${seat} hand: ${state.hand_sizes[seat]} cards`} role="group">
        <AnimatePresence initial={false} mode="popLayout">
          {hand
            ? hand.map((card) => (
              <motion.div
                key={card.id}
                layout
                className={s.handCard}
                exit={{ opacity: 0, y: side === "bottom" ? -24 : 0, scale: 0.9, transition: { duration: tempo * 0.6 } }}
                transition={{ duration: tempo }}
              >
                <PlayingCard card={card} size={size} highlight={highlights?.get(card.id) ?? null} />
              </motion.div>
            ))
            : Array.from({ length: state.hand_sizes[seat] }, (_, i) => (
              <motion.div key={`back-${i}`} layout className={s.handCard}
                exit={{ opacity: 0, transition: { duration: tempo * 0.6 } }} transition={{ duration: tempo }}>
                <PlayingCard size={size} />
              </motion.div>
            ))}
        </AnimatePresence>
      </div>

      <div className={s.pile}>
        <span className={s.pileStack} data-empty={state.captured_counts[seat] === 0 || undefined} aria-hidden>
          <motion.span
            key={state.captured_counts[seat]}
            initial={justPlayed && lastMove?.action.is_capture ? { scale: 1.25 } : false}
            animate={{ scale: 1 }}
            transition={{ duration: tempo }}
          >
            {state.captured_counts[seat]}
          </motion.span>
        </span>
        <span className={s.pileText}>captured</span>
        {state.chkobbas[seat] > 0 && (
          <span className={s.stars} title={`${state.chkobbas[seat]} chkobba`}>
            {Array.from({ length: Math.min(state.chkobbas[seat], 6) }, (_, i) => <StarIcon key={i} />)}
            {state.chkobbas[seat] > 6 && <span>+{state.chkobbas[seat] - 6}</span>}
            <span className="visually-hidden">{state.chkobbas[seat]} chkobba</span>
          </span>
        )}
      </div>
    </div>
  );
}
