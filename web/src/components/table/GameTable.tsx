import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useLayoutEffect, useRef, useState } from "react";
import type { AgentInfo, Card, GameState, MoveEvent, Seat } from "../../api/types";
import { SEATS, sideOf, sideVector, type Side } from "../../game/seats";
import { TABLE_PATTERN } from "../../styles/patterns";
import { PlayingCard } from "../cards/PlayingCard";
import { SeatPanel } from "./SeatPanel";
import s from "./table.module.css";

export type CardHighlight = "chosen" | "captured";

interface Props {
  state: GameState;
  agents: AgentInfo[];
  /** The move that produced `state` (drives the card animations). */
  lastMove?: MoveEvent | null;
  /** Seat drawn at the bottom (player views rotate the table). */
  bottomSeat?: Seat;
  /** Seconds per animation; scale with playback speed. */
  tempo?: number;
  /** Cards to outline, e.g. the analysed action. */
  highlights?: Map<number, CardHighlight>;
  /** Show this state's table instead of animating (static previews). */
  still?: boolean;
}

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 800, h: 560 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      if (entry) setSize({ w: entry.contentRect.width, h: entry.contentRect.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, size] as const;
}

/**
 * The table: four seats around a tiled surface. Purely a picture of the
 * server's state; the only "logic" is mapping the last move's public
 * fields (who played, what was captured) onto animation directions.
 */
export function GameTable({ state, agents, lastMove = null, bottomSeat = 0, tempo = 0.45, highlights, still }: Props) {
  const reduce = useReducedMotion();
  const [ref, size] = useSize<HTMLDivElement>();
  const dur = reduce || still ? 0 : tempo;
  const reach = { x: size.w * 0.36, y: size.h * 0.34 };

  const offset = (side: Side, k = 1) => {
    const v = sideVector(side);
    return { x: v.x * reach.x * k, y: v.y * reach.y * k };
  };

  // Where each card leaving the table goes (to the capturer's side).
  const exitTo = new Map<number, Side>();
  if (lastMove) {
    const capSide = sideOf(lastMove.player_id, bottomSeat);
    for (const c of lastMove.action.captured) exitTo.set(c.id, capSide);
    for (const sw of lastMove.table_sweep) for (const c of sw.cards) exitTo.set(c.id, sideOf(sw.player_id, bottomSeat));
  }
  const moverSide = lastMove ? sideOf(lastMove.player_id, bottomSeat) : null;
  const playedId = lastMove?.action.card.id;

  const current = state.current_player;

  return (
    <div className={s.table} ref={ref} style={{ backgroundImage: TABLE_PATTERN }}>
      {SEATS.map((seat) => (
        <SeatPanel
          key={seat}
          seat={seat}
          side={sideOf(seat, bottomSeat)}
          state={state}
          agent={agents[seat]}
          active={current === seat}
          lastMove={lastMove}
          tempo={dur}
          highlights={highlights}
        />
      ))}

      <div className={s.center}>
        <div className={s.felt} aria-label={`Table: ${state.table.length} cards`} role="group">
          <AnimatePresence custom={exitTo} mode="popLayout">
            {state.table.map((card) => {
              const fromMover = card.id === playedId && moverSide && !lastMove?.action.is_capture;
              return (
                <motion.div
                  key={card.id}
                  layout={!still}
                  custom={exitTo}
                  initial={fromMover ? { ...offset(moverSide), opacity: 0.4, rotate: 8 } : { opacity: 0, scale: 0.85 }}
                  animate={{ x: 0, y: 0, opacity: 1, scale: 1, rotate: 0 }}
                  variants={{
                    leave: (map: Map<number, Side>) => {
                      const side = map.get(card.id);
                      return side
                        ? { ...offset(side, 1.05), opacity: 0, scale: 0.6, transition: { duration: dur * 1.1, ease: "easeIn" as const } }
                        : { opacity: 0, scale: 0.85, transition: { duration: dur * 0.6 } };
                    },
                  }}
                  exit="leave"
                  transition={{ duration: dur, ease: [0.2, 0.8, 0.2, 1] }}
                >
                  <PlayingCard card={card} highlight={highlights?.get(card.id) ?? null} />
                </motion.div>
              );
            })}
          </AnimatePresence>
          {state.table.length === 0 && !state.round_over && (
            <p className={s.emptyTable}>The table is empty</p>
          )}
        </div>

        {/* A capturing card never rests on the table: fly it in and on to the pile. */}
        <AnimatePresence>
          {lastMove?.action.is_capture && moverSide && dur > 0 && (
            <motion.div
              key={`flight-${lastMove.seq}`}
              className={s.flight}
              initial={{ ...offset(moverSide), opacity: 0 }}
              animate={{
                x: [offset(moverSide).x, 0, offset(moverSide, 1.05).x],
                y: [offset(moverSide).y, 0, offset(moverSide, 1.05).y],
                opacity: [0.6, 1, 0],
                scale: [0.9, 1.08, 0.6],
              }}
              transition={{ duration: dur * 2.2, times: [0, 0.45, 1], ease: "easeInOut" }}
            >
              <PlayingCard card={lastMove.action.card} />
            </motion.div>
          )}
        </AnimatePresence>

        <div className={s.deck}>
          {state.deck_remaining > 0 ? (
            <>
              <div className={s.deckStack} aria-hidden>
                <PlayingCard size="s" />
                <PlayingCard size="s" />
              </div>
              <span>{state.deck_remaining} in the deck</span>
            </>
          ) : (
            <span>Deck empty</span>
          )}
        </div>

        <AnimatePresence>
          {lastMove?.is_chkobba && (
            <motion.p
              key={`chkobba-${lastMove.seq}`}
              className={s.chkobba}
              data-team={lastMove.team_id}
              initial={{ opacity: 0, scale: 0.6, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: reduce ? 0 : 0.35, ease: [0.2, 0.8, 0.2, 1] }}
            >
              Chkobba for player {lastMove.player_id}
            </motion.p>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}

export function highlightsForAction(card: Card | undefined, captured: Card[] = []): Map<number, CardHighlight> {
  const m = new Map<number, CardHighlight>();
  if (card) m.set(card.id, "chosen");
  for (const c of captured) m.set(c.id, "captured");
  return m;
}
