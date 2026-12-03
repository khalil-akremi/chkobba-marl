import { useEffect, useRef } from "react";
import type { GameEvent, MoveEvent } from "../../api/types";
import { CardLabel } from "../cards/PlayingCard";
import { StarIcon } from "../ui/Icons";
import s from "./game.module.css";

export function MoveSentence({ e }: { e: MoveEvent }) {
  const captured = e.action.captured;
  return (
    <>
      {captured.length ? "plays " : "lays down "}
      <CardLabel card={e.action.card} />
      {captured.length > 0 && (
        <>
          {" and takes "}
          {captured.map((c, i) => <span key={c.id}>{i > 0 && " "}<CardLabel card={c} /></span>)}
        </>
      )}
    </>
  );
}

function Row({ e }: { e: GameEvent }) {
  switch (e.type) {
    case "game_started":
      return <span className={s.logNote}>Match started, seed {e.seed}, player {e.starting_player} opens.</span>;
    case "round_started":
      return <span className={s.logNote}>Round {e.round} dealt, player {e.starting_player} opens.</span>;
    case "move":
      return (
        <span>
          <span className={s.logSeat} data-team={e.team_id}>P{e.player_id}</span>{" "}
          <MoveSentence e={e} />
          {e.is_chkobba && <span className={s.logChkobba}><StarIcon /> chkobba</span>}
          {e.table_sweep.map((sw) => (
            <span key={sw.player_id} className={s.logNote}>
              {" "}Leftovers ({sw.cards.length}) go to player {sw.player_id}.
            </span>
          ))}
          {e.round_over && e.score_changes.round_scores && (
            <span className={s.logRoundEnd}>
              Round over: team 0 +{e.score_changes.round_scores["0"].total}, team 1 +{e.score_changes.round_scores["1"].total}
            </span>
          )}
        </span>
      );
    case "game_over":
      return <span className={s.logRoundEnd}>Team {e.winner} wins {e.match_scores[0]}–{e.match_scores[1]} after {e.rounds} rounds.</span>;
    case "status":
      return <span className={s.logNote}>
        {e.agent_changed ? `Seat ${e.agent_changed.seat} is now ${e.agent_changed.label}.` : e.status === "running" ? "Autoplay on." : "Paused."}
      </span>;
    case "error":
      return <span className={s.logError}>Game stopped: {e.message}</span>;
  }
}

/**
 * Chronological list of events; follows the newest unless the reader has
 * scrolled up. `selectedSeq` + `onSelect` make rows clickable (replay/analysis).
 */
export function EventLog({ events, selectedSeq, onSelect, follow = true, filter }: {
  events: GameEvent[];
  selectedSeq?: number | null;
  onSelect?: (e: GameEvent) => void;
  follow?: boolean;
  filter?: (e: GameEvent) => boolean;
}) {
  const box = useRef<HTMLOListElement>(null);
  const pinned = useRef(true);
  const shown = filter ? events.filter(filter) : events;

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    if (selectedSeq != null) {
      // Scroll only the list (scrollIntoView would also move the page).
      const row = el.querySelector<HTMLElement>(`[data-seq="${selectedSeq}"]`);
      if (row) {
        const top = row.offsetTop; // .log is position: relative
        if (top < el.scrollTop) el.scrollTop = top;
        else if (top + row.offsetHeight > el.scrollTop + el.clientHeight) el.scrollTop = top + row.offsetHeight - el.clientHeight;
      }
    } else if (follow && pinned.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [shown.length, selectedSeq, follow]);

  return (
    <ol
      ref={box}
      className={s.log}
      onScroll={(ev) => {
        const el = ev.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
      }}
    >
      {shown.map((e) => (
        <li key={e.seq} data-seq={e.seq} data-selected={e.seq === selectedSeq || undefined}>
          {e.type === "move" && <span className={s.logTurn}>{e.turn}</span>}
          {onSelect ? (
            <button type="button" className={s.logButton} onClick={() => onSelect(e)}><Row e={e} /></button>
          ) : (
            <Row e={e} />
          )}
        </li>
      ))}
    </ol>
  );
}
