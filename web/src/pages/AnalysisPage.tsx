import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { DecisionAction, Seat, View } from "../api/types";
import { DecisionChart } from "../components/game/DecisionChart";
import { MoveSentence } from "../components/game/EventLog";
import { ViewPicker } from "../components/game/ViewPicker";
import { PageHeader } from "../components/layout/AppShell";
import { GameTable, highlightsForAction } from "../components/table/GameTable";
import { Button, EmptyState, Notice, Panel, Segmented, TeamChip } from "../components/ui";
import { summariseSeats } from "../game/analysis";
import { setCurrentGame, useCurrentGame } from "../game/currentGame";
import { framesOf } from "../game/recording";
import { bottomSeatFor, SEATS, teamOf } from "../game/seats";
import { pct } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import s from "./pages.module.css";

const KIND_LABEL = { probabilities: "Policy probabilities", q_values: "Q-values", none: "No scores (baseline)", hidden: "Hidden from this view" };

export function AnalysisPage() {
  const { gameId } = useParams();
  const remembered = useCurrentGame();
  useEffect(() => { if (gameId) setCurrentGame(gameId); }, [gameId]);

  if (!gameId) {
    return (
      <>
        <PageHeader title="Agent analysis" lead="See what each agent weighed at every move: its legal options and the probability or value it gave each one." />
        <EmptyState title="Pick a game to analyse" action={
          <div className={s.row}>
            {remembered && <Link to={`/analysis/${remembered}`} className={s.linkButton}>Analyse the last game you opened</Link>}
            <Link to="/" className={s.linkQuiet}>Set up a match</Link>
          </div>} />
      </>
    );
  }
  return <Analysis key={gameId} gameId={gameId} />;
}

function Analysis({ gameId }: { gameId: string }) {
  const [view, setView] = useState<View>("omniscient");
  const [seatFilter, setSeatFilter] = useState<Seat | "all">("all");
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<DecisionAction | null>(null);

  const data = useAsync(async () => {
    const game = await api.game(gameId);
    const v: View = view === "omniscient" && !game.allow_omniscient ? "spectator" : view;
    const h = await api.history(gameId, v, true);
    return { game, view: v, events: h.events };
  }, [gameId, view]);

  const frames = useMemo(() => framesOf(data.data?.events ?? []), [data.data]);
  const moveFrames = useMemo(() => frames.filter((f) => f.move), [frames]);
  const shown = moveFrames.filter((f) => seatFilter === "all" || f.move!.player_id === seatFilter);
  const summaries = useMemo(
    () => summariseSeats(moveFrames.map((f) => f.move!), data.data?.game.agents ?? []),
    [moveFrames, data.data],
  );

  // Default selection: the latest visible decision of a trained agent, else the latest move.
  useEffect(() => {
    if (selected !== null || moveFrames.length === 0) return;
    const scored = [...moveFrames].reverse().find((f) => f.move!.decision && f.move!.decision.kind !== "none");
    setSelected((scored ?? moveFrames[moveFrames.length - 1]!).event.seq);
  }, [moveFrames, selected]);

  if (data.error) {
    return (
      <>
        <PageHeader title="Agent analysis" />
        <EmptyState title="This game isn't on the server" action={<Link to="/" className={s.linkButton}>Set up a match</Link>}>
          {data.error.message}
        </EmptyState>
      </>
    );
  }
  if (!data.data) return <PageHeader title="Agent analysis" lead="Loading decisions" />;

  const { game } = data.data;
  const frame = moveFrames.find((f) => f.event.seq === selected) ?? null;
  const move = frame?.move ?? null;
  const highlight = hovered ? highlightsForAction(hovered.card, hovered.captured)
    : move ? highlightsForAction(move.action.card, move.action.captured) : undefined;

  return (
    <>
      <PageHeader
        title="Agent analysis"
        lead={<>{moveFrames.length} moves so far in game seed {game.seed}. Choose a move to see the position the agent faced and how it scored each legal option.</>}
      >
        <ViewPicker value={data.data.view} onChange={(v) => { setView(v); setSelected(null); }} allowOmniscient={game.allow_omniscient} />
        <Button size="small" variant="quiet" onClick={data.reload}>Refresh</Button>
      </PageHeader>

      {data.data.view === "spectator" && (
        <Notice title="Spectators can't see decisions">
          A decision lists the mover's options, which reveals their hand. Pick the all-hands view or a player's view.
        </Notice>
      )}

      <div className={s.seatSummaries}>
        {summaries.map((sum) => (
          <div key={sum.seat} className={s.seatSummaryCard} data-team={teamOf(sum.seat)}>
            <TeamChip team={teamOf(sum.seat)}>Player {sum.seat}</TeamChip>
            <p className={s.summaryAgent}>{sum.agent}</p>
            <p className={s.muted}>{KIND_LABEL[sum.kind]}</p>
            <dl className={s.summaryStats}>
              <div><dt>Moves</dt><dd>{sum.moves}</dd></div>
              {sum.meanChosenProbability !== null && (
                <div><dt>Mean probability of the move played</dt><dd>{pct(sum.meanChosenProbability)}</dd></div>
              )}
              {sum.playedTopShare !== null && (
                <div><dt>Played its top-scored move</dt><dd>{pct(sum.playedTopShare, 0)}</dd></div>
              )}
              {sum.visible > 0 && <div><dt>Only one legal move</dt><dd>{sum.forced}</dd></div>}
            </dl>
          </div>
        ))}
      </div>

      <div className={s.analysisGrid}>
        <Panel
          title="Moves"
          actions={
            <Segmented label="Show moves of" value={seatFilter} onChange={setSeatFilter}
              options={[{ value: "all" as const, label: "All" }, ...SEATS.map((p) => ({ value: p, label: `P${p}` }))]} />
          }
        >
          {shown.length === 0 ? <p className={s.muted}>No moves yet.</p> : (
            <ol className={s.moveList}>
              {shown.map((f) => {
                const m = f.move!;
                const d = m.decision;
                const chosen = d && d.chosen_index !== null ? d.actions[d.chosen_index] : undefined;
                return (
                  <li key={m.seq}>
                    <button type="button" aria-pressed={m.seq === selected} onClick={() => setSelected(m.seq)}>
                      <span className={s.moveTurn}>{m.turn}</span>
                      <span className={s.moveSeat} data-team={m.team_id}>P{m.player_id}</span>
                      <span className={s.moveText}><MoveSentence e={m} /></span>
                      <span className={s.moveScore}>
                        {!d ? "hidden" : d.kind === "none" ? "" : chosen?.value == null ? "" :
                          d.kind === "probabilities" ? pct(chosen.value, 0) : chosen.value.toFixed(2)}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
        </Panel>

        <div className={s.stack}>
          {move && frame?.before ? (
            <>
              <Panel title={<>Move {move.turn}: player {move.player_id}</>} hint={`Round ${move.round}, deal ${move.deal}. ${move.agent}.`}>
                <p className={s.positionNote}>The position before the move. Outlined: the card played and the cards it took{hovered ? " (for the option under the pointer)" : ""}.</p>
                <GameTable state={frame.before} agents={game.agents} bottomSeat={bottomSeatFor(data.data.view)} highlights={highlight} still />
              </Panel>
              <Panel title="How the agent scored its options">
                {move.decision ? <DecisionChart decision={move.decision} onHover={setHovered} /> : (
                  <p className={s.muted}>This decision is private to player {move.player_id}. Switch to their view or the all-hands view.</p>
                )}
              </Panel>
            </>
          ) : (
            <Panel title="No move selected"><p className={s.muted}>Choose a move from the list.</p></Panel>
          )}
        </div>
      </div>
    </>
  );
}
