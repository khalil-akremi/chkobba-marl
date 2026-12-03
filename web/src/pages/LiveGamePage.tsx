import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { View } from "../api/types";
import { PageHeader } from "../components/layout/AppShell";
import { DecisionChart } from "../components/game/DecisionChart";
import { EventLog, MoveSentence } from "../components/game/EventLog";
import { PlaybackControls, SPEEDS, tempoFor } from "../components/game/PlaybackControls";
import { ScoreBoard } from "../components/game/ScoreBoard";
import { GameTable } from "../components/table/GameTable";
import { EmptyState, Notice, Panel, StatusPill } from "../components/ui";
import { setCurrentGame, useCurrentGame } from "../game/currentGame";
import { bottomSeatFor } from "../game/seats";
import { useLiveGame } from "../game/useLiveGame";
import { useAsync } from "../lib/useAsync";
import { ViewPicker } from "../components/game/ViewPicker";
import s from "./pages.module.css";

export function LiveGamePage() {
  const { gameId } = useParams();
  const remembered = useCurrentGame();
  const navigate = useNavigate();

  useEffect(() => {
    if (!gameId && remembered) navigate(`/games/${remembered}`, { replace: true });
  }, [gameId, remembered, navigate]);
  useEffect(() => { if (gameId) setCurrentGame(gameId); }, [gameId]);

  if (!gameId) return <NoGame />;
  return <LiveGame key={gameId} gameId={gameId} />;
}

function NoGame() {
  const games = useAsync(() => api.listGames(), []);
  const latest = games.data?.[games.data.length - 1];
  return (
    <>
      <PageHeader title="Live game" />
      <EmptyState
        title="No game is open"
        action={
          <div className={s.row}>
            <Link to="/" className={s.linkButton}>Set up a match</Link>
            {latest && <Link to={`/games/${latest.game_id}`} className={s.linkQuiet}>Open the latest game on the server</Link>}
          </div>
        }
      >
        Deal a match first, then watch it here move by move.
      </EmptyState>
    </>
  );
}

function LiveGame({ gameId }: { gameId: string }) {
  const [view, setView] = useState<View>("spectator");
  const [delay, setDelay] = useState(SPEEDS[1]!.delay);
  const { game, connection, refusal, send, clearCommandError } = useLiveGame(gameId, view);
  const { state, summary, status, lastMove, events, commandError } = game;

  useEffect(() => {
    if (!commandError) return;
    const t = setTimeout(clearCommandError, 5000);
    return () => clearTimeout(t);
  }, [commandError, clearCommandError]);

  if (refusal) {
    return (
      <>
        <PageHeader title="Live game" />
        <EmptyState title="This game can't be shown" action={<Link to="/" className={s.linkButton}>Set up a new match</Link>}>
          {refusal}
        </EmptyState>
      </>
    );
  }

  const playing = status === "running";
  const done = status === "finished" || status === "error";
  const agents = summary?.agents ?? [];
  const decision = lastMove?.decision ?? null;

  const setSpeed = (d: number) => {
    setDelay(d);
    if (playing) send({ command: "resume", delay_ms: d });
  };

  return (
    <>
      <PageHeader
        title="Live game"
        lead={summary ? <>Seed {summary.seed}. {agents[0]?.label} and {agents[2]?.label} against {agents[1]?.label} and {agents[3]?.label}.</> : "Connecting to the table"}
      >
        <StatusPill status={status} />
        <ViewPicker value={view} onChange={setView} allowOmniscient={summary?.allow_omniscient ?? true} />
      </PageHeader>

      {connection === "closed" && <Notice tone="error" title="Connection lost">Reconnecting to the game server.</Notice>}
      {summary?.error && <Notice tone="error" title="The game stopped">{summary.error}</Notice>}

      <div className={s.liveGrid}>
        <div className={s.stack}>
          {state ? (
            <GameTable state={state} agents={agents} lastMove={lastMove} bottomSeat={bottomSeatFor(view)} tempo={tempoFor(delay)} />
          ) : (
            <div className={s.tablePlaceholder} aria-busy="true">Setting the table</div>
          )}
          <div className={s.controlBar}>
            <PlaybackControls
              playing={playing}
              canStep={!done}
              onPlay={() => send({ command: "resume", delay_ms: delay })}
              onPause={() => send({ command: "pause" })}
              onStep={() => send({ command: "step" })}
              speed={delay}
              onSpeed={setSpeed}
              disabled={connection !== "open"}
            />
            <p className={s.lastMove} aria-live="polite">
              {lastMove ? (<>Player {lastMove.player_id} <MoveSentence e={lastMove} />.</>) :
                state?.round_over ? "Round over. Next move deals the next round." :
                  state ? `Player ${state.current_player} opens.` : ""}
            </p>
            {commandError && <p className={s.fieldError} role="alert">{commandError}</p>}
          </div>
        </div>

        <aside className={s.stack}>
          <Panel title="Score">{state && <ScoreBoard state={state} />}</Panel>

          <Panel
            title="Last decision"
            hint={lastMove ? `Player ${lastMove.player_id}, ${lastMove.agent}` : undefined}
            actions={<Link className={s.linkQuiet} to={`/analysis/${gameId}`}>All decisions</Link>}
          >
            {!lastMove ? (
              <p className={s.muted}>No move played yet.</p>
            ) : decision ? (
              <DecisionChart decision={decision} />
            ) : (
              <p className={s.muted}>
                {view === "spectator"
                  ? "Decisions reveal the mover's hand, so spectators don't see them. Switch to the all-hands view or that player's view."
                  : `Only player ${lastMove.player_id} (or the all-hands view) sees this decision.`}
              </p>
            )}
          </Panel>

          <Panel title="Moves" actions={done ? <Link className={s.linkQuiet} to={`/replay/${gameId}`}>Replay</Link> : undefined}>
            <EventLog events={events} />
          </Panel>

          {done && (
            <div className={s.row}>
              <Link to={`/replay/${gameId}`} className={s.linkButton}>Replay this game</Link>
              <Link to="/" className={s.linkQuiet}>Set up another match</Link>
            </div>
          )}
        </aside>
      </div>
    </>
  );
}
