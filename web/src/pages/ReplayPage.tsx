import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError } from "../api/client";
import type { View } from "../api/types";
import { DecisionChart } from "../components/game/DecisionChart";
import { EventLog, MoveSentence } from "../components/game/EventLog";
import { PlaybackControls, SPEEDS, tempoFor } from "../components/game/PlaybackControls";
import { ScoreBoard } from "../components/game/ScoreBoard";
import { ViewPicker } from "../components/game/ViewPicker";
import { PageHeader } from "../components/layout/AppShell";
import { GameTable } from "../components/table/GameTable";
import { Button, EmptyState, Notice, Panel } from "../components/ui";
import { DownloadIcon, UploadIcon } from "../components/ui/Icons";
import { setCurrentGame } from "../game/currentGame";
import { downloadRecording, framesOf, makeRecording, parseRecording, RecordingError, type Recording } from "../game/recording";
import { bottomSeatFor } from "../game/seats";
import { useAsync } from "../lib/useAsync";
import s from "./pages.module.css";

export function ReplayPage() {
  const { gameId } = useParams();
  const [file, setFile] = useState<Recording | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [view, setView] = useState<View>("omniscient");

  useEffect(() => { if (gameId) setCurrentGame(gameId); }, [gameId]);

  const server = useAsync(async () => {
    if (!gameId || file) return null;
    const game = await api.game(gameId);
    const v: View = view === "omniscient" && !game.allow_omniscient ? "spectator" : view;
    const h = await api.history(gameId, v, true);
    return makeRecording(game, v, h.events);
  }, [gameId, view, file]);

  const recording = file ?? server.data ?? null;

  const input = useRef<HTMLInputElement>(null);
  const openFile = async (f: File) => {
    try {
      setFile(parseRecording(await f.text()));
      setFileError(null);
    } catch (e) {
      setFileError(e instanceof RecordingError ? e.message : "The file could not be read.");
    }
  };

  const fileInput = (
    <input ref={input} type="file" accept="application/json,.json" hidden
      onChange={(e) => { const f = e.target.files?.[0]; if (f) void openFile(f); e.target.value = ""; }} />
  );

  if (!gameId && !file) {
    return (
      <>
        <PageHeader title="Replay" lead="Step through a game move by move, from the server or from a recording you exported earlier." />
        {fileInput}
        {fileError && <Notice tone="error" title="That file can't be replayed">{fileError}</Notice>}
        <ServerGames onOpenFile={() => input.current?.click()} />
      </>
    );
  }

  return (
    <>
      {fileInput}
      {fileError && <Notice tone="error" title="That file can't be replayed">{fileError}</Notice>}
      {server.error && !file ? (
        <>
          <PageHeader title="Replay" />
          <EmptyState title="This game isn't on the server" action={
            <div className={s.row}>
              <Button icon={<UploadIcon />} onClick={() => input.current?.click()}>Open a recording</Button>
              <Link to="/replay" className={s.linkQuiet}>Choose another game</Link>
            </div>}>
            {server.error instanceof ApiError && server.error.status === 404
              ? "Games live in memory and disappear when the server restarts. Open an exported recording instead."
              : server.error.message}
          </EmptyState>
        </>
      ) : recording ? (
        <Player
          key={`${recording.game.game_id}-${recording.view}-${recording.exported_at}`}
          recording={recording}
          fromFile={!!file}
          view={view}
          onView={(v) => { setFile(null); setView(v); }}
          onOpenFile={() => input.current?.click()}
        />
      ) : (
        <PageHeader title="Replay" lead="Loading the game record" />
      )}
    </>
  );
}

function ServerGames({ onOpenFile }: { onOpenFile: () => void }) {
  const games = useAsync(() => api.listGames(), []);
  const list = games.data ?? [];
  return (
    <div className={s.stack}>
      <div className={s.row}>
        <Button icon={<UploadIcon />} onClick={onOpenFile}>Open a recording</Button>
      </div>
      <Panel title="Games on the server">
        {games.error ? <p className={s.muted}>{games.error.message}</p> : list.length === 0 ? (
          <EmptyState title="Nothing to replay yet" action={<Link to="/" className={s.linkButton}>Set up a match</Link>} />
        ) : (
          <ul className={s.gameList}>
            {[...list].reverse().map((g) => (
              <li key={g.game_id}>
                <div className={s.gameListMain}>
                  <p className={s.gameMatchup}>{g.agents[0]?.label} & {g.agents[2]?.label}<span className={s.versus}>against</span>{g.agents[1]?.label} & {g.agents[3]?.label}</p>
                  <p className={s.muted}>{g.match_scores[0]}–{g.match_scores[1]}, {g.turn} moves, seed {g.seed}</p>
                </div>
                <Link to={`/replay/${g.game_id}`} className={s.linkButton}>Replay</Link>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  );
}

function Player({ recording, fromFile, view, onView, onOpenFile }: {
  recording: Recording; fromFile: boolean; view: View; onView: (v: View) => void; onOpenFile: () => void;
}) {
  const frames = useMemo(() => framesOf(recording.events), [recording]);
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [delay, setDelay] = useState(SPEEDS[1]!.delay);
  const last = frames.length - 1;
  const frame = frames[Math.min(i, last)];

  useEffect(() => {
    if (!playing) return;
    if (i >= last) { setPlaying(false); return; }
    const t = setTimeout(() => setI((x) => Math.min(x + 1, last)), Math.max(delay, 60));
    return () => clearTimeout(t);
  }, [playing, i, last, delay]);

  // Keyboard: ← → step, space plays/pauses (ignored while typing).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      if (e.key === "ArrowRight") { setPlaying(false); setI((x) => Math.min(x + 1, last)); }
      else if (e.key === "ArrowLeft") { setPlaying(false); setI((x) => Math.max(x - 1, 0)); }
      else if (e.key === " ") { e.preventDefault(); setPlaying((p) => !p); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [last]);

  const rounds = useMemo(() => frames.flatMap((f, idx) => (f.event.type === "round_started" ? [idx] : [])), [frames]);

  if (!frame) return <EmptyState title="This recording has no positions to show" />;
  const g = recording.game;
  const move = frame.move;

  return (
    <>
      <PageHeader
        title="Replay"
        lead={<>{g.agents[0]?.label} and {g.agents[2]?.label} against {g.agents[1]?.label} and {g.agents[3]?.label}. Seed {g.seed}{fromFile ? ", from a recording file" : ""}.</>}
      >
        <ViewPicker value={fromFile ? recording.view : view} onChange={onView} allowOmniscient={g.allow_omniscient} />
        <Button size="small" icon={<DownloadIcon />} onClick={() => downloadRecording(recording)}>Export</Button>
        <Button size="small" variant="quiet" icon={<UploadIcon />} onClick={onOpenFile}>Open</Button>
      </PageHeader>

      <div className={s.liveGrid}>
        <div className={s.stack}>
          <GameTable state={frame.state} agents={g.agents} lastMove={move} bottomSeat={bottomSeatFor(recording.view)}
            tempo={tempoFor(playing ? delay : 600)} />
          <div className={s.controlBar}>
            <PlaybackControls
              playing={playing}
              canStep={i < last}
              canBack={i > 0}
              onPlay={() => { if (i >= last) setI(0); setPlaying(true); }}
              onPause={() => setPlaying(false)}
              onStep={() => setI((x) => Math.min(x + 1, last))}
              onBack={() => setI((x) => Math.max(x - 1, 0))}
              onFirst={() => { setPlaying(false); setI(0); }}
              onLast={() => { setPlaying(false); setI(last); }}
              speed={delay}
              onSpeed={setDelay}
            />
            <div className={s.scrubber}>
              <label htmlFor="replay-pos" className="visually-hidden">Position in the game</label>
              <input id="replay-pos" type="range" min={0} max={last} value={i}
                onChange={(e) => { setPlaying(false); setI(Number(e.target.value)); }}
                aria-valuetext={`Move ${frame.state.turn}, round ${frame.state.round}`} />
              <div className={s.roundTicks} aria-hidden>
                {rounds.map((idx) => <span key={idx} style={{ left: `${(idx / Math.max(last, 1)) * 100}%` }} />)}
              </div>
              <p className={s.scrubLabel}>
                Move {frame.state.turn} of {frames[last]!.state.turn}, round {frame.state.round}
              </p>
            </div>
            <p className={s.lastMove} aria-live="polite">
              {move ? <>Player {move.player_id} <MoveSentence e={move} />.</>
                : frame.event.type === "round_started" ? `Round ${frame.state.round} dealt.`
                  : frame.event.type === "game_over" ? `Team ${frame.state.winner} wins.` : "Opening deal."}
            </p>
          </div>
        </div>

        <aside className={s.stack}>
          <Panel title="Score"><ScoreBoard state={frame.state} /></Panel>
          <Panel title="Decision" hint={move ? `Player ${move.player_id}, ${move.agent}` : undefined}>
            {move?.decision ? <DecisionChart decision={move.decision} /> : (
              <p className={s.muted}>{move ? "Not visible from this view." : "Step to a move to see what the agent weighed."}</p>
            )}
          </Panel>
          <Panel title="Moves" hint="Select a move to jump to it.">
            <EventLog
              events={recording.events}
              selectedSeq={frame.event.seq}
              follow={false}
              onSelect={(e) => {
                const idx = frames.findIndex((f) => f.event.seq === e.seq);
                if (idx >= 0) { setPlaying(false); setI(idx); }
              }}
              filter={(e) => e.type !== "status"}
            />
          </Panel>
        </aside>
      </div>
    </>
  );
}
