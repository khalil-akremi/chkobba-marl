import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, ApiError } from "../api/client";
import type { AgentSpec, CheckpointInfo, GameSummary, RunInfo, Seat } from "../api/types";
import { PageHeader } from "../components/layout/AppShell";
import { Button, Checkbox, EmptyState, InputField, Notice, Panel, Segmented, SelectField, StatusPill, TeamChip } from "../components/ui";
import { setCurrentGame } from "../game/currentGame";
import { partnerOf, SEATS, sideOf, teamOf } from "../game/seats";
import { BASELINE_LABELS, checkpointLabel, specLabel, variantOf } from "../lib/agents";
import { useAsync } from "../lib/useAsync";
import { TABLE_PATTERN } from "../styles/patterns";
import s from "./pages.module.css";

type SeatSpecs = [AgentSpec, AgentSpec, AgentSpec, AgentSpec];

const DEFAULT_SPECS: SeatSpecs = [
  { type: "heuristic" }, { type: "greedy" }, { type: "heuristic" }, { type: "greedy" },
];

/** Encodes the select value: "baseline:greedy" or "checkpoint:<id>". */
const specValue = (spec: AgentSpec) => (spec.type === "checkpoint" ? `checkpoint:${spec.checkpoint ?? ""}` : `baseline:${spec.type}`);

function parseSpecValue(value: string, prev: AgentSpec): AgentSpec {
  const [kind, ...rest] = value.split(":");
  const id = rest.join(":");
  if (kind === "checkpoint") return { type: "checkpoint", checkpoint: id, deterministic: prev.deterministic ?? true };
  return { type: id };
}

function groupCheckpoints(checkpoints: CheckpointInfo[], runs: RunInfo[]) {
  const byRun = new Map<string, CheckpointInfo[]>();
  for (const c of checkpoints) byRun.set(c.run, [...(byRun.get(c.run) ?? []), c]);
  // best.pt and last.pt first; then the numbered snapshots, newest first.
  const rank = (n: string) => (n === "best" ? 0 : n === "last" ? 1 : 2);
  return [...byRun.entries()]
    .map(([run, list]) => {
      const info = runs.find((r) => r.id === run);
      return {
        run,
        info,
        variant: variantOf(list[0]?.algo ?? info?.algo, info?.sharing),
        list: [...list].sort((a, b) => rank(a.name) - rank(b.name) || b.name.localeCompare(a.name)),
      };
    })
    .sort((a, b) => a.variant.order - b.variant.order || a.run.localeCompare(b.run));
}

function SeatEditor({ seat, spec, onChange, groups }: {
  seat: Seat;
  spec: AgentSpec;
  onChange: (spec: AgentSpec) => void;
  groups: ReturnType<typeof groupCheckpoints>;
}) {
  const team = teamOf(seat);
  return (
    <div className={s.seatEditor} data-side={sideOf(seat)} data-team={team}>
      <div className={s.seatEditorHead}>
        <span className={s.seatBadge}>{seat}</span>
        <div>
          <p className={s.seatTitle}>Player {seat}</p>
          <TeamChip team={team}>Team {team}, with player {partnerOf(seat)}</TeamChip>
        </div>
      </div>
      <SelectField label="Agent" value={specValue(spec)} onChange={(e) => onChange(parseSpecValue(e.target.value, spec))}>
        <optgroup label="Baselines">
          {Object.entries(BASELINE_LABELS).map(([k, v]) => <option key={k} value={`baseline:${k}`}>{v}</option>)}
        </optgroup>
        {groups.map((g) => (
          <optgroup key={g.run} label={`${g.variant.label}: ${g.run}`}>
            {g.list.map((c) => <option key={c.id} value={`checkpoint:${c.id}`}>{checkpointLabel(c, g.info)}</option>)}
          </optgroup>
        ))}
      </SelectField>
      {spec.type === "checkpoint" && (
        <div className={s.seatOptions}>
          <Segmented
            label={`Player ${seat} action selection`}
            value={spec.deterministic === false ? "sample" : "argmax"}
            onChange={(v) => onChange({ ...spec, deterministic: v === "argmax" })}
            options={[
              { value: "argmax", label: "Best move", title: "Always play the highest-scoring move (as in evaluation)" },
              { value: "sample", label: "Sample", title: "Draw moves from the policy (PPO family)" },
            ]}
          />
        </div>
      )}
      {spec.type === "checkpoint" && <p className={s.seatSummary} title={spec.checkpoint ?? undefined}>{spec.checkpoint}</p>}
    </div>
  );
}

export function ConfigurePage() {
  const navigate = useNavigate();
  const catalogue = useAsync(() => Promise.all([api.checkpoints(), api.runs()]), []);
  const games = useAsync(() => api.listGames(), []);
  const [specs, setSpecs] = useState<SeatSpecs>(DEFAULT_SPECS);
  const [linkPartners, setLinkPartners] = useState(true);
  const [seed, setSeed] = useState("");
  const [starting, setStarting] = useState<Seat>(0);
  const [target, setTarget] = useState(21);
  const [omniscient, setOmniscient] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [checkpoints, runs] = catalogue.data ?? [[], []];
  const groups = useMemo(() => groupCheckpoints(checkpoints, runs), [checkpoints, runs]);

  const setSeat = (seat: Seat, spec: AgentSpec) => {
    setSpecs((prev) => {
      const next = [...prev] as SeatSpecs;
      next[seat] = spec;
      if (linkPartners) next[partnerOf(seat)] = { ...spec };
      return next;
    });
  };

  const seedValid = seed.trim() === "" || /^\d+$/.test(seed.trim());

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const agents = specs.map((sp) => ({ ...sp, label: sp.label ?? specLabel(sp, checkpoints, runs) }));
      const g = await api.createGame({
        agents,
        seed: seed.trim() === "" ? null : Number(seed.trim()),
        starting_player: starting,
        target_score: target,
        allow_omniscient: omniscient,
      });
      setCurrentGame(g.game_id);
      navigate(`/games/${g.game_id}`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      setBusy(false);
    }
  }

  const serverDown = catalogue.error instanceof ApiError && catalogue.error.status === 0;

  return (
    <>
      <PageHeader
        title="Set up a match"
        lead="Choose who sits at each place. Partners face each other: players 0 and 2 against players 1 and 3. Trained agents come from the checkpoints on the game server."
      />

      {serverDown && (
        <Notice tone="error" title="The game server is not running">
          Start it from the project folder with <code>python -m api</code>, then reload this page.
        </Notice>
      )}

      <div className={s.configGrid}>
        <div className={s.seatBoard} style={{ backgroundImage: TABLE_PATTERN }}>
          {SEATS.map((seat) => (
            <SeatEditor key={seat} seat={seat} spec={specs[seat]} onChange={(sp) => setSeat(seat, sp)}
              groups={groups} />
          ))}
          <div className={s.seatBoardCenter}>
            <Checkbox label="Partners play the same agent" checked={linkPartners} onChange={setLinkPartners} />
            {catalogue.loading ? <p className={s.muted}>Loading checkpoints</p> : (
              <p className={s.muted}>{checkpoints.length} checkpoints from {groups.length} training runs</p>
            )}
          </div>
        </div>

        <div className={s.stack}>
          <Panel title="Match">
            <div className={s.formGrid}>
              <InputField
                label="Deal seed (leave empty for a random deal)"
                inputMode="numeric"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                aria-invalid={!seedValid}
                placeholder="Random"
              />
              <InputField label="Points to win" type="number" min={1} max={1000} value={target}
                onChange={(e) => setTarget(Math.max(1, Number(e.target.value) || 21))} />
              <div>
                <p className={s.fieldLabel}>Opens the first round</p>
                <Segmented label="Opening player" value={starting} onChange={(v) => setStarting(v as Seat)}
                  options={SEATS.map((p) => ({ value: p, label: `Player ${p}` }))} />
              </div>
              <Checkbox label="Allow the all-hands view (shows every player's cards)" checked={omniscient} onChange={setOmniscient} />
            </div>
            {!seedValid && <p className={s.fieldError}>The seed must be a whole number.</p>}
            {error && <Notice tone="error" title="The match could not be created">{error}</Notice>}
            <div className={s.formActions}>
              <Button variant="primary" onClick={start} disabled={busy || !seedValid || serverDown}>
                {busy ? "Dealing" : "Deal and open the table"}
              </Button>
            </div>
          </Panel>

          <Panel title="Games on the server" hint="Games are kept in memory until the server restarts."
            actions={<Button size="small" variant="quiet" onClick={games.reload}>Refresh</Button>}>
            <GameList games={games.data ?? []} onDelete={async (id) => { await api.deleteGame(id); games.reload(); }} />
          </Panel>
        </div>
      </div>
    </>
  );
}

function GameList({ games, onDelete }: { games: GameSummary[]; onDelete: (id: string) => void }) {
  if (games.length === 0) {
    return <EmptyState title="No games yet">Deal a match to see it here.</EmptyState>;
  }
  return (
    <ul className={s.gameList}>
      {[...games].reverse().map((g) => (
        <li key={g.game_id}>
          <div className={s.gameListMain}>
            <p className={s.gameMatchup}>
              {g.agents[0]?.label} & {g.agents[2]?.label}
              <span className={s.versus}>against</span>
              {g.agents[1]?.label} & {g.agents[3]?.label}
            </p>
            <p className={s.muted}>
              {g.match_scores[0]}–{g.match_scores[1]}, round {g.round}, seed {g.seed}
            </p>
          </div>
          <StatusPill status={g.status} />
          <div className={s.gameListLinks}>
            <Link to={`/games/${g.game_id}`} onClick={() => setCurrentGame(g.game_id)}>Watch</Link>
            <Link to={`/replay/${g.game_id}`} onClick={() => setCurrentGame(g.game_id)}>Replay</Link>
            <Link to={`/analysis/${g.game_id}`} onClick={() => setCurrentGame(g.game_id)}>Analyse</Link>
            <Button size="small" variant="danger" onClick={() => onDelete(g.game_id)} aria-label={`Delete game ${g.game_id}`}>Delete</Button>
          </div>
        </li>
      ))}
    </ul>
  );
}
