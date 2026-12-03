# Visualisation backend API (Phase 7A)

A FastAPI server that lets an external front-end create Chkobba games between
baseline and trained agents, step through them or let them autoplay, and
stream structured events over a WebSocket.

```powershell
.venv\Scripts\Activate.ps1
python -m api                      # http://127.0.0.1:8000, OpenAPI UI at /docs
python -m api --port 9000 --runs-dir runs --results-dir results
```

| Environment variable | Default | Meaning |
|---|---|---|
| `CHKOBBA_RUNS_DIR` | `runs` | Where checkpoints (`*.pt`), `run.json`, `eval.jsonl` and `final_eval/` are found |
| `CHKOBBA_RESULTS_DIR` | `results` | Benchmark result sets (`<name>/summary.json`) |
| `CHKOBBA_MAX_GAMES` | `64` | Games kept in memory at once |
| `CHKOBBA_CORS_ORIGINS` | `*` | Comma-separated allowed origins for the front-end |

There is no authentication. The server binds to `127.0.0.1` by default, so keep it local.

The `/ws` endpoints need a WebSocket library (`websockets`, in `requirements.txt`). Without one, uvicorn answers every WebSocket request with 404, so `python -m api` refuses to start.

## Layering

```
game/            rules (unchanged)                     ← the only source of legality and scores
agents/, marl/   decisions; BaseAgent.decision_info()  ← probabilities / Q-values
api/session.py   GameSession: engine + 4 agents + event log (no FastAPI, no rules)
api/views.py     full snapshot → per-viewer projection (partial observability)
api/manager.py   async control: locks, autoplay, pause/resume, WebSocket fan-out
api/app.py       HTTP/WebSocket routing only
```

The API contains no game rules and no RL logic:
- Every move goes through `GameEngine.step`.
- Agents receive `Observation.from_engine`.
- Probabilities and Q-values come from `Policy.action_values` (in `marl/`), surfaced through `BaseAgent.decision_info` (in `agents/`).

## Views (partial observability)

Every endpoint that returns game state takes `view`:

| View | Sees |
|---|---|
| `spectator` (default) | Public information only: table, hand sizes, captured-pile sizes, chkobbas, scores, deck size, whose turn it is, round scores |
| `player_0` … `player_3` | Spectator view, plus that seat's own `hand`, plus its `legal_actions` when it is that seat's turn, plus that seat's own decision info |
| `omniscient` | All hands, captured piles, the current legal moves and every decision. Observer/debug view, not player-facing. Disabled per game with `allow_omniscient: false` (then 403) |

Rules that hold for every view:
- The deck order is never exposed, in any view.
- A move's decision info lists the mover's alternatives, so it reveals their hand. It is therefore shown only to `player_<mover>` and `omniscient`; everyone else gets `"decision": null`.
- Captured piles are shown to players as counts, as in `Observation`.
- Tests reshuffle every card a viewer cannot see and check that the viewer's projection does not change (`tests/test_api.py::TestPartialObservability`).

## Endpoints

### Catalogue

| Method & path | Returns |
|---|---|
| `GET /health` | `{status, api_version, games}` |
| `GET /agents` | Selectable agent types: `random`, `greedy`, `heuristic` (baselines), `checkpoint` (trained) |
| `GET /checkpoints` | `[{id, run, name, algo, size_bytes, modified}]`: every `*.pt` under the runs dir. `id` is what you pass as `checkpoint` |
| `GET /runs` | Training runs (directories with `run.json`): `{id, algo, run_name, seed, sharing, total_decisions, started, config_hash, has_eval, has_final_eval, checkpoints}` (config fields from `config.yaml`, `null` if missing) |
| `GET /runs/{run_id}/evaluations` | Training-time evaluation curve parsed from `eval.jsonl`. A partially written last line is skipped |
| `GET /results` | Result sets: `results/<name>` (benchmarks) and `runs/<run>/final_eval` (checkpoint evaluations) |
| `GET /results/{id}` | The `summary.json` of that set (`run` metadata plus `pairings` with win rates, CIs, category points) |

Checkpoints are loaded only from files found under the runs dir. Ids that escape it, such as `../x.pt` or absolute paths, are refused. This matters because `torch.load` unpickles arbitrary objects.

### Games

| Method & path | Body / query | Notes |
|---|---|---|
| `POST /games` | `CreateGameRequest`, `?view=` | 201 → game summary plus `state`. The game starts **paused** at turn 0 |
| `GET /games` | | Summaries of all games |
| `GET /games/{id}` | | Summary: `status`, `seed`, `turn`, `round`, `match_scores`, `winner`, `agents`, `events` |
| `DELETE /games/{id}` | | 204; stops autoplay and closes its WebSockets (code 4410) |
| `PUT /games/{id}/agents/{seat}` | `AgentSpec` | Change a seat's agent. Only while paused (409 while running) |
| `POST /games/{id}/step` | `?view=` | One step (see below) → `{status, events}`. 409 while running or after the end |
| `POST /games/{id}/pause` | | Stops autoplay → summary |
| `POST /games/{id}/resume` | `{delay_ms: 500}` | Autoplay one step every `delay_ms` until paused or finished |
| `GET /games/{id}/state` | `?view=` | `{status, state}` |
| `GET /games/{id}/history` | `?view=&since=0&limit=1000&include_state=false` | `{status, total, events}`: the whole match (the engine's own history is per round) |
| `GET /games/{id}/decisions` | `?view=` | One entry per move: `{seq, turn, round, deal, move, player_id, team_id, agent, action, decision}` |
| `GET /games/{id}/decisions/current` | `?view=` | What the agent to move would choose now (no state change, no RNG). 403 unless `view` is the mover or `omniscient` |

**One step:**
- If the last round has ended, the step starts the next round and emits `round_started`. Rounds therefore stay visible until the client moves on.
- Otherwise the agent to move plays one move, which emits a `move` event (plus `game_over` if the match ended).

```jsonc
// CreateGameRequest
{
  "agents": [                                    // exactly 4, seat order; teams {0,2} vs {1,3}
    {"type": "heuristic"},
    {"type": "checkpoint", "checkpoint": "ippo/main_s1/checkpoints/best.pt",
     "deterministic": true, "label": "IPPO s1"},
    {"type": "greedy", "seed": 5},               // agent RNG seed, default game_seed*10 + seat
    {"type": "random"}
  ],
  "seed": 42,                 // deal seed; random and reported when omitted
  "starting_player": 0,       // opener of round 1 (later rounds rotate)
  "target_score": 21,
  "allow_omniscient": true
}
```

The same seed and agents give the same game. A game also produces the same result as `Simulator.play_match` with identically seeded agents; a test checks this.

Status codes:

| Code | Meaning |
|---|---|
| 404 | Unknown game or result |
| 409 | Not allowed in the current status |
| 403 | View not allowed |
| 422 | Invalid request, unknown agent type or checkpoint |
| 429 | Game limit reached |

Game `status`:

| Status | Meaning |
|---|---|
| `paused` | Initial; manual steps allowed |
| `running` | Autoplay |
| `finished` | Match over |
| `error` | An agent raised, or the engine raised (e.g. open bug B5, a round with no capture). `error` holds the message; the game cannot continue |

## Event format

Every event has `seq` (0, 1, …), `type`, `game_id` and `turn` (moves played so far in the match).

| Type | Extra fields |
|---|---|
| `game_started` | `seed`, `target_score`, `starting_player`, `agents`, `state` |
| `round_started` | `round`, `starting_player`, `state` |
| `move` | See below |
| `game_over` | `winner`, `match_scores`, `rounds`, `state` |
| `status` | `status` (`paused`/`running`), optional `agent_changed` |
| `error` | `message` |

```jsonc
{
  "seq": 37, "type": "move", "game_id": "42efb4677bef",
  "turn": 36,                         // match-level move number (1-based)
  "round": 1, "deal": 3, "move": 36,  // position inside the round
  "player_id": 3, "team_id": 1, "agent": "IPPO s1",
  "action": {"card": Card, "captured": [Card], "is_capture": false,
             "label": "Play 3♦ without capture", "index": 0},   // index = env action id
  "cards_played": [Card],
  "cards_captured": [Card],           // played card + captured table cards; [] for a discard
  "is_chkobba": false,
  "table_sweep": [{"player_id": 2, "cards": [Card]}],  // end-of-round leftovers → last capturer
  "score_changes": {
    "chkobbas": [0, 0],               // per team, this move
    "match_points": [3, 2],           // per team; non-zero only when the round ended
    "round_scores": {"0": {"karta":0,"dinari":1,"bermila":1,"haya":1,"chkobba":0,"total":3},
                     "1": {...}}      // only when the round ended
  },
  "new_deal": false, "round_over": true, "match_over": false, "winner": null,
  "decision": Decision | null,        // null unless the view may see the mover's private data
  "state": State                      // after the move, projected for the view
}
```

`Card` = `{"id": 0..39, "suit": "HEARTS", "symbol": "♥", "rank": "SEVEN", "value": 7, "label": "7♥"}`. The `id` follows `Card.id`: suit order HEARTS, DIAMONDS, CLUBS, SPADES.

`State` fields:
- All views: `turn, round, deal, move, current_player, current_team, starting_player, table, deck_remaining, hand_sizes, captured_counts, chkobbas, last_capture_player, match_scores, target_score, round_scores, round_over, match_over, winner, view`.
- Player views add `seat, team, hand, legal_actions`.
- `omniscient` adds `hands, captured, legal_actions`.
- `current_player` is `null` between rounds.

### Decision info

```jsonc
{
  "agent": "IPPO s1",
  "kind": "probabilities",          // "probabilities" | "q_values" | "none"
  "details": {"type": "checkpoint", "algo": "ippo", "checkpoint": "...",
              "policy_id": "seat_1", "deterministic": true},
  "chosen_index": 0,                // null for /decisions/current
  "actions": [{"card": Card, "captured": [Card], "label": "...", "index": 0, "value": 0.9966}, ...]
}
```

| Agent | `kind` | `value` |
|---|---|---|
| IPPO, MAPPO (and self-play PPO) | `probabilities` | π(a\|o) over the legal moves (sums to 1) |
| DQN | `q_values` | Q(o, a) |
| QMIX | `q_values` | Per-agent utility Q_i(o_i, a), which greedy execution maximises. The mixer is not used at execution, so this is not the team Q_tot |
| Baselines | `none` | `null` |

Actions are listed in the env's canonical order, so `index` matches the PettingZoo action id. Computing decision info consumes no agent RNG, so it never changes play; a test checks this.

## WebSocket: `/games/{id}/ws?view=spectator&since=N`

1. On connect the server sends `{"type": "hello", "view", "game": summary, "state"}`.
2. If `since` is given, the server then replays `events[since:]`.
3. After that it pushes every new event, projected for the view. This includes events caused by HTTP calls and autoplay.

The client may send commands:

```jsonc
{"command": "step"}                       // like POST /step
{"command": "pause"}
{"command": "resume", "delay_ms": 300}
{"command": "state"}                      // → {"type": "state", "status", "state"}
```

An invalid command gets `{"type": "command_error", "command", "message"}` back.

| Close code | Meaning |
|---|---|
| 4404 | Unknown game |
| 4403 | View not allowed |
| 4410 | Game deleted |

## Not in this phase

- **Human players.** Every seat is an agent; there is no endpoint for submitting a move.
- **Persistence.** Games live in memory and are lost on restart; history can be exported via `/history`.
- **Authentication.**
