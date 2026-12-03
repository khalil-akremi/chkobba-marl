# Web frontend (Phase 7B)

A React + TypeScript app in `web/` for watching, replaying and analysing Chkobba games played by the trained agents, plus a benchmark dashboard. It talks only to the FastAPI backend (`docs/API.md`) and contains no game rules:
- Legality, captures, scores and turn order all come from the server's events and states.
- The frontend only draws them and maps the public fields of the last move to animation directions.

## Running

```powershell
# terminal 1: backend (needs websockets; it is in requirements.txt)
.venv\Scripts\Activate.ps1
python -m api                         # http://127.0.0.1:8000

# terminal 2: frontend
cd web
npm install
npm run dev                           # http://localhost:5173
```

In development Vite proxies `/api/*`, including the WebSocket, to `127.0.0.1:8000`, so no CORS setup is needed.
- `CHKOBBA_API=http://host:port npm run dev` points the proxy at another backend.
- `VITE_API_BASE` sets the API base URL in a production build.

| Command | What it does |
|---|---|
| `npm run typecheck` | `tsc -b` with strict settings and `noUncheckedIndexedAccess` |
| `npm test` | Vitest unit tests (`src/test/`) |
| `npm run build` | Typecheck + production build into `web/dist/` |

## Pages

| Route | Page | Data |
|---|---|---|
| `/` | **Set up a match**: an agent per seat (baselines or any checkpoint, best move or sampling), seed, opener, target, all-hands permission; games on the server | `GET /checkpoints`, `/runs`, `/games`, `POST /games` |
| `/games/:id` | **Live game**: table, score, last decision, move log; play / pause / next move / speed; view switcher | WebSocket `/games/:id/ws?view=…&since=0` (commands `step`, `pause`, `resume`) |
| `/replay/:id?` | **Replay**: first / previous / play / next / last, speed, scrubber with round marks, ←/→/space keys, jump from the log; export and import recordings (JSON) | `GET /games/:id/history?include_state=true` |
| `/analysis/:id?` | **Agent analysis**: per-seat summaries; move list filtered by seat; for the selected move, the position before it (chosen card and captures outlined, or the hovered option's) and every legal option's probability or Q-value | Same history, `decision` fields |
| `/benchmarks` | **Benchmarks**: latest training-time win rate per seed with 95 % CIs, learning-curve small multiples, the baseline benchmark table, final checkpoint evaluations | `GET /runs`, `/runs/:id/evaluations`, `/results`, `/results/:id` |

The nav's Live / Replay / Analysis links follow the last game opened, which is stored in `localStorage`.

## Component architecture

```
web/src/
  api/          types.ts (mirrors docs/API.md), client.ts (fetch + ws URL)
  game/         client-side models, all pure and tested
    liveReducer.ts   server messages → {summary, state, events, lastMove}; dedupes by seq
    useLiveGame.ts   WebSocket hook: replay from seq 0, reconnect with backoff, commands
    recording.ts     replay frames (state + move + state before), export/import validation
    analysis.ts      per-seat decision summaries
    seats.ts         seat → screen side (player views rotate the table), team naming
  lib/          agents.ts (algorithm variants and colours), benchmarks.ts (aggregation), format.ts, useAsync.ts
  components/
    cards/      PlayingCard (face/back, three sizes, highlight), CardLabel (inline)
    table/      GameTable (seats, tiled surface, card flights), SeatPanel (plate, hand, pile, chkobbas)
    game/       ScoreBoard, EventLog, DecisionChart, PlaybackControls, ViewPicker
    charts/     WinRateDotPlot, LearningCurves (hand-written SVG with hover readouts)
    layout/     AppShell (header and nav), PageHeader
    ui/         Button, Segmented, Panel, fields, Notice, EmptyState, StatusPill, TeamChip, icons
  pages/        ConfigurePage, LiveGamePage, ReplayPage, AnalysisPage, BenchmarkPage
  styles/       tokens.css (design tokens), global.css, patterns.ts (tile SVG)
```

Styling uses CSS Modules per component; tokens are CSS custom properties.

### Partial observability in the UI

The view switcher (Spectator, All hands, Player 0–3) is passed to the server; the client never filters secrets itself.
- Hidden hands arrive only as counts and are drawn as card backs.
- A decision arrives as `null` for viewers who may not see it, and the UI says why.
- Player views rotate the table so that player sits at the bottom.
- "All hands" is disabled when a game was created with `allow_omniscient: false`.

### Animation

Built with Motion (`motion/react`) under `MotionConfig reducedMotion="user"`.
- A discard slides from the mover's side onto the table.
- A capture flies the played card to the table centre and on to the mover's pile, while the captured cards leave towards the capturer.
- The end-of-round sweep goes to the last capturer, from `table_sweep`.
- A chkobba gets one badge in the team colour; this is the only celebratory motion.
- Animation length scales with playback speed.

## Design

**Subject.** Chkobba is a Tunisian café game, so the identity comes from Tunisian blue-and-white tilework rather than a casino's green felt.
- The table is a field of tile blue with a faint *khatam* (eight-pointed star) pattern, framed like a painted tile panel.
- Cards are lime-wash white, with serif indices printed in ink blue or harissa red.

| Token | Hex | Role |
|---|---|---|
| `--ink` | `#0d2440` | Page (medina-door blue) |
| `--tile` | `#1d5a9e` | Table surface |
| `--lime` | `#eef2f4` | Primary text, card faces |
| `--team-0` | `#e8b23a` | Saffron, seats 0 and 2 |
| `--team-1` | `#3cc2b4` | Sea turquoise, seats 1 and 3 |
| `--harissa` | `#c7402d` | Red suits, errors |

- **Type:** Readex Pro (variable, designed for Arabic and Latin) for the interface; DM Serif Display for card indices, page titles and the big score numerals. Both are bundled via Fontsource, so the app works offline.
- **Charts:** the algorithm colours (IPPO `#4c9bef`, MAPPO `#e76624`, MAPPO independent `#00a888`, DQN `#d28e05`, QMIX `#e24d8b`) pass the dataviz palette validator for adjacent pairs on the `#132f4f` panel surface. They do not pass for all pairs, so learning curves are small multiples, one algorithm per panel with seeds labelled at the line ends, instead of one crowded chart. Baselines are grey dashed reference lines. Every chart has a table or text alternative.

## Benchmark data policy

The dashboard shows only what the server's files contain:
- **Training-time evaluations** (`eval.jsonl`): 100 matches per point, so CIs are wide, and the page says so.
- **Baseline benchmark** (`results/baselines/summary.json`).
- **Final checkpoint evaluations** (`final_eval/summary.json`), if any exist.

Algorithms without data (currently DQN and QMIX, whose runs were stopped before their first evaluation) appear as explicitly empty rows. No values are interpolated, estimated or hard-coded.

## Verification status

- 19 unit tests cover:
  - the live reducer (ordering, duplicates, status, errors)
  - recordings (frames, round trip, five rejection cases)
  - seat rotation, decision summaries, benchmark aggregation (variants, latest-per-seed, empty algorithms, both orientations of baseline pairings)
  - CI parsing and chart ticks
- Checked in headless Edge against the real backend:
  - every page at 1440 px wide, and the live page at 390 px
  - an end-to-end flow: pick a MAPPO checkpoint → deal → Player 1 view → autoplay over the WebSocket → cards animate and moves stream in
  - no console errors
- This browser check found a backend bug: without the `websockets` package uvicorn answered `/ws` with 404. It is fixed and covered by a test that runs a real uvicorn server.
