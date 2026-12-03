# Development Log

## 2026-12-03 — Phase 2: engine and environment validation

**Decisions:**
- D1: the episode is configurable. The default is one round with a team point-difference reward; match mode gives ±1.
- D2: actions are `Discrete(64)`, an index into the canonically sorted legal-action list.

**Engine changes (no rule changes):**
- `Action` equality is now independent of capture order (bug B3).
- `start_match(seed, starting_player_id)` takes optional arguments; calling it with none behaves as before (bug B4).
- `pyproject.toml` sets the pytest path (bug B1).

**Environment:** a new PettingZoo AEC env (`environment/`). It passes `api_test`, `seed_test` and `render_test` in both modes.

**Tests:** 72 → 325, all passing.
- The engine is checked against a brute-force legal-move oracle (3,000 random positions plus 30 full matches) and an independent reference scorer (40 matches).
- Card conservation is checked on every step of 30 matches.
- Determinism is checked by deep-copying the engine and replaying the same action.
- Every rejected action is checked to leave the state unchanged.
- Env observations are checked for leaks by reshuffling hidden cards.

**Mutation check:** the suite catches each of these deliberately broken rules:
- no direct-capture priority
- capture not mandatory
- bermila ignoring sixes
- chkobba counted on the last move
- leftovers dropped
- the env leaking the deck through the unseen-cards block
- the wrong reward sign for team 1

**Still open:** B5 / D4 (a round with no capture raises `RuntimeError`; pinned by a test). `requirements.txt` is still UTF-16.

## 2026-12-03 — Phase 3: baseline agents

**Agents:**
- `RandomAgent` is unchanged in behaviour.
- New `GreedyAgent`: maximises immediate captured value.
- New `HeuristicAgent`: immediate gain minus the next opponent's exact expected best reply under a uniform hand model, with team-pooled category locking and leftover accounting at the end of a round.
- Card values use the linear majority approximation, documented in `agents/features.py` and `docs/BASELINES.md`.
- `BaseAgent` gained a seeded `rng`, `reset(seed)` and seeded tie-breaking.

**Infrastructure:**
- `environment/agent_adapter.py` runs any `BaseAgent` in the env.
- `Simulator` has an `illegal_action_policy` (default `"raise"`, unchanged behaviour) and records category points and per-round differences.
- New `evaluation/benchmark.py` (duplicate format) and `evaluation/stats.py`.

**Benchmark** (12,000 matches, 104 s, 0 illegal actions, 0 draws):
- Heuristic beats Greedy 63.8% (61.7–65.9).
- Greedy beats Random 98.6%; Heuristic beats Random 98.9%.
- Seat effect is not significant (team 0 wins 49.0–50.2%).

Finding: with per-seat agent seeds, mirror pairings replay the same game twice. The reports now flag mirror rows and use unique games for the seat statistic.

**Tests:** 325 → 417. Mutation check: removing the heuristic's opponent-reply term is caught.

## 2026-12-03 — Phase 7A: visualisation backend (FastAPI)

**New package `api/`** (endpoints and event format in `docs/API.md`):
- `session.py`: the game and its event log, framework-free.
- `views.py`: per-viewer projections.
- `manager.py`: async stepping, autoplay, pause/resume and WebSocket fan-out.
- `app.py`: routing only.
- `agent_factory.py`: baselines and checkpoints.
- `results.py`: benchmark and run results.
- Run it with `python -m api`.

The API has no rules and no RL code: moves go through `GameEngine.step`, and agents see `Observation.from_engine`. `game/` is unchanged.

**Decisions:**
- D5 (UI technology), backend half: FastAPI + WebSocket, as the phase specification asked. The front-end is still open.
- Partial observability: an `omniscient` view (all hands) exists for observing AI-vs-AI games. It can be switched off per game. Player views (`player_k`) and `spectator` never contain other hands, the deck order or other seats' decision info. Decision info lists the mover's alternatives, so it is private to the mover.
- A step at the end of a round starts the next round (`round_started` event) instead of doing it automatically, so the round result stays visible.
- Engine or agent exceptions put the game in `error` status instead of crashing the server. This includes open bug B5.
- Checkpoints are loaded only from `*.pt` files under the runs dir, because `torch.load` unpickles.

**Small extensions outside `api/`:**
- `BaseAgent.decision_info()` (default `None`) and the new `agents/decision.py`.
- `Policy.action_values()`: probabilities for the PPO family, Q-values for DQN, per-agent Q_i for QMIX.
- `PolicyAgent.decision_info()`.
- None of these consume RNG. A test checks that play is identical with and without calling them.

**Tests:** 584 → 640 (`tests/test_api.py`, 56 tests, ~35 s).
- Each API game equals `Simulator.play_match` with the same seeds.
- Events replayed on a fresh engine reproduce every recorded state, capture and score change.
- Hidden-card reshuffle leak tests and a no-foreign-card-id scan cover every view.
- Decision info is checked for IPPO, DQN and QMIX checkpoints: probabilities sum to 1, and the deterministic choice is the argmax.
- Also covered: pause/resume/autoplay (same moves as manual stepping), WebSocket streaming and commands, path traversal for checkpoints and results, and engine/agent error handling.

**Mutation check:** each of these is caught by 3–6 tests:
- player views keeping all hands
- decisions shown to every view
- legal moves shown when it is not the player's turn

New dependencies: fastapi 0.165.0, uvicorn 0.55.0, httpx 0.29.0 (tests). With this httpx, Starlette's TestClient emits a deprecation warning; the tests filter it.

## 2026-12-03 — Phase 7B: web frontend (React + TypeScript)

**New app `web/`** (Vite, React 19, TypeScript strict, Motion, CSS Modules; details in `docs/FRONTEND.md`). Pages:
- Set up a match
- Live game (WebSocket)
- Replay, with JSON export/import
- Agent analysis
- Benchmarks

There are no game rules in the client; every fact shown comes from server events and states. Design: Tunisian blue-and-white tile identity, saffron and turquoise for the two teams, Readex Pro and DM Serif Display.

**Backend changes:**
- `GET /runs` now also returns `algo`, `run_name`, `seed`, `sharing` and `total_decisions` (read from `config.yaml`), so the dashboard can group runs by algorithm. MAPPO with `sharing: independent` is shown as its own variant.
- **Bug fix:** uvicorn served no WebSockets because no WebSocket library was installed, so `/games/{id}/ws` answered 404. Phase 7A's tests missed it because `TestClient` bypasses uvicorn.
  - `websockets==17.4` is added to requirements.
  - `python -m api` now refuses to start without a WebSocket library.
  - New `TestRealServer` runs uvicorn and talks to `/ws` with a real client.

**Benchmark dashboard:** shows only recorded data.
- IPPO, MAPPO and MAPPO-independent have training-time evaluations (100 matches per point).
- DQN and QMIX have none yet (runs stopped before their first evaluation) and are shown as empty rows.
- No final 1,000-deal evaluation exists yet.

**Tests:**
- API: 56 → 58.
- Frontend: 19 Vitest unit tests.
- Pages checked in headless Edge against the real backend, including an end-to-end autoplay flow.

## 2026-12-03 — Phase 8: integration review and documentation

**Checked:**
- All twelve components (engine, env, baselines, IPPO, MAPPO, DQN, QMIX, self-play, evaluation, statistics, API, frontend).
- Full Python suite: 642 → **662 passed**. The new tests are `test_visualize.py` (5), `test_configs.py` (14: every shipped YAML loads and validates) and `test_repository.py` (1).
- Frontend: typecheck, 19 Vitest tests and build all pass.
- Smoke training of every algorithm, including pool self-play, in 20–48 s each.
- The job queue on a test job.

**Clean-environment reproduction:**
- The files a checkout would contain (`git ls-files -co --exclude-standard`) were copied to an empty directory, given a new venv (CPython 3.12.11) and `pip install -r requirements.txt`.
- There, the following ran: `main.py`, the full suite, the five smoke configs, `marl.cli.evaluate`, `evaluation.benchmark` and `evaluation.visualize`.
- The frontend was checked separately: `npm ci`, typecheck, tests and build in a clean copy of `web/`.

**Added:**
- `evaluation/visualize.py` (was empty): figures drawn only from recorded `eval.jsonl`, `metrics.jsonl`, `config.yaml` and `summary.json` files, plus a `figures.json` provenance manifest.
- `docs/figures/`.
- `configs/examples/` (smoke configs for MAPPO, DQN, QMIX and pool self-play).
- `README.md` rewritten: status table, architecture diagrams, algorithms, commands, methodology, results with their limits, hardware, limitations.
- `docs/METHODS.md`: formulation and every learning objective.
- `docs/REPRODUCING.md`.
- Stale status lines corrected in RL_ARCHITECTURE, ALGORITHM_DESIGN, EXPERIMENT_PROTOCOL, ARCHITECTURE, PROJECT_ROADMAP and the per-algorithm notes.

**Findings:**
- **Bug (fixed): a fresh clone could not run any RL code.**
  - `.gitignore` contained `models/`, meant for saved models, which also ignored the source package `marl/models/` (networks, masked distribution, mixers, value normalisation).
  - Found by the clean-environment test: 7 test modules failed to import, and every training command failed with `ModuleNotFoundError: No module named 'marl.models'`.
  - Fix: the pattern is now `/models/`.
  - Regression test: `tests/test_repository.py` checks with `git check-ignore` that no source file in the packages is ignored.
- **Training runs are incomplete.**
  - IPPO and MAPPO seeds reached 1.03M–2.01M of 2M decisions.
  - DQN stopped at 55k–166k and QMIX at 16k–21k, before any evaluation or checkpoint.
  - No `final_eval` exists.
- **Crash cause:** the `runs/*_crash*.log` tracebacks are `No space left on device` and truncated `torch.save` writes. The C: drive was 98 % full (12 GB free of 450 GB) during the review.
- **Old queue failure:** the Phase 5 self-play queue logs show the old `run_queue.py` failing through `cmd.exe` (`'.venv' is not recognized`). The current version uses no shell and was verified.
- **Training-time evaluations** (100 matches on the same 50 deals):
  - All PPO-family runs beat Random (97–99 %).
  - None is distinguishable from 50 % against Greedy.
  - No ranking between algorithms is supported. README §7 lists what is and is not supported.
- **Seed overlap:** training-time evaluations and `best.pt` selection use deal seeds 1,000,000–1,000,049, inside the held-out range. Final evaluations should use `--seed-start 1001000` or a separate validation range. Not yet changed in code.

**Next:**
1. Free disk space.
2. Resume the PPO runs from `last.pt`.
3. Restart DQN and QMIX.
4. Run `marl.cli.compare` on `last.pt` (1,000 deals, vs random/greedy/heuristic, cross-play).
5. Run the Phase 5 self-play study.
