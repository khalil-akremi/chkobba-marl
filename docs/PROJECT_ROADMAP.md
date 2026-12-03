# Chkobba-MARL — Project Roadmap

> Based on the audit in [ARCHITECTURE.md](ARCHITECTURE.md) (commit `fabec98`, 2026-12-03). Design details: [ALGORITHM_DESIGN.md](ALGORITHM_DESIGN.md). Evaluation rules: [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).
> **No implementation starts before the maintainer approves this plan and the open decisions in §4.**

## 1. Current status (updated 2026-12-03, Phase 8 integration review)

| Area | Status | Evidence |
|---|---|---|
| Cards, deck, actions, players | ✅ Implemented, tested | `game/card.py`, `deck.py`, `action.py`, `player.py`; `test_deck.py`, `test_player.py` |
| Rules (captures, mandatory capture, direct priority, chkobba) | ✅ Implemented, tested | `game/rules.py`; `test_rules.py` |
| Scoring (karta, dinari, bermila, haya, chkobba, match winner) | ✅ Implemented, tested | `game/scoring.py`; `test_scoring.py` |
| Game engine (deals, turns, rounds, match) | ✅ Implemented, tested | `game/game_engine.py`; `test_game_engine.py` |
| Observation | ✅ `Observation.from_engine` for the player to move (P1.4, any seat, not done); seat-relative tensor encoding for any seat in `environment/encoding.py` | `agents/observation.py`, `environment/encoding.py` |
| Baseline agents (Random, Greedy, Heuristic) | ✅ Implemented, tested (Phase 3) | `agents/`; `tests/test_baseline_agents.py`; `docs/BASELINES.md` |
| Match simulator | ✅ Implemented, tested | `evaluation/simulator.py` |
| Benchmark | ✅ Duplicate-format benchmark, Wilson/mean CIs, multi-seed compare, tournament with Bradley–Terry, figures. Paired bootstrap, IQM and Holm still missing | `evaluation/`, `marl/cli/compare.py`, `marl/cli/tournament.py`, `evaluation/visualize.py` |
| PettingZoo environment | ✅ Implemented, passes `api_test` (Phase 2) | `environment/` |
| Rewards | ✅ In env: round point-difference (default) or match ±1 | `environment/chkobba_env.py` |
| RL algorithms (IPPO, MAPPO, DQN, QMIX), self-play | ✅ Implemented and tested. 🟡 Training runs incomplete, no final evaluation (README §7) | `marl/` |
| Interactive UI | ✅ FastAPI backend + React frontend (spectating, replay, analysis; no human seat yet) | `api/`, `web/` |

## 2. Phases, tasks and dependencies

Task IDs are referenced in the dependency column. Size: S ≤ ½ day, M ≈ 1–2 days, L ≈ 3–5 days.

### P0 — Project hygiene (foundation; unblocks everything)

| ID | Task | Size | Depends on |
|---|---|---|---|
| P0.1 | Convert `requirements.txt` to UTF-8; split runtime vs. dev deps; add `torch` when P5 starts | S | — |
| P0.2 | Add `pyproject.toml` with `[tool.pytest.ini_options] pythonpath = ["."]` (fixes plain `pytest` failing due to SUMO's `game` package on `PYTHONPATH`, bug B1) | S | — |
| P0.3 | Fill `tests/test_agents.py` (RandomAgent, Observation, wrong-player error) and add `tests/test_simulator.py` | S | P0.2 |
| P0.4 | Fix README progress list and clone URL | S | — |

### P1 — Engine hardening (no behaviour change unless approved)

| ID | Task | Size | Depends on |
|---|---|---|---|
| P1.1 | Canonical action ordering: sort `captured` by card id when generating actions (and/or normalize in `Action.__post_init__`) + tests (bug B3) | S | P0.2 |
| P1.2 | `GameEngine.start_match(seed=None)` optional reseed (backward-compatible) + tests (bug B4) | S | P0.2 |
| P1.3 | Decide & implement rule for a round with no capture at all (bug B5) | S | Decision D4 |
| P1.4 | `Observation.from_engine(engine, player_id=None)` for any seat (bug B6) | S | P0.3 |
| P1.5 | Match-level public event log (deals, plays, captures, chkobbas, round scores) for replays (bug B7) | M | P1.1 |
| P1.6 | Engine snapshot / clone (`copy.deepcopy`-safe or explicit `get_state`/`set_state`) | M | P1.5 |
| P1.7 | Large-scale invariant tests (10k seeded matches: conservation, legal set non-empty, determinism, max legal actions ≤ `MAX_ACTIONS`) | S | P1.1, P1.2 |

### P2 — Baseline agents

| ID | Task | Size | Depends on |
|---|---|---|---|
| P2.1 | `GreedyAgent` (immediate value) | S | P1.1 |
| P2.2 | `HeuristicAgent` (greedy + defensive discards + partner awareness) | M | P2.1 |
| P2.3 | Human/CLI agent (text input over `legal_actions`) | S | P1.4 |

### P3 — Evaluation harness

| ID | Task | Size | Depends on |
|---|---|---|---|
| P3.1 | Extend `MatchResult` with per-round, per-category points and seat assignment | S | P0.3 |
| P3.2 | `evaluation/benchmark.py`: duplicate seat-swapped evaluation, round- and match-level, CSV + `run.json` output | M | P3.1, P1.2 |
| P3.3 | Statistics module: Wilson CI, paired bootstrap, IQM, Holm correction | M | P3.2 |
| P3.4 | Tournament / cross-play matrix + Elo/TrueSkill | M | P3.3 |
| P3.5 | `evaluation/visualize.py`: learning curves, win-rate heatmaps, point breakdowns | M | P3.3 |
| P3.6 | Run benchmark suite S0–S2 (Random/Greedy/Heuristic) | S | P2.2, P3.3 |

### P4 — PettingZoo environment

| ID | Task | Size | Depends on |
|---|---|---|---|
| P4.1 | `environment/encoding.py`: seat-relative observation, candidate action features, global state, `OBS_VERSION` | M | P1.1, P1.4, Decision D2 |
| P4.2 | `environment/chkobba_env.py`: `ChkobbaAECEnv` (round & match modes, reward modes A/B/C, masks, `state()`, `ansi` render) | L | P4.1, P1.2, Decision D1 |
| P4.3 | Env tests: `api_test`, `seed_test`, mask ⇔ legal set, no-leak tests, reward zero-sum, termination/truncation | M | P4.2 |
| P4.4 | Adapter so `BaseAgent`s (Random/Greedy/Heuristic) act inside the env; parity test env vs. `Simulator` | S | P4.2, P2.2 |
| P4.5 | Multiprocess vectorized rollout workers; throughput benchmark | M | P4.3 |

### P5 — RL infrastructure

| ID | Task | Size | Depends on |
|---|---|---|---|
| P5.1 | Add PyTorch; config system (dataclasses/YAML); global seeding utility | S | P0.1 |
| P5.2 | Networks: obs encoder, masked candidate-scoring actor, local/global critics | M | P4.1, P5.1 |
| P5.3 | Turn-based (AEC) rollout buffer with per-agent transitions and GAE | M | P4.2, P5.1 |
| P5.4 | Logging (TensorBoard/CSV), checkpointing, `run.json` | S | P5.1 |
| P5.5 | Periodic evaluation hook calling P3.2 | S | P3.2, P5.4 |

### P6–P9 — Algorithms

| ID | Task | Size | Depends on |
|---|---|---|---|
| P6 | **IPPO** with parameter sharing + self-play; pilot runs vs. Random/Greedy | L | P5.2–P5.5, P4.4 |
| P7 | **MAPPO** (centralized critic on global state, value normalization) | M | P6 |
| P8 | **Opponent pool / league self-play** (snapshots, mixture sampling, cross-play monitoring) | M | P6, P3.4 |
| P9 | Comparison algorithms: masked DQN, NFSP; ablations (no sharing, recurrent actor, Discrete(40) actions) | L | P6 (P9 can run in parallel with P7/P8) |

### P10 — Benchmarking study

| ID | Task | Size | Depends on |
|---|---|---|---|
| P10.1 | Hyperparameter tuning (equal budget per algorithm) | L | P7, P8, P9 |
| P10.2 | Benchmark suite S3–S8, ≥ 5 seeds each, report with CIs | L | P10.1 |

### P11 — Interactive interface

| ID | Task | Size | Depends on |
|---|---|---|---|
| P11.1 | Replay viewer from event logs (step through a match, show hands/table/scores, toggle hidden info) | M | P1.5 |
| P11.2 | Live play: watch agents, human seat (vs. or with agents), show policy probabilities over legal actions | L | P11.1, P2.3, P6 (for learned agents) |
| P11.3 | Inspection tools: per-decision value estimates, attention to candidates, round score timeline | M | P11.2, P7 |

## 3. Dependency graph (critical path in bold)

```
P0 ──► P1 ──► P2 ──► P3 ──────────────┐
        │             │               ▼
        │             └──► P3.4 ──► P8 ─┐
        ├──► **P4.1 ─► P4.2 ─► P4.3** ─┐│
        │                              ▼▼
P0.1 ─► **P5.1 ─► P5.2/P5.3 ─► P6 (IPPO) ─► P7 (MAPPO)** ─► P10
                                   └──► P9 (DQN/NFSP/ablations) ─► P10
P1.5 ─► P11.1 ─► P11.2 ─► P11.3      (UI track can start right after P1.5)
```

Recommended execution order: **P0 → P1 → P2 + P3 (parallel) → P4 → P5 → P6 → P7 → P8 → P9 → P10**, with P11 developed alongside from P1.5 onward.

Milestones:
- **M1 "Trustworthy game"** — P0 + P1 done; all invariants tested.
- **M2 "Baselines measured"** — P2 + P3 done; S0–S2 published with CIs.
- **M3 "Env ready"** — P4 done; `api_test` passes; baselines run in the env.
- **M4 "First learner"** — IPPO beats Greedy with CI excluding 50 %.
- **M5 "MAPPO"** — MAPPO trained, compared with IPPO (S5).
- **M6 "Research platform"** — league self-play, full benchmark, interactive UI.

## 4. Decisions needed from the maintainer

| ID | Question | Recommendation |
|---|---|---|
| D1 | Training episode & reward (round vs. match; point differential vs. win/loss) | Round episodes, team point-differential reward; match mode for evaluation and later fine-tuning |
| D2 | Action space | Canonical padded legal-action list (`MAX_ACTIONS = 64`) with candidate-scoring head; `Discrete(40)` as ablation |
| D3 | RL implementation | In-house CleanRL-style PPO (IPPO/MAPPO) rather than RLlib/TorchRL |
| D4 | Rule conventions: no-capture round, initial-table redeal, Q/J/K values, match tie handling | Keep current behaviour; for no-capture rounds, leftover cards go to nobody |
| D5 | UI technology | Web (FastAPI + simple JS front-end, reads event logs) vs. pygame — web recommended for sharing replays |
| D6 | Compute budget (CPU cores / GPU, hours per run) | Needed to size P10 |
