# Chkobba-MARL

A multi-agent reinforcement learning research platform for **Chkobba** (الشكبة), the Tunisian fishing card game. Four players form two teams, {0, 2} against {1, 3}.

The game combines several features that are hard for MARL:
- **Partial observability:** hidden hands and deck.
- **Cooperation inside a team and competition between teams:** rewards are team-shared and zero-sum.
- **Strictly turn-based play:** one agent acts at a time.
- **A legal action set that changes every turn:** 1–19 legal moves.

The repository contains:
- a tested game engine;
- a PettingZoo environment;
- three hand-written baselines;
- implementations of **IPPO, MAPPO, independent DQN and QMIX** adapted to turn-based two-team play;
- an opponent-pool self-play framework;
- a duplicate-format evaluation harness;
- a FastAPI + React interface for watching, replaying and analysing games.

> **Status (2026-12-03).** All components below are implemented and tested (662 Python tests, 19 frontend tests). The training experiments are **incomplete**: only some IPPO and MAPPO runs reached their 2M-decision budget, and DQN and QMIX were stopped before their first evaluation. No final evaluation has been run on any checkpoint. The results section reports only what was recorded, and says what it cannot support.

---

## Contents

1. [What is implemented, and what is planned](#1-what-is-implemented-and-what-is-planned)
2. [Quick start](#2-quick-start)
3. [Architecture](#3-architecture)
4. [Algorithms](#4-algorithms)
5. [Training](#5-training)
6. [Evaluation and benchmarking methodology](#6-evaluation-and-benchmarking-methodology)
7. [Results so far](#7-results-so-far)
8. [Visualisation UI](#8-visualisation-ui)
9. [Hardware and software](#9-hardware-and-software)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Documentation index](#11-documentation-index)

---

## 1. What is implemented, and what is planned

| Component | Status | Code | Tests / evidence |
|---|---|---|---|
| Game engine (deal, legal moves, captures, chkobba, scoring, match to 21) | ✅ Implemented | `game/` | Checked against independent reference implementations (`tests/engine_helpers.py`); rejected actions leave state unchanged |
| PettingZoo AEC environment (round or match episodes, Discrete(64) masked actions) | ✅ Implemented | `environment/` | PettingZoo `api_test`, `seed_test`, `render_test`; hidden-card reshuffle leak tests |
| Baselines: Random, Greedy, Heuristic | ✅ Implemented | `agents/` | 1,000-deal duplicate benchmark (`results/baselines/`) |
| RL infrastructure: config, seeding, rollout runner, buffers, networks, checkpoints, logging | ✅ Implemented | `marl/core`, `marl/envs`, `marl/buffers`, `marl/models`, `marl/training` | `tests/test_marl_components.py` |
| IPPO | ✅ Implemented and trained (3 seeds; 2 reached 2M decisions) | `marl/algorithms/ippo/` | `tests/test_ippo.py` |
| MAPPO, plus an independent-actor ablation | ✅ Implemented and trained (3 + 3 seeds; 1 reached 2M) | `marl/algorithms/mappo/` | `tests/test_mappo.py` (including CTDE information-boundary tests) |
| Independent double DQN | ✅ Implemented. 🟡 Training stopped at 55k–166k of 2M decisions, before the first evaluation | `marl/algorithms/dqn/` | `tests/test_dqn.py` |
| QMIX (per-team monotonic mixer, WAIT pseudo-action) | ✅ Implemented. 🟡 Training stopped at 16k–21k of 2M decisions | `marl/algorithms/qmix/` | `tests/test_qmix.py` (monotonicity, IGM by exhaustive search) |
| Self-play: opponent pool, snapshots, uniform/latest/recency/PFSP sampling, Elo, Bradley–Terry | ✅ Implemented. ⏳ Phase 5 study queued, not run | `marl/selfplay/`, `marl/envs/seats.py` | `tests/test_selfplay.py` |
| Evaluation: duplicate-format benchmark, checkpoint evaluation, multi-seed comparison, tournament | ✅ Implemented | `evaluation/`, `marl/evaluation/`, `marl/cli/` | `tests/test_benchmark.py` and others |
| Statistics: Wilson CI, mean CI, Bradley–Terry | ✅ Implemented | `evaluation/stats.py`, `marl/selfplay/ratings.py` | |
| Statistics: paired bootstrap, IQM with stratified bootstrap, Holm correction | ⏳ Planned | — | [EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) §5 |
| Figures from recorded runs | ✅ Implemented | `evaluation/visualize.py` | `tests/test_visualize.py` |
| FastAPI backend (games, views with partial observability, decision info, WebSocket) | ✅ Implemented | `api/` | `tests/test_api.py`, including a real uvicorn WebSocket test |
| React + TypeScript frontend (live game, replay, agent analysis, benchmarks) | ✅ Implemented | `web/` | Vitest; manual browser checks |
| Human player seat in the UI | ⏳ Planned | — | |
| Final 1,000-deal evaluation of trained agents, cross-algorithm comparison, ≥ 5 seeds | ⏳ Planned (needs the runs to be completed) | — | [Section 10](#10-limitations-and-future-work) |
| Recurrent policies, NFSP, Discrete(40) action ablation | ⏳ Planned (roadmap P9) | — | [PROJECT_ROADMAP.md](docs/PROJECT_ROADMAP.md) |

---

## 2. Quick start

Requires Python 3.12. Node.js 22 is needed only for the web UI.

```powershell
git clone <repository-url> chkobba-marl
cd chkobba-marl
python -m venv .venv
.venv\Scripts\Activate.ps1                       # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python main.py                                   # one random-vs-random match
python -m pytest -q                              # 662 tests, about 4 minutes
python -m marl.cli.train --config configs/examples/mappo_smoke.yaml --run-dir runs/examples/mappo   # ~20 s
python -m marl.cli.evaluate --checkpoint runs/examples/mappo/checkpoints/last.pt --opponents random greedy --deals 20 --workers 4
```

[docs/REPRODUCING.md](docs/REPRODUCING.md) has the complete instructions: clean install, every training and evaluation command, figures, the UI, and the environment the experiments ran in.

---

## 3. Architecture

```mermaid
flowchart TB
  subgraph core["Game (pure Python, no ML)"]
    game["game/<br/>cards, deck, rules, scoring, GameEngine"]
  end
  subgraph agents_layer["Agents and evaluation"]
    agents["agents/<br/>BaseAgent, Observation,<br/>Random / Greedy / Heuristic"]
    evaluation["evaluation/<br/>Simulator, duplicate benchmark,<br/>stats, visualize"]
  end
  subgraph env_layer["RL environment"]
    env["environment/<br/>PettingZoo AEC env,<br/>encoding (obs, mask, global state)"]
  end
  subgraph marl_layer["marl/ (PyTorch)"]
    infra["core · envs · buffers · models<br/>config, seeding, runner, networks, mixers"]
    algos["algorithms/<br/>IPPO · MAPPO · DQN · QMIX"]
    sp["selfplay/<br/>opponent pool, PFSP, ratings"]
    meval["evaluation/<br/>PolicyAgent, evaluator"]
    cli["cli/<br/>train · evaluate · compare · tournament"]
  end
  subgraph ui["Visualisation"]
    api["api/<br/>FastAPI + WebSocket,<br/>per-viewer projections"]
    web["web/<br/>React + TypeScript"]
  end
  game --> agents
  game --> env
  agents --> evaluation
  env --> infra --> algos
  sp --> algos
  algos --> meval --> evaluation
  cli --> algos
  cli --> meval
  game --> api
  agents --> api
  meval --> api
  api <-->|HTTP / WebSocket| web
```

The layering rules hold throughout:
- `game/` depends on nothing else and contains the only implementation of the rules.
- `environment/` wraps the engine without adding rules.
- Trained policies reach the evaluation harness and the UI through `PolicyAgent`, which is a `BaseAgent` like the baselines. Baselines and learners are therefore measured by the same code.
- The API and frontend contain no game rules and no RL logic.

### Data flow during training

```mermaid
flowchart LR
  E["N PettingZoo envs<br/>(one agent acts per step)"] -->|"o_i, mask"| R["Rollout runner"]
  R -->|"batched by policy id"| P["Policies<br/>(actor / Q-net,<br/>local inputs only)"]
  P -->|"action index"| R
  R -->|"per-agent decision streams<br/>(reward accumulated between own turns)"| B["Buffer<br/>rollout + GAE · replay · team replay"]
  E -. "global state s (training only)" .-> B
  B --> U["Algorithm.update<br/>PPO · double DQN · QMIX TD"]
  U --> P
  S["Seat assignment<br/>self / baseline / frozen / pool"] --> R
  U -->|"every k updates"| V["Evaluator<br/>held-out deals, duplicate format"]
  U --> C["Checkpoints · metrics.jsonl · eval.jsonl"]
```

### Repository map

```
game/          engine: card.py, deck.py, action.py, player.py, rules.py, scoring.py, game_engine.py
agents/        BaseAgent, Observation, baselines, features.py (documented card values), decision.py
environment/   chkobba_env.py (AEC env), encoding.py (obs/mask/state), agent_adapter.py
evaluation/    simulator.py, benchmark.py, stats.py, visualize.py
marl/          core/ envs/ buffers/ models/ algorithms/{ippo,mappo,dqn,qmix}/ selfplay/ training/ evaluation/ cli/
api/           FastAPI backend (python -m api)
web/           React + TypeScript frontend (npm run dev)
configs/       experiment YAMLs: ippo, mappo, dqn, qmix, selfplay/*, examples/* (smoke tests)
scripts/       run_queue.py (parallel job queue with RAM guard), job lists
results/       committed benchmark summaries (raw matches.csv files are git-ignored)
docs/          design notes, methods, protocol, API, frontend, development log, figures/
tests/         pytest suite
```

---

## 4. Algorithms

The full formulation, including every loss and target, is in **[docs/METHODS.md](docs/METHODS.md)**. Design decisions and their tests are in the per-algorithm notes.

**The setting.**
- Each agent sees a seat-relative observation o_i ∈ ℝ⁵³³⁷: 217 public and own-hand features, plus 64 legal-move candidates × 80 features.
- It chooses one of up to 64 canonically ordered legal moves.
- The default training episode is one round (36 moves). Its terminal reward is ±(team points − opponent points)/5, shared by partners and zero-sum between teams.
- Every agent experiences a **semi-MDP over its own decisions**: a transition runs from one of its moves to its next, and its reward is everything credited to it in between. Discounting is per own decision.

**Common design choices.**
- **Candidate scoring instead of fixed output units.** Slot k is a different move in every state, so networks score each legal move by its content (played card ‖ captured cards): ℓ_k = ⟨Qh, g_k⟩/√C + b(g_k). The scores are permutation-equivariant over slots.
- **Masking everywhere.** Masks are applied by setting illegal logits to the most negative finite float; illegal moves have exactly zero probability. Entropy and argmax run over legal moves only.
- **Centralised training, decentralised execution.** The seat-relative global state s_i ∈ ℝ⁴²² includes the hidden hands. It is fed only to critics and mixers; the actor's interface has no parameter through which it could enter.

| Algorithm | Learns | Critic / mixer input | Default sharing | Objective (see METHODS.md) | Notes |
|---|---|---|---|---|---|
| **IPPO** | π_θ(a\|o_i), V(o_i) | local observation | one network per seat | PPO-clip + value loss − entropy bonus, GAE(λ) over own decisions | [IPPO.md](docs/IPPO.md) |
| **MAPPO** | π_θ(a\|o_i), V([s_i; o_i]) | seat-relative global state + own features | one network for all seats | same, with value normalisation | [MAPPO.md](docs/MAPPO.md); the independent-actor ablation isolates the critic |
| **DQN** | Q_θ(o_i, a) | — | one network and replay per seat | Huber TD on the double-DQN target, target network, ε-greedy over legal moves | [DQN.md](docs/DQN.md) |
| **QMIX** | Q_θ(o, a) per partner, monotonic mixer Q_tot(s_T, ·) | team-perspective global state | one network per team | Huber TD on Q_tot with a double-Q target; the waiting partner takes a WAIT pseudo-action | [QMIX.md](docs/QMIX.md); one team is factorised, never all four agents |
| **Self-play** | any of the above | — | — | opponent pool with frozen snapshots; uniform, latest, recency or PFSP sampling | [SELFPLAY.md](docs/SELFPLAY.md) |

The baselines are documented in [BASELINES.md](docs/BASELINES.md).
- **Greedy** maximises the immediate value of the capture.
- **Heuristic** adds defensive discards and partner awareness, using card values whose derivation is written down in `agents/features.py`.

---

## 5. Training

```powershell
python -m marl.cli.train --config configs/<algo>.yaml --set seed=<s> --run-dir runs/<algo>/main_s<s>
```

| Goal | Command |
|---|---|
| IPPO | `python -m marl.cli.train --config configs/ippo.yaml --set seed=0 --run-dir runs/ippo/main_s0` |
| MAPPO | `python -m marl.cli.train --config configs/mappo.yaml --set seed=0 --run-dir runs/mappo/main_s0` |
| MAPPO, independent actors | `python -m marl.cli.train --config configs/mappo.yaml --set seed=0 --set seats.sharing=independent --run-dir runs/mappo/indep_s0` |
| DQN | `python -m marl.cli.train --config configs/dqn.yaml --set seed=0 --run-dir runs/dqn/main_s0` |
| QMIX (self-play) | `python -m marl.cli.train --config configs/qmix.yaml --set seed=0 --run-dir runs/qmix/main_s0` |
| QMIX vs a fixed heuristic team | `python -m marl.cli.train --config configs/qmix.yaml --set "seats.opponent_mix={heuristic: 1.0}" --run-dir runs/qmix/vs_heuristic_s0` |
| Self-play against a snapshot pool | `python -m marl.cli.train --config configs/selfplay/pool_uniform.yaml --set seed=0 --run-dir runs/selfplay/pool_uniform_s0` |
| Smoke test of any algorithm (~20–50 s) | `python -m marl.cli.train --config configs/examples/<algo>_smoke.yaml` |
| Resume | `python -m marl.cli.train --config configs/mappo.yaml --resume runs/mappo/main_s0/checkpoints/last.pt` |

**Configs.**
- Configs are typed dataclasses loaded from YAML (`marl/core/config.py`). Unknown keys and invalid combinations are errors; for example, QMIX with independent seats is rejected.
- Every field can be overridden with `--set a.b=value`.
- The resolved config and its hash are saved with each run. Every shipped config is loaded and validated by `tests/test_configs.py`.

**Example configs** for every algorithm are in [configs/examples/](configs/examples/).

**Main hyperparameters** (identical for IPPO and MAPPO except the critic, value normalisation and sharing):

| | PPO family | DQN | QMIX |
|---|---|---|---|
| Budget | 2M learner decisions | 2M | 2M |
| Parallel envs | 32 | 32 | 32 |
| Batch | 8,192 decisions per update; 4 epochs; minibatches of 1,024 | 2,048 decisions per collection; batches of 256; replay ratio 8 | 2,048 per collection; batches of 128; replay ratio 8 |
| Learning rate | 1e-3, annealed linearly | 2.5e-4 | 2.5e-4 |
| γ, λ | 0.99, 0.95 | 0.99 | 0.99 (per team decision) |
| Other | clip 0.2, value coef 0.5, entropy 0.01, separate gradient clipping at 0.5 for actor and critic | buffer 50k per seat, target copy every 250 steps, ε 1 → 0.05 over 40 % | buffer 30k, mixer width 32, hypernetwork 64 |
| Network | state MLP 2×256, candidate MLP 2×128 | same | same |

Throughput, wall-clock times and the job queue are covered in [REPRODUCING.md §4](docs/REPRODUCING.md#4-training).

---

## 6. Evaluation and benchmarking methodology

The binding rules are in [EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md); what the code does is:

- **Objective measured:** winning **full matches to 21**, even for policies trained on single rounds.
- **Duplicate format.** Every deal seed is played twice on the same deck sequence, with the two agents swapping teams. This cancels most deal luck and the first-player advantage.
- **Held-out deals.** Deal seeds start at 1,000,000. Training deals come from a separate seed stream.
- **Deterministic policies** (masked argmax) at evaluation; agent RNG seeds are a fixed function of deal and seat.
- **Uncertainty.** Wilson 95 % intervals for win rates and normal-approximation intervals for score differences. Across training seeds, compare reports the mean ± sd of per-seed win rates plus a pooled Wilson interval.
- **Checkpoint choice.** Comparisons use each run's **final** checkpoint (`last.pt`). `best.pt` is chosen on training-time evaluation deals and would bias results upward.
- **Counted:** illegal actions (always 0), truncated matches, and per-category round points.

Tools:

| Question | Tool |
|---|---|
| How strong are the baselines? | `python -m evaluation.benchmark --deals 1000 --workers 11 --out results/baselines` |
| How strong is one checkpoint? | `python -m marl.cli.evaluate --checkpoint <run>/checkpoints/last.pt --opponents random greedy heuristic --deals 1000` |
| How do algorithms compare across seeds? | `python -m marl.cli.compare --group ippo="runs/ippo/main_s*" --group mappo="runs/mappo/main_s*" --opponents random greedy heuristic --cross mappo:ippo --deals 500 --out results/phase4` |
| Ratings and non-transitivity among many policies | `python -m marl.cli.tournament --entry greedy --entry heuristic --entry a=<ckpt> --entry b=<ckpt> --deals 100 --out results/tournament` |
| Figures from recorded runs | `python -m evaluation.visualize --runs runs --results results --out docs/figures` |

**Training-time evaluation** is a monitoring signal, not a result. Every 25 PPO updates (100 for DQN and QMIX), the current policy plays 50 deals × 2 seatings = **100 matches** against random and greedy, always on the same deals 1,000,000–1,000,049. A 95 % interval at 100 matches is about ±10 percentage points.

---

## 7. Results so far

Every number below comes from files in `results/` and `runs/`. The figures are regenerated by `python -m evaluation.visualize`, and `docs/figures/figures.json` lists exactly which runs and evaluation points each one uses.

### 7.1 Baseline benchmark (final)

1,000 deals × 2 seatings = 2,000 matches per pairing, held-out deal seeds 1,000,000+, 0 illegal actions (`results/baselines/summary.md`).

![Baseline benchmark](docs/figures/baselines.png)

| Pairing | Win rate of the first agent | 95 % Wilson CI | Mean score difference |
|---|---|---|---|
| Heuristic vs Greedy | 63.85 % | 61.7–65.9 % | +2.77 |
| Greedy vs Random | 98.6 % | 97.9–99.0 % | +13.45 |
| Heuristic vs Random | 98.9 % | 98.3–99.3 % | +13.99 |

### 7.2 Training runs: progress

All runs use mirror self-play and a budget of 2M learner decisions. Several stopped early, for reasons outside the code, and none has been resumed yet:
- the disk filled up (`OSError: No space left on device`, and checkpoint writes cut short);
- the machine was restarted.

The tracebacks are kept in `runs/*_crash*.log`.

| Variant | Seeds | Decisions reached | Training-time evaluations |
|---|---|---|---|
| IPPO | 0, 1, 2 | 1.83M, **2.01M**, **2.01M** | 7, 9, 9 |
| MAPPO (shared) | 0, 1, 2 | 1.73M, 1.72M, 1.03M | 7, 7, 4 |
| MAPPO (independent actors) | 0, 1, 2 | 1.50M, 1.87M, **2.01M** | 6, 8, 9 |
| DQN | 0, 1, 2 | 0.16M, 0.17M, 0.06M | **none** (the first is due at 0.2M) |
| QMIX | 0, 1, 2 | 0.02M, 0.02M, 0.02M | **none** |

### 7.3 Training-time evaluation (preliminary)

![Learning curves against greedy](docs/figures/learning_curves_vs_greedy.png)

The dashed line is the Heuristic baseline's win rate against Greedy from §7.1. There is no panel for DQN or QMIX because they have no evaluations. The same curves against Random are in [docs/figures/learning_curves_vs_random.png](docs/figures/learning_curves_vs_random.png).

Latest recorded evaluation per run: 100 matches each, win rate with 95 % Wilson CI.

| Run | At decisions | vs Greedy | vs Random |
|---|---|---|---|
| IPPO s0 | 1.61M | 43 % [34, 53] | 97 % [92, 99] |
| IPPO s1 | 2.01M | 48 % [38, 58] | 99 % [95, 100] |
| IPPO s2 | 2.01M | 37 % [28, 47] | 97 % [92, 99] |
| MAPPO s0 | 1.61M | 52 % [42, 62] | 98 % [93, 99] |
| MAPPO s1 | 1.61M | 55 % [45, 64] | 99 % [95, 100] |
| MAPPO s2 | 0.92M | 47 % [38, 57] | 98 % [93, 99] |
| MAPPO-indep s0 | 1.38M | 39 % [30, 49] | 97 % [92, 99] |
| MAPPO-indep s1 | 1.84M | 49 % [39, 59] | 98 % [93, 99] |
| MAPPO-indep s2 | 2.01M | 49 % [39, 59] | 98 % [93, 99] |

**What these data support:**
- All nine PPO-family runs learned to beat the Random baseline: 97–99 %, every lower bound ≥ 92 %.
- Against Greedy, win rates rose from 30–44 % at the first evaluation (0.23M decisions) to 37–55 % at the last.

**What they do not support:**
- **No trained agent has been shown to beat Greedy.** Every interval against Greedy contains 50 %.
- **No agent was evaluated against Heuristic during training.** Heuristic beats Greedy 63.85 % of the time, and the curves stay below that line, but that is an indirect comparison.
- **No ranking of IPPO, MAPPO and the ablation.** The intervals overlap, the runs stopped at different budgets, there are three seeds per variant, and the evaluation deals are the same 50 every time.
- **Nothing about DQN or QMIX.**

The final evaluation protocol (§6: `last.pt`, 1,000 deals, vs random, greedy and heuristic, plus cross-play) has not been run yet.

### 7.4 Optimisation diagnostics

![PPO diagnostics](docs/figures/ppo_diagnostics.png)

The figure shows seed 1 of each PPO variant: policy entropy over legal moves, approximate KL per update, the critic's explained variance, and the clip fraction.
- The KL and clip fraction fall to near zero at the end because the learning rate is annealed linearly to 0.
- MAPPO with a shared network keeps higher entropy and a higher clip fraction than the two variants with one network per seat.

These are training diagnostics, not performance results.

---

## 8. Visualisation UI

```powershell
python -m api                       # terminal 1: http://127.0.0.1:8000 (OpenAPI at /docs)
cd web; npm install; npm run dev    # terminal 2: http://localhost:5173
```

| Page | What it does |
|---|---|
| **Set up a match** | Pick an agent for each seat (baselines or any checkpoint under `runs/`), the seed, the opener and the target score |
| **Live game** | Animated table, scores and move log over a WebSocket. Shows the game as a spectator, as one player (only that hand is visible), or with all hands |
| **Replay** | Step through any game; export and import recordings |
| **Agent analysis** | For each move: the position, the legal options, and the policy's probability (PPO) or Q-value (DQN, QMIX) for each |
| **Benchmarks** | Training-time evaluations and the baseline benchmark, drawn from the same files as the figures above |

Partial observability is enforced by the server. A player-facing view never contains another player's hand or the deck order; tests reshuffle hidden cards and compare projections. See [API.md](docs/API.md) and [FRONTEND.md](docs/FRONTEND.md).

---

## 9. Hardware and software

| | |
|---|---|
| Machine | Laptop: AMD Ryzen 5 7535HS (6 cores / 12 threads), 31.2 GB RAM, Windows 11 Pro |
| GPU | NVIDIA RTX 4060 Laptop GPU, **not used**: every run used the CPU build of PyTorch |
| Python stack | Python 3.12.4; torch 2.15.0+cpu; numpy 2.4.6; pettingzoo 1.28.0; gymnasium 1.4.0; PyYAML 6.0.4; matplotlib 3.11.2 |
| Backend / UI | fastapi 0.165.0, uvicorn 0.55.0, websockets 17.4; Node 22.17.0, React 19, Vite 8, TypeScript (versions in `web/package-lock.json`) |
| Parallelism | Up to about 6 training jobs at once via `scripts/run_queue.py`, with `torch_threads` 1–3 each; evaluation with 11 worker processes |

Each run's own environment is recorded in its `run.json`.

---

## 10. Limitations and future work

**Experimental (the most important):**
1. **Incomplete runs.** Six of nine PPO-family runs stopped before 2M decisions, and DQN and QMIX stopped within the first 10 % of their budget. The next step is to resume them from `last.pt` with `--resume` and finish the budgets.
2. **No final evaluation.** Run `marl.cli.compare` on `last.pt` of every run against random, greedy and heuristic (1,000 deals), with cross-play between algorithms.
3. **Three seeds per variant.** The protocol asks for at least 5 (10 for headline claims).
4. **Weak statistics so far.** Training-time evaluations use 100 matches on the same 50 deals. Paired bootstrap, IQM and Holm correction are not implemented yet.
5. **Validation/test overlap.** Training-time evaluations and `best.pt` selection use deal seeds 1,000,000–1,000,049, inside the held-out range used by final evaluations. Final evaluations should start above that range (`--seed-start 1001000`) or use a separate validation range.
6. **No hyperparameter tuning.** Settings were chosen from optimisation diagnostics on short pilots (see IPPO.md), with equal budgets but no per-algorithm tuning.
7. **The self-play study** (Phase 5: does training against a snapshot pool generalise better than against fixed opponents?) is designed and queued but not run.

**Methodological:**
- **Mirror self-play** changes both teams at every update, so improvement against the current opponent is hard to interpret. The opponent pool exists for this reason.
- **Rounds vs matches.** Agents are trained on single rounds but evaluated on matches to 21; match-score features are zeroed at evaluation.
- **QMIX's benefit is weaker here.** Its main advantage, credit assignment between partners acting *simultaneously*, does not apply in a strictly turn-based game.
- **DQN and QMIX replay goes stale under self-play.** No fingerprinting or importance weighting is implemented.
- **The MAPPO critic is not zero-sum-consistent.** It does not enforce V(s, team A) = −V(s, team B).
- **Feed-forward policies only.** No recurrence. The observation includes the public card history (captured piles, unseen cards) but not the order of play.

**Engine:**
- **Open bug B5:** a round in which nobody captures anything raises an error (pinned by a test, rule decision D4 pending).

**Operational:**
- Training runs write checkpoints of about 18 MB each, plus metrics.
- The development machine's system disk was 98 % full during this review, which caused several of the crashes above.
- Check free disk space before launching long queues; `checkpoint.keep_last` limits how many checkpoints are kept.

**Planned features:**
- a human seat in the UI;
- NFSP and a Discrete(40) action ablation;
- recurrent actors;
- partner-compatibility (ad-hoc teamwork) evaluation;
- GPU training.

See [PROJECT_ROADMAP.md](docs/PROJECT_ROADMAP.md).

---

## 11. Documentation index

| Document | Contents |
|---|---|
| [docs/METHODS.md](docs/METHODS.md) | Formal model, observation and action encoding, every learning objective |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | Installation, tests, training, evaluation, figures, UI, environment |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Evaluation and reporting rules |
| [docs/IPPO.md](docs/IPPO.md), [MAPPO.md](docs/MAPPO.md), [DQN.md](docs/DQN.md), [QMIX.md](docs/QMIX.md), [SELFPLAY.md](docs/SELFPLAY.md) | Per-algorithm design decisions and tests |
| [docs/RL_ARCHITECTURE.md](docs/RL_ARCHITECTURE.md) | Design of the `marl/` package |
| [docs/ALGORITHM_DESIGN.md](docs/ALGORITHM_DESIGN.md) | Early design study (observation, action space, rewards) |
| [docs/BASELINES.md](docs/BASELINES.md) | Baseline agents and their benchmark |
| [docs/API.md](docs/API.md), [docs/FRONTEND.md](docs/FRONTEND.md) | Visualisation backend and frontend |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Original engine audit and bug list |
| [docs/PROJECT_ROADMAP.md](docs/PROJECT_ROADMAP.md) | Phases and open decisions |
| [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | Dated log of decisions and experiments |
