# CLAUDE.md — Chkobba-MARL

Multi-Agent RL research platform for the Tunisian card game Chkobba (4 players, 2 teams: {0,2} vs {1,3}).
Start with `README.md` (status, architecture, results). Detailed docs: `docs/METHODS.md` (formulation), `docs/REPRODUCING.md` (commands, environment), `docs/ARCHITECTURE.md` (original audit + bugs), `docs/ALGORITHM_DESIGN.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/PROJECT_ROADMAP.md`, `docs/BASELINES.md`.

## Architecture

```
game/         Pure game logic, no ML, no I/O except render(). Depends on nothing else.
  card.py       Suit, Rank (ACE=1..SEVEN=7, QUEEN=8, JACK=9, KING=10), frozen Card; Card.id ∈ 0..39
  deck.py       Seeded Deck (random.Random(seed)); deal() pops from the end
  action.py     frozen Action(card, captured: tuple[Card,...]); empty captured = discard
  player.py     Player(hand, captured, chkobbas); team_id = player_id % 2
  rules.py      Rules.get_capture_options / get_legal_actions / is_chkobba
  scoring.py    Scoring.calculate_round_scores (karta, dinari, bermila, haya, chkobba), get_winner
  game_engine.py GameEngine: start_match → start_round → step(action)* → auto re-deal → _finish_round
agents/       BaseAgent.select_action(Observation) -> Action; Observation.from_engine
  features.py    public-knowledge features + documented card values (linear majority approximation)
  random_agent.py / greedy_agent.py / heuristic_agent.py; make_agent(name, seat, seed) in __init__
evaluation/   Simulator.play_match(agents, seed) -> MatchResult (illegal_action_policy "raise"|"fallback")
  benchmark.py   duplicate-format baseline benchmark → results/<run>/ (CSV, JSON, Markdown)
  stats.py       Wilson CI, mean CI
  visualize.py   figures from runs/ + results/ → docs/figures (python -m evaluation.visualize)
environment/  PettingZoo AEC env (no rules of its own; wraps GameEngine)
  encoding.py    seat-relative observation, action mask, candidate features, global state
  chkobba_env.py ChkobbaEnv / env(): player_0..3, Discrete(64) index into the canonical legal list
  agent_adapter.py run any BaseAgent in the env (agent_action, play_env_episode)
api/          FastAPI visualisation backend (docs/API.md); `python -m api`. No rules/RL logic:
  session.py     GameSession (engine + 4 agents + event log), framework-free
  views.py       full_snapshot → project(view): spectator | player_k | omniscient (leak-tested)
  manager.py     async step/autoplay/pause/resume + WebSocket fan-out; app.py routing only
  Decision info: BaseAgent.decision_info() → Policy.action_values() (probabilities / Q-values)
web/          React + TypeScript frontend (docs/FRONTEND.md): `cd web; npm install; npm run dev` (proxies /api → :8000);
              `npm test` (Vitest), `npm run build`. No game rules in the client.
tests/        pytest suite (662 tests; test_api.py covers api/). engine_helpers.py holds independent reference
              implementations (legal-move oracle, reference scorer) and scenario builders
main.py       One random-vs-random match
```

Engine facts worth remembering:
- The engine never starts the next round itself: callers call `engine.start_round()` after `round_over`.
- `GameEngine.history` is per round (cleared in `start_round`).
- `start_match()` rebuilds `Deck(seed=self.seed)` → same seed = same deals every time it is called. `start_match(seed=..., starting_player_id=...)` reseeds / picks the first round's opener.
- `step()` returns an info dict, not a reward. Rewards live in the env only.
- `Action` equality ignores the order of `captured` (but not duplicates).

Environment facts:
- `episode_mode="round"` (default): episode = one round; terminal reward = ±(team points − opponent points)/`reward_scale` (5), partners equal, zero-sum.
- `episode_mode="match"`: rounds until a team wins → ±1; `max_rounds` hit → truncation, reward 0.
- Action `k` = k-th element of `encoding.canonical_legal_actions(engine)` (sorted by card id, then captured ids). Illegal index → `ValueError`, state unchanged. No illegal-move penalties.
- `reset()` builds a new `GameEngine` each time; seeds come from an env RNG, so unseeded resets give new reproducible deals. First-round opener is random unless `randomize_starting_player=False`.
- `observe()` must stay leak-free (tested by reshuffling hidden cards). `state()` deliberately contains hidden info — for centralized critics only.
- Round = 36 moves; match to 21 ≈ 9 rounds ≈ 322 moves (random play).

## Conventions

- Python 3.12, type hints with built-in generics (`list[Card]`, `int | None`).
- Domain objects (`Card`, `Action`, `Observation`) are frozen dataclasses — keep them immutable and hashable.
- Agents only ever receive an `Observation`, never the engine (partial observability). Any new observation/encoding must not leak other hands or deck order; add a leak test.
- Card indexing for tensors uses `Card.id` (suit order HEARTS, DIAMONDS, CLUBS, SPADES).
- Legal actions come from `Rules.get_legal_actions`; the env indexes them via `canonical_legal_actions`. Don't rely on the order `Rules` lists them in.
- All randomness is seeded explicitly (deck seed, per-agent RNG seed). Evaluation uses a fresh `GameEngine(seed=...)` per match.
- Teams: `team_id = id % 2`. Env agent names: `player_0..player_3`.
- Agents: own RNG `self.rng`; `reset(seed=s)` re-seeds, `reset()` keeps the stream. Ties are broken by `BaseAgent._choose_best` with that RNG. Any new scoring weight must be justified in a docstring (see `agents/features.py`) and in `docs/BASELINES.md`.

## Running

Windows, venv at `.venv`:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
python -m evaluation.benchmark --deals 1000 --workers 11 --out results/baselines   # ~2 min
```

## Tests

```powershell
pytest                 # or: python -m pytest -v   (~4 min, 662 tests)
```

`pyproject.toml` sets `pythonpath = ["."]` because this machine's `PYTHONPATH` includes `C:\Program Files (x86)\Eclipse\Sumo\tools\`, which contains an unrelated `game` package. Scripts run from outside the repo root still need `PYTHONPATH=.` (prepended).

Testing conventions: engine behaviour is checked against the independent oracles in `tests/engine_helpers.py`; every rejected action must leave `snapshot(engine)` unchanged; new observation features need a hidden-card-reshuffle leak test.

## Development rules

- Do not rewrite working components for style; extend them. Behaviour changes to `game/` need explicit approval and tests.
- Every bug fix comes with a regression test; every new module with tests in `tests/`.
- Keep `game/` free of NumPy/PyTorch/PettingZoo; tensor encoding belongs in `environment/`.
- Results reported in docs must follow `docs/EXPERIMENT_PROTOCOL.md` (seeds, duplicate seat-swapped evaluation, CIs).
- `requirements.txt` is currently UTF-16 encoded; if editing it, convert to UTF-8 (roadmap P0.1). Never write it with PowerShell `>`.
- Work on feature branches; `main` is the PR target. Log notable decisions/experiments in `docs/DEVELOPMENT_LOG.md`.
- Implementation follows the phase order in `docs/PROJECT_ROADMAP.md`; open decisions D1–D6 must be settled before the phases that depend on them.

## Current status (2026-12-03, after Phase 8 integration review)

- Implemented and tested: engine, env, baselines, marl/ (IPPO, MAPPO, DQN, QMIX, self-play pool), evaluation (benchmark, compare, tournament, figures), api/, web/.
- Baselines (docs/BASELINES.md): Heuristic beats Greedy 63.85 % (CI 61.7–65.9); both beat Random ~98–99 %.
- Training runs (runs/, git-ignored) are INCOMPLETE:
  - IPPO and MAPPO seeds reached 1.0–2.0M of 2M decisions; DQN and QMIX stopped before their first eval or checkpoint.
  - No final_eval exists. README §7 states what the training-time evals do and do not support. Never report them as final results.
  - Earlier crashes were caused by a full disk (C: was 98 % full during the review).
- Decided: D1 = configurable episode, default round + point-difference reward; D2 = Discrete(64) canonical legal list.
- Fixed audit bugs: B1, B3, B4. Open: B5 / D4 (round with no capture raises, pinned by a test).
- Not implemented: paired bootstrap / IQM / Holm, human seat in the UI, recurrent policies, separate validation seed range.
- Docs entry points: README.md, docs/METHODS.md, docs/REPRODUCING.md. Figures: `python -m evaluation.visualize` → docs/figures (+ figures.json provenance).
