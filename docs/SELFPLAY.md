# Multi-agent self-play

Code: `marl/selfplay/` (pool, strategies, ratings), `marl/envs/seats.py` (matchmaking, team assignment), `marl/training/trainer.py` (snapshots, tracking, historical evaluation), `marl/cli/tournament.py` (cross-play). Configs: `configs/selfplay/`. Tests: `tests/test_selfplay.py`. Job list: `scripts/jobs_phase4e_5.txt`, run with `scripts/run_queue.py`.

## 1. Controlled vs uncontrolled self-play

The Phase 4 runs used **mirror self-play** (`opponent_mix: {self: 1}`): all four seats are the learner, so both teams change at every update. Its results are hard to interpret:
- at any moment it is unclear *which* opponent a policy is being measured against;
- improvement against the current opponent can be cycling rather than progress.

Phase 5 adds **controlled self-play** (`opponent_mix: {pool: 1}`):
- The learner controls **exactly one team** per episode.
- The other team is a **frozen, versioned policy** drawn from an opponent pool. It is never updated, and its weights live in an immutable file.
- Every training game is attributed to **(learner update, opponent version)** in `pool/results.jsonl`.
- Every evaluation names its opponents: baselines, plus historical versions such as `v000`, `v012`.

Mirror self-play is still available (`self`), but its runs are labelled as such.

## 2. Components

| Requirement | Implementation |
|---|---|
| Play copies of itself | Strategy `latest`: the opponent is the most recent frozen snapshot of the learner (refreshed every `snapshot_every` updates) |
| Play older checkpoints | Strategies `uniform`, `recency`, `pfsp_hard`, `pfsp_var` over all active snapshots |
| Opponent pool | `OpponentPool`, stored as `pool/manifest.json`. Entries are `snapshot` (this learner), `baseline` (random/greedy/heuristic, `selfplay.baselines`) and `checkpoint` (external policies, e.g. another algorithm, `selfplay.checkpoints`) |
| Snapshot management and versioning | `v000` is the initial policy, taken at update 0; then `v001`, `v002`, … every `snapshot_every` updates. Files are `pool/vNNN_uUUUUU.pt`: weights only, with config and compatibility metadata, refusing to overwrite. Beyond `max_snapshots` the oldest are *retired* (no longer sampled, files and statistics kept); `v000` is protected by `keep_first` |
| Sampling strategies | `marl/selfplay/strategies.py`: uniform, latest, recency (`decay^age`), PFSP-hard `(1−p)²` (AlphaStar), PFSP-variance `p(1−p)`. Here p is an EMA of the learner's score against each entry. No entry gets zero weight under PFSP |
| Track each version's performance | Per entry: games, W/T/L, summed return, p_win (EMA), online Elo. Per update and opponent: a row in `pool/results.jsonl` |
| Matchmaking, team assignment, seat rotation | Each episode samples an opponent entry and **draws the learner's team uniformly** (seats {0,2} or {1,3}). The environment draws the round's first player uniformly, so every policy plays every seat and turn position |
| Evaluation against historical opponents | Each periodic evaluation plays the learner against the baselines plus `eval_history` evenly spaced earlier snapshots (always including `v000`), in duplicate format on held-out seeds |
| Cross-play between algorithms | External checkpoints can be pool entries (`selfplay.checkpoints`). `marl.cli.tournament` runs any set of entries round-robin (baselines, checkpoints of any algorithm, pool snapshots via `--pool RUN_DIR`) and reports the win-rate matrix and **Bradley–Terry ratings** (Elo scale, order-independent) |

**Frozen-opponent behaviour.** By default opponents *sample* from their policy (`selfplay.opponent_deterministic: false`) so that training opponents are diverse. Evaluation always uses argmax.

**Resume.** The pool state (entries, statistics, version counter) is part of every checkpoint, and snapshot files persist in the run directory.

## 3. Experiment: does self-play improve generalization?

**Learner:** MAPPO with a shared network, the Phase 4C configuration, at **1M learner decisions** per run and **3 seeds** per condition.

| Condition | `opponent_mix` | Opponents seen in training |
|---|---|---|
| A. vs random | `{random: 1}` | random |
| B. vs heuristic | `{heuristic: 1}` | heuristic |
| C. self-play (latest) | `{pool: 1}`, `strategy: latest` | latest frozen copy of itself |
| D. historical pool | `{pool: 1}`, `strategy: uniform` | uniformly any earlier copy |

All four conditions use identical networks, PPO settings and budget, and **the learner controls one team in every condition**. That gives equal samples per decision and makes the comparison fair.

**How generalization is measured** (all on held-out deal seeds, final checkpoints, deterministic play):
1. **Held-out baseline: greedy.** No condition ever trains against greedy, so win rate vs greedy is a clean out-of-distribution test. Results vs random and heuristic are reported too, but for A and B one of those is the training opponent.
2. **Cross-play round-robin.** All 12 final policies plus random/greedy/heuristic, with Bradley–Terry ratings. Every policy meets 11 policies it never trained against. Compared per condition: mean rating, and mean win rate against *other conditions'* policies.
3. **Training-opponent gap** (A, B): win rate against the training opponent minus win rate against the other opponents. A large gap means overfitting to that opponent.

**What would count as "self-play improves generalization":** C and/or D having a higher held-out greedy win rate and a higher cross-play rating than A and B, with confidence intervals that separate them, across seeds. Otherwise the conclusion is that it doesn't, or that the result is unclear at this budget.

## 4. Results

*(Not run as of 2026-12-03.)*
- The jobs are listed in `scripts/jobs_phase4e_5.txt`.
- An earlier queue attempt failed at launch: the old `run_queue.py` went through `cmd.exe`, which cannot run `.venv/Scripts/python.exe`. The current version starts processes without a shell.
- Results will be filled in from `runs/selfplay/` and the tournament output.
