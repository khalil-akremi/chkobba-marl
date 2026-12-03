# Chkobba-MARL — Experiment Protocol

> Status (2026-12-03): the rules below are binding for any result that is reported.
> - **Implemented:** duplicate format; held-out deal seeds; Wilson and mean CIs; multi-seed comparison (`marl/cli/compare.py`); cross-play tournament with Bradley–Terry ratings (`marl/cli/tournament.py`); `run.json` provenance; figures (`evaluation/visualize.py`).
> - **Not implemented yet:** paired bootstrap, IQM with stratified bootstrap, Holm–Bonferroni correction, round-level evaluation (§3.2), partner-compatibility evaluation (§3.4), a separate validation seed range for checkpoint selection.
> - **Status of the experiments themselves:** [README.md](../README.md) §7.

---

## 1. Goals

1. Compare agents (baselines, IPPO, MAPPO, ablations) on the real objective: **winning matches to 21**.
2. Make every reported number reproducible from a config + git hash + seed.
3. Quantify uncertainty; never report a point estimate alone.

---

## 2. Reproducibility requirements

Every run (training or evaluation) writes a `run.json` with:
- git commit hash and dirty flag, Python/package versions (`pip freeze`), OS, CPU/GPU;
- full config (algorithm, hyperparameters, env options: episode mode, reward mode, `target_score`, `max_rounds`, `OBS_VERSION`);
- master seed and the derived seeds (training seeds, evaluation deal seeds);
- wall-clock time and total environment steps.

Seeding rules:
- A fresh `GameEngine(seed=s)` per evaluated match. Never rely on `GameEngine.start_match()` to produce a new deal — it replays the same deck for the same seed (ARCHITECTURE.md bug B4).
- Agent RNGs are seeded separately from deal seeds (as in `main.py`, `RandomAgent(i, seed=100+i)`).
- Evaluation deal seeds come from a **fixed held-out range** (e.g., 1,000,000 – 1,099,999) never used in training.

---

## 3. Evaluation formats

### 3.1 Duplicate seat-swapped matches (default)

For each deal seed `s`, play **two** matches with identical card sequences:
1. agent A on team 0 (seats 0, 2), agent B on team 1 (seats 1, 3);
2. agent B on team 0, agent A on team 1.

This cancels deal luck and the first-mover effect (player 0 always opens round 1, `game_engine.py:67`), drastically reducing variance — the same idea as duplicate bridge. Pairs are the unit of statistical analysis.

Caveat: identical deals only produce identical card sequences until the first differing decision; the variance reduction is partial but still large. Report the measured paired correlation.

### 3.2 Round-level evaluation

Same duplicate scheme on single rounds (deal seed → one round). Cheaper and lower variance; used for learning curves. Match-level evaluation is used for final claims.

### 3.3 Cross-play / round-robin tournament

All agents in the pool vs. each other (duplicate format), producing a win-rate matrix and Elo/TrueSkill ratings. Used to detect non-transitivity and self-play cycling.

### 3.4 Partner compatibility (ad-hoc teamwork)

Mixed teams (learned agent + heuristic partner vs. two heuristic opponents, etc.) to test whether cooperation transfers beyond the self-play partner.

---

## 4. Metrics

Primary:
- **Match win rate** of agent A vs. B (duplicate pairs; truncated matches counted separately and reported).
- **Mean round point differential** (team points − opponent points per round).

Secondary (per team, per round, from `Scoring.calculate_round_scores`):
- karta / dinari / bermila / haya win rates; chkobbas per round;
- rounds per match, moves per match (`MatchResult.rounds`, `total_moves`);
- illegal-action attempts (must be 0 — the env masks; any non-zero is a bug).

Training diagnostics (logged, not used for claims): episodic return, policy entropy, approx-KL, clip fraction, value loss, explained variance, SPS, win rate vs. fixed baselines every N updates.

---

## 5. Statistics

- Win rates: **Wilson 95 % CI**. Differences between agents: paired bootstrap (10,000 resamples) over duplicate pairs.
- Point differentials: mean ± 95 % bootstrap CI.
- Training-run comparisons across seeds: **interquartile mean (IQM) with stratified bootstrap CIs** and performance profiles (Agarwal et al., 2021, "Deep RL at the Edge of the Statistical Precipice").
- Multiple comparisons: Holm–Bonferroni correction when testing more than two agents.
- Sample size: to detect a 55 % vs. 50 % win rate (α = 0.05, power 0.8) one needs ≈ 785 independent matches; duplicate pairs reduce this. **Default: 1,000 duplicate pairs (2,000 matches) per pairwise comparison**; 500 pairs for intermediate checkpoints.
- A claim "A beats B" requires the CI of the win rate to exclude 50 % after correction.

---

## 6. Training protocol

- **Seeds**: ≥ 5 independent training seeds per algorithm configuration (10 for headline results).
- **Budget parity**: algorithms are compared at equal **environment steps** (and wall-clock reported). Default budget: decided after the first IPPO pilot measures sample efficiency.
- **Hyperparameter tuning**: on separate tuning seeds and a separate evaluation seed range; the final reported runs use fresh seeds. Tuning budget per algorithm is equal and documented.
- **Checkpoint selection**: final checkpoint by default. If "best checkpoint" is used, selection is made on a validation seed range, never on the test range.
- **Evaluation schedule**: every N updates — round-level duplicate evaluation (500 pairs) vs. Random, Greedy, Heuristic; full match-level evaluation at the end.

---

## 7. Standard benchmark suite (v1)

| ID | Comparison | Purpose |
|---|---|---|
| S0 | Random vs. Random | sanity: ≈ 50 %, measures seat bias |
| S1 | Greedy vs. Random | baseline strength |
| S2 | Heuristic vs. Greedy | baseline strength |
| S3 | IPPO vs. {Random, Greedy, Heuristic} | learning works |
| S4 | MAPPO vs. {Random, Greedy, Heuristic} | learning works |
| S5 | MAPPO vs. IPPO (head-to-head, duplicate) | centralized critic benefit |
| S6 | Ablations: reward mode A/B/C, action space (candidate vs. Discrete(40)), parameter sharing, recurrent actor, opponent-pool mix | design choices |
| S7 | Cross-play tournament of all final agents | ratings, non-transitivity |
| S8 | Partner compatibility | cooperation generalization |

Known reference point (measured 2026-12-03): Random vs. Random over 2,000 single matches (no seat swap): team 0 won 51.1 %, mean 8.95 rounds/match, mean 4.16 total points per round.

---

## 8. Reporting

Each experiment produces:
- `results/<experiment_id>/` with raw per-match CSV (seed, seats, agents, winner, scores, per-category points, rounds, moves, truncated), `run.json`, and a summary table with CIs.
- Plots: learning curves (IQM ± CI across seeds), win-rate matrix heatmap, per-category point breakdown.
- A short entry in `docs/DEVELOPMENT_LOG.md` stating the hypothesis, setup, result, and conclusion — including negative results.

Note: `.gitignore` excludes `results/*.csv`; summaries (Markdown/JSON) are committed, raw CSVs are not.
