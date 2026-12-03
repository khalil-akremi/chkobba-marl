# Chkobba-MARL — Algorithm Design

> Status (2026-12-03): **early design study, now largely implemented.**
> - Decisions D1 and D2 were taken as recommended here. What was built is described in [METHODS.md](METHODS.md) and the per-algorithm notes.
> - The original text follows.
>
> Original status: design proposal. It builds on the existing engine (`game/`) without replacing it. Facts about the current code are referenced from [ARCHITECTURE.md](ARCHITECTURE.md). Items marked **[DECISION]** need the maintainer's sign-off before implementation.

---

## 1. Problem formulation

Chkobba is a **4-player, 2-team, turn-based, imperfect-information, zero-sum (between teams), fully cooperative (within a team)** game.

- Agents: `player_0 … player_3`; team(i) = i mod 2 (matches `Player.team_id`, `game/player.py:13`).
- One agent acts per step (`GameEngine.current_player_id`). This is an **AEC** (agent-environment-cycle) game, not a simultaneous-move game.
- Hidden information: other hands, deck order. Public: table, every played card and capture (`engine.history`), scores, hand sizes.
- Horizon (measured, random play): round = 36 moves (9 decisions per agent); match ≈ 9 rounds ≈ 322 moves (≈ 80 decisions per agent).
- Formally a Dec-POMDP with a team-shared reward, embedded in a two-team zero-sum game.

---

## 2. Environment interface (PettingZoo AEC)

Target: `environment/chkobba_env.py` exposing `ChkobbaAECEnv(AECEnv)` + `env()` / `raw_env()` factories following the PettingZoo *classic* conventions (as used by its card games):

| Element | Design |
|---|---|
| `possible_agents` | `["player_0", "player_1", "player_2", "player_3"]` |
| `observation_space(agent)` | `Dict({"observation": Box(0,1,(OBS_DIM,), float32), "action_mask": Box(0,1,(MAX_ACTIONS,), int8)})` |
| `action_space(agent)` | `Discrete(MAX_ACTIONS)` (see §4) |
| `reset(seed, options)` | creates a fresh `GameEngine(seed=derived_seed)` — never reuses `start_match()` without a new seed (bug B4) |
| `step(action)` | decode index → `Action` from the canonical legal list → `engine.step`; on round end the env calls `engine.start_round()` itself when in match mode |
| `terminations` | all `True` when the episode (round or match, §3) ends |
| `truncations` | `True` when `max_rounds` (match mode) is hit |
| `infos[agent]` | `{"legal_actions": [...], "team": t, "round_scores": ..., "event": step-result dict}` |
| `state()` | global state vector for the centralized critic (§5) |
| `render_mode` | `"ansi"` (string from engine state), later `"human"` via UI |

Invariants enforced by tests: `pettingzoo.test.api_test`, `seed_test`, mask ⇔ engine legal set, no hidden information in `observe(agent)`.

A thin **adapter** layer (`environment/encoding.py`) owns all tensor encoding so the engine stays pure-Python and rule-focused.

---

## 3. Episode definition and rewards **[DECISION]**

### Recommended: round-level episodes for training, match-level for evaluation

| Option | Episode | Reward | Pros | Cons |
|---|---|---|---|---|
| **A (recommended)** | 1 round (36 moves) | at round end, every agent gets `r = (P_own − P_opp) / R_norm`, where `P` = team round points from `Scoring.calculate_round_scores` | short horizon (9 decisions/agent), dense-enough signal, rounds are independent deals | ignores match-score-dependent strategy near 21 |
| B | full match | +1 / −1 team win at match end | exactly the real objective | ≈ 80 decisions per agent before any signal; high variance |
| C | full match | per-round point differential, discounted | real horizon with denser signal | longer episodes; same credit problem as B inside rounds |

Plan: train with **A**, add match-score features to the observation, then fine-tune/compare with **C** (and B as ablation) once the pipeline is stable. All rewards are **team-shared and zero-sum** (`r_team0 = −r_team1`). `R_norm` = 5 (≈ typical max non-chkobba points + 1).

### Optional shaping (ablation only, off by default)

Potential-based shaping on public quantities (captured-card count, diamonds, sevens, haya, chkobbas) with Φ computed from the *team's* captured pile. Potential-based shaping preserves optimal policies; ad-hoc per-capture bonuses do not and are forbidden in reported results.

### Reward timing in AEC

PettingZoo accumulates rewards in `_cumulative_rewards`; an agent receives the reward produced by *other* agents' moves at its next `last()`. For terminal round rewards all four agents receive their reward at the terminal step. Rollout code must attribute the reward to that agent's **last own decision** (see §6.2).

---

## 4. Action space **[DECISION]**

Facts (ARCHITECTURE.md Q6): legal list size 1–19 observed; only 4.7 % of decisions contain a card with ≥ 2 capture options; capture subsets matter (e.g., which 7 to take for dinari/haya).

### Prerequisite: canonical action order (fixes bug B3)

`canonical(action) = (card.id, tuple(sorted(c.id for c in captured)))`; the legal list is sorted by this key. Encoding/decoding always goes through this list; `Action` objects are never reconstructed from indices alone.

### Recommended: candidate-scoring over a padded legal-action list

- `action_space = Discrete(MAX_ACTIONS)`, `MAX_ACTIONS = 64` (observed max 19; overflow is detected, logged, and truncated deterministically; a test asserts it never happens in 10k simulated matches).
- Index `k` = k-th action in the canonical legal list; `action_mask[k] = 1` for `k < len(legal)`.
- Each candidate gets a feature vector `a_k = [played card one-hot (40) | captured mask (40) | is_capture, is_chkobba, captures_haya, #diamonds, #sevens, #cards]`.
- Policy: `logit_k = f(h_obs, a_k)` (shared MLP on `[h_obs ; a_k]`, or a dot-product/pointer head), masked softmax. This represents every legal action exactly and is permutation-consistent.
- The candidate features are part of the observation tensor (`MAX_ACTIONS × A_DIM`, zero-padded), so standard RL libraries still see a fixed-shape observation.

### Alternative (simpler ablation / DQN baseline): `Discrete(40)` "card to play"

Mask = cards in hand. When the chosen card has several capture options, a fixed rule picks one (highest heuristic value). Loses expressivity in ~4.7 % of decisions; useful as a sanity baseline and for a plain DQN.

---

## 5. Observation and global state encoding

All encodings are **agent-relative**: seats are rotated so that self = 0, left opponent = 1, partner = 2, right opponent = 3. This makes one shared policy valid for every seat and both teams.

### 5.1 Local observation (actor input; only legitimately observable info)

| Block | Size | Source |
|---|---|---|
| Own hand | 40 | `player.hand` |
| Table | 40 | `engine.table` |
| Captured pile, own team | 40 | derivable from public `history` (captures + leftovers) |
| Captured pile, opponent team | 40 | idem |
| Unseen cards (not in hand/table/captured) | 40 | derived |
| Hand sizes (relative seats) | 4 | `len(p.hand)` / 3 |
| Deck remaining, deal index, move-in-round | 3 | normalized counters |
| Chkobbas per team (this round) | 2 | `p.chkobbas` |
| Match scores (own, opp) / target, round index | 3 | `match_scores` |
| Last capturer (relative seat one-hot + none) | 5 | `last_capture_player_id` |
| Running round-score estimate per category (karta/dinari/bermila/haya leaders) | 8 | from captured piles |
| Last 4 public actions (played card + captured mask, relative seat) | 4 × 84 | `history` |
| Legal candidates (§4) | 64 × ~86 | canonical legal list |

≈ 560 dense features + candidate matrix. Exact layout is versioned (`OBS_VERSION`) and unit-tested for **no leakage** (e.g., permuting opponents' hands must not change the observation).

### 5.2 Global state (centralized critic only)

Local observation of the evaluated agent **plus** all four hands (relative, 4 × 40) and the remaining deck as a set (40; order is not needed). The critic is used only during training (CTDE), so this does not violate partial observability at execution time.

---

## 6. Algorithms

### 6.1 Baselines (no learning)

1. **RandomAgent** — exists (`agents/random_agent.py`).
2. **GreedyAgent** — maximize immediate value: chkobba > haya > count of 7s > diamonds > card count; discard the lowest-value card that does not create an easy capture/chkobba for the next opponent.
3. **Rule-based HeuristicAgent** — Greedy + simple partner awareness (avoid leaving a sum ≤ 10 on a 1–2 card table for the next opponent, track unseen 7s).
4. (Later, optional) **ISMCTS / determinized MCTS** as a strong non-learned reference — requires engine cloning.

### 6.2 IPPO (first learned algorithm)

- One shared actor-critic network for all four seats (parameter sharing; seat-relative obs). Critic input = **local** observation.
- PPO-clip, GAE(λ), masked categorical policy, entropy bonus, value clipping, advantage normalization, gradient clipping.
- **Turn-based rollout handling**: store transitions per agent; agent *i*'s transition `t` spans from its decision to its next decision (or episode end); reward = sum of rewards credited to *i* in between; `done` on its last decision. γ applies per *own* decision.
- Opponents during training: self-play (all four seats controlled by the learner, both teams updated) with probability p, else sampled from an opponent pool (§6.4).

### 6.3 MAPPO (primary algorithm)

Identical to IPPO except:
- **Centralized critic** `V(s_global, seat)` (§5.2); actor unchanged (decentralized execution).
- Team-shared reward; advantages computed per agent from the centralized value.
- Optional: critic predicts both teams' values (zero-sum consistency check).
- Known MAPPO practices to follow (Yu et al., 2022): value normalization (PopArt or running mean/std), small number of epochs (5–10) with few minibatches, clip 0.1–0.2, no observation of "death"/inactive agents (all agents remain active here), agent-specific global state.

### 6.4 Self-play and opponent pool

- Snapshot the policy every N updates into a pool.
- Training matches: learner team vs. {latest (self-play), uniformly sampled past snapshots, Greedy, Heuristic}, with configurable mixture weights (e.g., 50/30/20).
- Partners are always the learner policy itself (cooperation is learned within the team); the opponent team is drawn from the pool. Both seats of the opponent team use the same opponent policy.
- Track **exploitability proxies**: win rate vs. the full pool and vs. fixed baselines; detect cycling with a cross-play matrix.

### 6.5 Additional algorithms (comparisons)

| Algorithm | Purpose | Notes |
|---|---|---|
| Masked DQN / Double-DQN | classical value-based baseline | uses `Discrete(40)` alternative or candidate-scoring Q-head; fixed opponents |
| NFSP | imperfect-information self-play baseline | reuses DQN + supervised average policy |
| MAPPO w/o parameter sharing | ablation | per-seat networks |
| MAPPO w/ recurrent actor (GRU) | ablation for memory vs. explicit history features | |

---

## 7. Network architecture (default)

- Obs encoder: MLP 2 × 256, ReLU/Tanh, LayerNorm.
- Candidate scorer: MLP on `[h_obs ; a_k]` → scalar, masked (−1e9 for invalid).
- Critic: separate MLP 2 × 256 (local obs for IPPO, global state for MAPPO).
- Orthogonal init; actor head gain 0.01.

---

## 8. Infrastructure requirements

- PyTorch (CPU is enough initially), TensorBoard or CSV logging, YAML/dataclass configs, deterministic seeding (`random`, `numpy`, `torch`, engine seed derived per episode).
- Rollout throughput: ≈ 6,400 engine steps/s single-process today; use `multiprocessing` vector env workers (N ≈ CPU cores) before multi-seed studies.
- Checkpoints: model, optimizer, config, git hash, step count, opponent pool snapshot ids.

---

## 9. Open decisions

1. Episode/reward option (§3) — recommendation: A for training, C later.
2. Action space (§4) — recommendation: candidate-scoring with `MAX_ACTIONS = 64`.
3. Build RL algorithms in-house vs. depend on a library (e.g., RLlib / TorchRL / CleanRL-style single-file). Recommendation: **CleanRL-style in-house PPO** — the AEC turn-based credit assignment and candidate-scoring head are non-standard, and in-house code is easier to audit for a research platform.
4. Rule conventions listed in ARCHITECTURE.md §4 (face values, no-capture round).
