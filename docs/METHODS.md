# Methods: problem formulation, algorithms and learning objectives

This document gives the mathematical formulation behind the code. The per-algorithm design notes ([IPPO.md](IPPO.md), [MAPPO.md](MAPPO.md), [DQN.md](DQN.md), [QMIX.md](QMIX.md), [SELFPLAY.md](SELFPLAY.md)) explain the design decisions in more detail and point to the tests that check them. Every formula here matches what the code computes; file references are given for each.

**Notation:**
- Seats i ∈ {0, 1, 2, 3}; team(i) = i mod 2, so the teams are {0, 2} and {1, 3}.
- Partner of i: i + 2 mod 4.
- o_i: agent i's local observation; s: full (hidden) state; a: action.

---

## 1. The game as a multi-agent decision problem

### 1.1 Chkobba in brief

- **Cards:** 40 (four suits, ranks 1–7 plus Queen = 8, Jack = 9, King = 10).
- **Rounds:**
  - Each round deals 3 cards to each player three times, with 4 cards face up on the table at the start: 36 moves per round, 9 per player.
  - Playing a card captures a table card of equal value. If there is none, it can capture a set of table cards summing to its value. Capturing is mandatory when possible, and direct (single-card) captures take priority.
  - Clearing the table is a *chkobba* (1 point).
  - At the end of a round the remaining table cards go to the last capturer.
- **Round scoring:** one point each for most cards (*karta*), most diamonds (*dinari*), best "prime" (*bermila*) and the 7 of diamonds (*haya*), plus chkobbas.
- **Match:** played until a team reaches 21 points.

The rules live in `game/rules.py` and `game/scoring.py`. Tests check them against independent reference implementations in `tests/engine_helpers.py`.

### 1.2 Formal model

The game is a finite, turn-based, **two-team zero-sum partially observable stochastic game** (POSG) with four agents. Equivalently, from one team's point of view, it is a decentralised POMDP (Dec-POMDP) whose environment includes the opposing team.

| Element | Definition in this project |
|---|---|
| State s | All hands, table, captured piles, deck order, scores, turn (`GameEngine`) |
| Acting agent | Exactly one per step: the seat in `engine.current_player_id`. Seats play in order (start + k) mod 4 |
| Observation o_i | Seat-relative, public knowledge plus own hand (§2.1). Never other hands or the deck order (leak-tested) |
| Action set A(s) | The legal moves (card, captured set) from `Rules.get_legal_actions`; 1–19 legal, padded to 64 slots (§2.2) |
| Reward | Team-shared, zero-sum: r_i = r_{i+2} = −r_{i+1} (§1.3) |
| Transition | Deterministic given the shuffled deck; the deal is the only randomness |

### 1.3 Episodes and reward (decision D1)

`environment/chkobba_env.py` supports two episode modes.

**Round mode (default, used by every training run):**
- One episode is one round of 36 moves.
- The terminal reward to each agent of team T is

  ```
  r_T = (P_T − P_{¬T}) / c,      c = reward_scale = 5
  ```

  where P_T is the team's round points.
- Partners get the same reward; the two teams' rewards sum to zero.

**Match mode:**
- Rounds repeat until a team reaches the target score.
- The reward is ±1 at the end.
- If `max_rounds` is hit, the episode is truncated with reward 0.

**Evaluation** always plays full matches to 21 (§7), whatever mode the policy was trained in. Policies trained on single rounds never see non-zero match scores, so at evaluation their match-score features are zeroed (`docs/IPPO.md`).

### 1.4 The objective each agent optimises

Agent i acts only at its own decision times τ₁ < τ₂ < … < τ_K (9 per round). Between two of its decisions, the other three agents move.

Each agent therefore faces a **semi-MDP over its own decisions**. The transition k is (o_i(τ_k), a_k) → o_i(τ_{k+1}), with reward

```
r_k = Σ_{t ∈ (τ_k, τ_{k+1}]} r_i(t)        (everything credited to i in between)
```

and discount γ applied **once per own decision**. The learning objective for policy π is

```
J_i(π) = E_{deal, π_{-i}} [ Σ_k γ^{k−1} r_k ]
```

Here π_{−i} are the partner's and opponents' policies, which are part of the environment from i's point of view. In round mode with γ = 0.99 and one terminal reward, J is (almost exactly) the expected scaled point difference of the round.

`marl/envs/runner.py` implements this: it collects per-agent *decision streams*, reads rewards from PettingZoo's cumulative rewards at the agent's next turn (or at its final `last()`), and writes no samples for agents that are not acting. Tests check:
- 9 samples per agent per round;
- the reward appears only on the last decision;
- the rewards are zero-sum.

---

## 2. Observation and action representation

### 2.1 Local observation (`environment/encoding.py`, `OBS_VERSION = 1`)

`o_i ∈ ℝ^5337` = 217 base features plus 64 × 80 candidate features.

| Block | Size | Contents (all seat-relative) |
|---|---|---|
| hand | 40 | own cards (one-hot by `Card.id`) |
| table | 40 | face-up cards |
| team_captured / opponent_captured | 40 + 40 | cards in each team's pile (public: every capture is seen) |
| unseen | 40 | cards neither in own hand, on the table nor captured: other hands plus the deck |
| hand_sizes | 4 | cards held by each seat, relative to the observer (self, next to play, partner, previous) |
| progress | 3 | cards left in the deck, move in the round, deal index (normalised) |
| is_my_turn | 1 | |
| chkobbas | 2 | this round, own team and opponents (divided by 10, capped at 1) |
| match_scores | 2 | own team and opponents, divided by the target score |
| last_capturer | 5 | relative seat or none |
| candidates | 64 × 80 | slot k: one-hot played card ‖ captured-cards mask, zero for empty slots |

The action mask `m ∈ {0,1}^64` marks the filled slots.

### 2.2 Action space (decision D2)

`Discrete(64)`: action k is the k-th element of the **canonically sorted** legal list (by played-card id, then captured ids). An illegal index raises `ValueError` and leaves the state unchanged; there is no illegal-move penalty.

Slot k means a different move in every state. Every network therefore **scores candidates by content** instead of having one output unit per slot. With h = f_θ(base(o)) a state embedding and g_k = g_θ(c_k) a candidate embedding (C = embedding width):

```
policy logit:   ℓ_k   = ⟨Q h, g_k⟩ / √C + b(g_k)                     (PPO actor)
action value:   Q(o,k) = V(h) + ⟨P h, g_k⟩ / √C + b(g_k)            (DQN, QMIX agent net)
```

These scores are permutation-equivariant over slots: the same move gets the same score in any slot (tested). `marl/models/networks.py` implements them.

**Masking.** Illegal logits are replaced by the most negative finite float (not −∞, which produces NaN through 0·(−∞)).
- Probabilities are exactly 0 off-mask.
- Sampling, argmax and entropy all run over legal slots only (`marl/models/distributions.py::MaskedCategorical`).
- Q-learning max/argmax uses the same masking.

### 2.3 Global state for centralised training

`encode_state_relative(engine, i) ∈ ℝ^422` contains:
- all four hands, the table, every captured pile, and the remaining deck *as a set*;
- current player, starting player, last capturer, progress, chkobbas and match scores;
- seats **rotated so i is seat 0 and its partner seat 2**.

It is fed only to critics and mixers, during training. The actor's `act(base, cand, mask)` signature has no state argument, and tests reshuffle hidden cards to show that actor outputs are unchanged.

---

## 3. PPO family: IPPO and MAPPO

Shared code: `marl/algorithms/ppo_common.py` and `ppo_base.py`; the buffer is `marl/buffers/rollout.py`.

### 3.1 Advantage estimation

GAE runs over each agent's own decisions, with γ = 0.99 and λ = 0.95:

```
δ_k = r_k + γ (1 − d_k) V(x(τ_{k+1})) − V(x(τ_k))
Â_k = δ_k + γλ (1 − d_k) Â_{k+1}
R_k = Â_k + V(x(τ_k))                                     (value target)
```

- d_k = 1 on the last decision of a *terminated* trajectory.
- A *truncated* trajectory bootstraps from V at the truncation state.
- Trajectories are always complete, because the runner finishes running episodes before an update.
- Advantages are normalised per minibatch.

### 3.2 Clipped surrogate objective

```
ρ_k(θ) = π_θ(a_k | o_k) / π_θ_old(a_k | o_k)                      (masked distributions)

L(θ, φ) = − E[ min( ρ_k Â_k , clip(ρ_k, 1−ε, 1+ε) Â_k ) ]
          + c_v · ½ E[ (V̂_φ(x_k) − norm(R_k))² ]
          − c_e · E[ H(π_θ(· | o_k)) ]
```

- Settings: ε = 0.2, c_v = 0.5, c_e = 0.01, 4 epochs, minibatches of 1,024, and Adam with lr 1e-3 annealed linearly to 0.
- Gradient-norm clipping at 0.5 is applied **separately** to actor and critic.
- The entropy H is computed over legal actions only.
- The mask used at update time is the one stored at collection, so ρ compares identical supports.

### 3.3 IPPO vs MAPPO

The algorithms differ only in what the critic sees (and in defaults):

| | Critic input x | Value normalisation | Default parameter sharing |
|---|---|---|---|
| IPPO | x = o_i (local base features) | off | `independent`: one actor-critic per seat |
| MAPPO | x = [s_i ; o_i] ∈ ℝ^{422+217} (seat-relative global state + own features) | on | `shared`: one actor-critic for all seats |

**MAPPO value normalisation** (`marl/models/value_norm.py`): the critic predicts normalised returns. With β = 0.995 and bias correction d:

```
m ← βm + (1−β)·mean(R),  q ← βq + (1−β)·mean(R²),  d ← βd + (1−β)
μ = m/d,  σ² = max(q/d − μ², 10⁻²),   norm(R) = (R − μ)/σ,   V = σ·V̂ + μ
```

**Ablation:** a run with `algo: mappo, seats.sharing: independent` isolates the effect of the centralised critic from that of parameter sharing. Results label it *MAPPO (independent actors)*.

---

## 4. Independent DQN (`marl/algorithms/dqn/`)

Each learner minimises a Huber loss (δ = 1) on the **double-DQN** target over its own-decision transitions (o, a, r, o′, d):

```
a* = argmax_{a′ ∈ legal(o′)} Q_θ(o′, a′)
y  = r + γ (1 − d) · Q_θ⁻(o′, a*)
L(θ) = E_{(o,a,r,o′,d) ~ replay} [ Huber( Q_θ(o, a) − y ) ]
```

| Setting | Value |
|---|---|
| Target network θ⁻ | Hard copy every 250 gradient steps (or Polyak averaging with τ < 1) |
| Replay | 50,000 transitions per policy; the next state's legal mask is stored |
| Replay ratio | 8 sampled transitions per collected transition; learning starts after 5,000 |
| Exploration | ε-greedy over **legal** moves; ε decays 1.0 → 0.05 over the first 40 % of the budget; evaluation is greedy |
| Optimiser | Adam, lr 2.5e-4, gradient-norm clip 10 |
| Sharing | `independent` by default: each seat has its own Q-network, target and buffer |

In mirror self-play all four learners change at once, so replay data goes stale (non-stationarity). The buffer is kept moderate for that reason; no correction such as fingerprints is implemented.

---

## 5. QMIX for one team (`marl/algorithms/qmix/`, `marl/models/mixers.py`)

**What is factorised.** A monotonic mixer over all four agents would make the greedy joint action also maximise the opponents' utilities, which is wrong in a zero-sum game. QMIX therefore factorises **one team's** value over its two partners:

```
Q_tot(s_T, a⁰, a¹) = Mixer_ψ( [Q_θ(o⁰, a⁰), Q_θ(o¹, a¹)], s_T )
```

**Turn-based adaptation.**
- At a team decision point only one partner acts. The waiting partner's only action is a learner-side **WAIT** pseudo-action with utility Q_θ(o, WAIT), from a separate head on the same embedding. WAIT is never sent to the environment.
- A team transition runs from one team decision to the next (18 per round). Its reward is the team reward from the steps in between, with exact per-step timing so it is never double-counted.
- γ is applied once per team decision.

**Monotonic mixer.**

```
Q_tot = w₂(s)ᵀ · ELU( W₁(s)ᵀ q + b₁(s) ) + b₂(s),     W₁ = |hyper₁(s)|,  w₂ = |hyper₂(s)|
```

- Non-negative weights and an increasing activation give ∂Q_tot/∂Q_i ≥ 0. So the decentralised argmax of each Q_i is also the argmax of Q_tot (the IGM property).
- Tests check non-negative weights and gradients, and check IGM by exhaustive search over joint actions.
- VDN (Q_tot = Σ Q_i) is available as `qmix.mixer: vdn`.

**Target (double Q):** j is the partner acting at the next team decision.

```
a*_j = argmax_{a ∈ legal(o′ʲ)} Q_θ(o′ʲ, a)
y    = r + γ (1 − d) · Mixer_ψ⁻( [Q_θ⁻(o′ʲ, a*_j), Q_θ⁻(o′^{1−j}, WAIT)], s′ )
L(θ, ψ) = E[ Huber( Q_tot(s, a) − y ) ]
```

**Execution** uses only the agent network over legal moves. The mixer and s_T are training-only; a test plays a full match with the mixer's forward replaced by a function that raises.

QMIX can be trained against random, heuristic or frozen-checkpoint opponents (`seats.opponent_mix`). Against fixed opponents the team faces a stationary Dec-POMDP, exactly QMIX's setting. Self-play is also supported.

---

## 6. Self-play and opponent selection (`marl/selfplay/`, `marl/envs/seats.py`)

`seats.opponent_mix` picks, per episode, who controls the other team:

| Source | Meaning |
|---|---|
| `self` | **Mirror self-play.** All four seats are the learner, and both teams' data is used. Every Phase 4 run used this |
| `random`, `greedy`, `heuristic` | A fixed baseline team. The learner controls one team, drawn uniformly per episode |
| `"<algo>=<checkpoint.pt>"` | A frozen trained policy |
| `pool` | **Controlled self-play.** A frozen snapshot of the learner from the opponent pool |

**Pool strategies** (`marl/selfplay/strategies.py`). p_j is an exponential moving average of the learner's score against entry j:

| Strategy | Weight of entry j |
|---|---|
| `latest` | 1 for the newest snapshot, 0 otherwise |
| `uniform` | 1 |
| `recency` | decay^age |
| `pfsp_hard` | (1 − p_j)², the AlphaStar "hard" weighting; floored so no entry gets zero weight |
| `pfsp_var` | p_j (1 − p_j) |

**Ratings.**
- Online Elo per pool entry.
- For tournaments, **Bradley–Terry** strengths fitted to the pairwise win matrix W (`marl/selfplay/ratings.py`), reported on the Elo scale:

  ```
  P(i beats j) = π_i / (π_i + π_j),     rating_i = 400 · log₁₀ π_i + const
  ```

  Fitted with Zermelo's fixed-point (minorise–maximise) iteration. A prior of 0.5 virtual wins each way per played pair keeps undefeated entries finite. The ratings do not depend on match order.

---

## 7. Evaluation and statistics

**Duplicate format** (`evaluation/benchmark.py`, `marl/evaluation/evaluator.py`).
- For each deal seed, two full matches to 21 are played on the same deal sequence, with A on team 0 and then on team 1.
- This cancels most of the deal luck and the first-mover advantage. It is not complete: once the two matches' decisions differ, the later cards differ too.
- Trained policies play deterministically (masked argmax).
- Agent RNG seeds are a fixed function of the deal seed and seat.

**Win rate and Wilson interval** (`evaluation/stats.py`). With x wins in n matches, p̂ = x/n and z = 1.96:

```
centre = (p̂ + z²/2n) / (1 + z²/n),   half-width = z √(p̂(1−p̂)/n + z²/4n²) / (1 + z²/n)
```

- Matches are counted individually.
- The two matches of a duplicate pair are not independent, so treating them as independent is a conservative simplification for the variance reduction, but not an exact one.

**Score difference:** the mean ± normal-approximation 95 % CI of (A's match score − B's).

**Across training seeds** (`marl/cli/compare.py`): the mean and standard deviation of per-seed win rates, plus a pooled Wilson interval over all matches. **Each seed is one independent training run**, and the seed-level spread is the quantity that matters for algorithm comparisons.

**Not implemented yet:** paired bootstrap over duplicate pairs, IQM with stratified bootstrap (Agarwal et al., 2021) and Holm–Bonferroni correction. These are planned in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) §5.

---

## References

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*; Schulman et al. (2016), *High-Dimensional Continuous Control Using Generalized Advantage Estimation*.
- de Witt et al. (2020), *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* (IPPO).
- Yu et al. (2022), *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO).
- Mnih et al. (2015), *Human-level control through deep reinforcement learning*; van Hasselt et al. (2016), *Deep Reinforcement Learning with Double Q-learning*.
- Rashid et al. (2018), *QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning*; Sunehag et al. (2018), *Value-Decomposition Networks*.
- Vinyals et al. (2019), *Grandmaster level in StarCraft II using multi-agent reinforcement learning* (PFSP).
- Agarwal et al. (2021), *Deep Reinforcement Learning at the Edge of the Statistical Precipice*.
- Terry et al. (2021), *PettingZoo: Gym for Multi-Agent Reinforcement Learning*.
