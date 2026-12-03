# MAPPO for turn-based Chkobba — design and results

Code: `marl/algorithms/mappo/`, `marl/algorithms/ppo_base.py`, `marl/algorithms/ppo_common.py`, `marl/envs/runner.py`, `marl/buffers/rollout.py`, `marl/models/{networks,distributions,value_norm}.py`, `environment/encoding.py::encode_state_relative`. Config: `configs/mappo.yaml`. Tests: `tests/test_mappo.py` (plus the shared RL tests in `tests/test_marl_components.py` and `tests/test_ippo.py`).

---

## 1. How the environment schedules agents, and why it matters

`environment/chkobba_env.py` is a PettingZoo **AEC** environment.

- Exactly one agent acts per step: `agent_selection = player_{engine.current_player_id}`. Seats move in the order (start + k) mod 4, so in round mode every agent makes exactly 9 decisions in 36 moves.
- Rewards are **team-shared and zero-sum**, delivered when the episode ends:
  - round mode: ±(team points − opponent points)/5;
  - match mode: ±1.
- PettingZoo accumulates each agent's rewards in `_cumulative_rewards` and returns them at that agent's next `last()`.
- At termination, each agent receives a final `last()` and then retires with `step(None)`.

Most MAPPO implementations target **simultaneous-move** environments, where every agent acts at every step and one joint transition `(s, a_1..a_n, r, s')` is stored per step. Applied here, that would be wrong:

1. At every step 3 of 4 agents have no decision. Padding them with "no-op" samples would dilute the data three to one with transitions whose action has no effect, and would distort entropy and the advantage statistics.
2. Per-step GAE would chain value estimates across states where *different* agents are to move. An agent's advantage would then mix in critic errors from its partner's and opponents' turns.
3. Teammates never act in the same state, so there is no joint action to factorise.

### Design: each agent's decisions form its own semi-MDP

For agent *i*, let τ₁ < τ₂ < … < τ_K be the environment steps at which *i* acts. One **transition** of agent *i* is

```
(o_i(τ_k), s_i(τ_k), a_k)  →  next own decision state at τ_{k+1}   (or episode end)
r_k = Σ of rewards credited to i in (τ_k, τ_{k+1}]
```

The reward includes everything the partner's and opponents' moves produced in between. Rollouts read it from `env.last()` at the agent's next turn, or at its dead step (`marl/envs/runner.py`). **Inactive agents produce no samples.** Each agent's trajectory ends at its dead step: terminated (true end of the round or match) or truncated (`max_rounds`).

Discounting is **per own decision** (γ applies once between τ_k and τ_{k+1}). That is the correct discount for the semi-MDP each agent actually experiences.

*Verified by tests:*
- 9 samples per agent per round, with no samples between own turns (consecutive own decisions are exactly 4 moves apart);
- the reward arrives only on the last decision and is zero-sum between teams;
- the recorded action is legal under its stored mask;
- truncated trajectories bootstrap.

---

## 2. Centralised critic (CTDE)

### 2.1 What the critic sees

`V_φ(x_i)` with `x_i = [ s_i ; o_i ]` (422 + 217 = 639 inputs), evaluated at agent *i*'s decision points.

- **`s_i` = seat-relative global state** (`encode_state_relative(engine, i)`): all four hands, the table, every captured pile, the remaining deck (as a set; its order is not needed), current and starting player, last capturer, deal progress, chkobbas and match scores. Seats are **rotated so that *i* is seat 0 and its partner seat 2**. This is the "agent-specific global state" recommended by Yu et al. (2022): one critic can evaluate every seat, and "my team" vs "their team" has a fixed position in the input. With perspective 0 it equals the env's absolute `state()` (tested).
- **`o_i` = the agent's own base observation** (217 features). It is mostly derivable from `s_i`, but including it gives the critic the agent-specific features (unseen cards, team-relative piles) directly. This follows the paper's agent-specific + local-feature construction.

### 2.2 What the critic estimates

`V(x_i) ≈ E[ Σ_k γ^k r_k | s_i(τ₁), joint policy ]`: the discounted team return from a state where *i* is to move, under the current joint policy (self-play: both teams use the learner). Hidden information is available to the critic only during training. It lowers the variance of the advantage, because the critic doesn't have to average over the unseen hands, and leaves the policy-gradient estimator unbiased. It is never available at execution.

### 2.3 Information boundary (no leakage into actors)

| Component | Inputs |
|---|---|
| Actor `π_θ(a \| o_i)` | base features, candidate features, legal mask: local only |
| Critic `V_φ([s_i ; o_i])` | adds the global state: training only |

How this is enforced:
- `ActorCriticPolicy.act(base, cand, mask)` has **no parameter** through which state could enter.
- `PolicyAgent.select_action(observation)` receives only the `Observation` dataclass.
- The runner computes `s_i` only for the critic, stores it next to (not inside) the observation, and the update feeds it only to `critic_features`.

Tests (`tests/test_mappo.py::TestCTDEBoundary`):
- the `act` signature has no state input;
- the actor's logits are bit-identical after all hidden cards are reshuffled, while the critic's value changes;
- full matches run with the critic replaced by a function that raises.

---

## 3. Advantage estimation

GAE over each agent's own decisions (`marl/buffers/rollout.py`), with V the centralised critic in return units:

```
δ_k = r_k + γ (1 − d_k) V(x_i(τ_{k+1})) − V(x_i(τ_k))
Â_k = δ_k + γ λ (1 − d_k) Â_{k+1}
R_k = Â_k + V(x_i(τ_k))          (value target)
```

Here d_k = 1 on the last decision of a *terminated* trajectory. For a *truncated* trajectory the last step bootstraps from `V(x_i)` evaluated at the truncation state; the runner computes that from the global state at the dead step.

Trajectories are always complete: the runner stops starting new episodes once the decision budget is reached and plays running episodes to the end, so no GAE is cut at a batch boundary. Advantages are normalised per minibatch.

**Alternative considered: a team-interleaved stream** (bootstrapping from the *partner's* next decision state). Partners share the team reward, so this is also a valid estimator, with bootstrapping two moves away instead of four. It was not chosen because it needs exact per-step reward timestamps to avoid double-counting team rewards, and it would make MAPPO differ from IPPO in more than the critic. It remains a possible ablation.

---

## 4. Policy, masking and the PPO objective

- **Actor (decentralised, candidate scoring).** The 64 action slots are the canonically sorted legal actions, so slot k means something different in every state. The actor scores candidates instead of having fixed output units:

  ```
  logit_k = ⟨Q h(o), g(c_k)⟩ / √C + b(g(c_k))
  ```

  - h is an MLP over base features; g is an MLP over the candidate (played card ‖ captured cards).
  - The dot product makes the state-dependent ranking of candidates learnable. A first version that scored `MLP([h ; g_k])` had state-path gradients that almost cancelled (softmax is shift-invariant), and its policy did not move: KL about 1e-6 per update. See `docs/IPPO.md`.
  - It is permutation-equivariant over slots (tested).
- **Masking** (`MaskedCategorical`).
  - Illegal logits are set to the most negative finite float. Using −inf would give NaN through 0·(−inf).
  - Probabilities are multiplied by the mask, so they are exactly 0 off-mask.
  - Sampling and argmax can only return legal slots, and entropy is computed over legal actions only.
  - `log_prob` of an illegal action raises.
  - Gradients are finite and exactly zero on illegal logits (tested).
- **PPO-clip:**

  ```
  L(θ, φ) = −E[min(ρ Â, clip(ρ, 1−ε, 1+ε) Â)] + c_v L_V − c_e H[π_θ(·|o)]
  ρ = π_θ(a|o)/π_old(a|o)
  ```

  ρ is computed over the masked distribution, so the mask is identical at collection and update time (it is stored with the sample). ε = 0.2, c_v = 0.5, c_e = 0.01.
- **Optimisation.**
  - Adam (lr 1e-3, linearly annealed), 4 epochs, minibatches of 1,024.
  - Gradient-norm clipping at 0.5, **separately for actor and critic**: a joint clip lets the larger critic gradient shrink the actor's step.
  - Optional KL early stop (off).

## 5. Value loss and value normalisation

`L_V = ½ E[(V̂_raw(x) − norm(R))²]` (optionally clipped; off by default).

With `ppo.value_norm: true` (MAPPO default), the critic predicts in a normalised space (`marl/models/value_norm.py`), using exponential moving averages with bias correction:

```
m ← βm + (1−β) mean(R),   q ← βq + (1−β) mean(R²),   d ← βd + (1−β)
μ = m/d,   σ² = max(q/d − μ², 0.01)
norm(R) = (R − μ)/σ,   V = σ V̂_raw + μ   (what GAE uses)
```

The statistics are updated with each batch's returns before its epochs, as in the MAPPO reference implementation. β = 0.995. Tests cover:
- debiasing after the first update;
- normalize/denormalize being inverses;
- tracking of shifting targets;
- `policy.value()` returning values in return units;
- IPPO checkpoints keeping their keys when it is off.

---

## 6. Parameter sharing, position and team identity

`seats.sharing` maps seats to policy ids (`marl/envs/seats.py`). The actor and critic are shared within the same group.

| Mode | Policies | Samples per network per update (self-play, 8,192 decisions) |
|---|---|---|
| `shared` (MAPPO default) | `main` for all seats | 8,192 |
| `team` | `team_0` (seats 0, 2), `team_1` (seats 1, 3) | 4,096 |
| `independent` (IPPO default) | `seat_0..3` | 2,048 |

Why sharing is sound here, and how position and team identity are handled:
- **Team identity is explicit in the inputs.** Observations and the critic state are seat-relative: "own team" and "opponent team" piles, chkobbas and scores sit in fixed slots, and in the state the partner is always seat 2. A shared network therefore always knows which cards and points are its team's.
- **Turn position is derivable from the inputs.** The relative hand sizes (who still holds cards) and the move/deal counters tell the agent whether it plays first or last in the deal. The critic's state also contains the starting player and the current player, relative to the agent. The rules treat seats symmetrically apart from turn order, so an absolute seat id would add no information. It was not added.
- `team` and `independent` remain available, for the case where position-specific behaviour or strategy diversity across seats turns out to matter.

## 7. Team-aware learning

- **Cooperation.**
  - Both partners receive the same team reward.
  - The centralised critic sees the partner's hand, so it can value states where the partner can exploit the table. The advantage of an action that sets up a partner capture is therefore estimated with much less noise than from a local critic.
  - Partners are always the learner policy (`seats.py`), so cooperation is learned *within* the team.
- **Competition.**
  - Rewards are zero-sum between teams.
  - In self-play both teams are learner-controlled and both teams' data is used, so the policy is trained against an opponent that improves with it.
  - Opponent mixes with baselines are configurable (`seats.opponent_mix`).
- **Not modelled (limitation):** the critic doesn't enforce zero-sum consistency between perspectives, V(s from team A) = −V(s from team B). Doing so (an antisymmetric critic or mirrored targets) is a possible extension.

## 8. Fair comparison with IPPO

`configs/mappo.yaml` is identical to `configs/ippo.yaml` except for:
- `algo` (centralised vs local critic);
- `ppo.value_norm`;
- `seats.sharing` (`shared` vs `independent`).

The two methods use the same budget (2M learner decisions), learning rate, PPO settings, network sizes, self-play setup and evaluation code. Because two things differ (critic and sharing), the comparison below also reports a MAPPO run with `independent` sharing, which isolates the effect of the centralised critic.

---

## 9. Results

**Status 2026-12-03:** no final evaluation has been run yet. Training-time evaluations (100 matches against random and greedy at each point) and the run progress are reported, with what they do and do not support, in [README.md](../README.md) §7. Figures: `docs/figures/`.
