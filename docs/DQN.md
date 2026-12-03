# Independent DQN for turn-based Chkobba

Code: `marl/algorithms/dqn/algorithm.py`, `marl/buffers/replay.py`, `marl/models/networks.py::CandidateQNetwork` / `masked_max`. Config: `configs/dqn.yaml`. Tests: `tests/test_dqn.py`.

## 1. Is the existing action representation suitable for DQN?

**Not with a standard Q-head.** The environment's action space is `Discrete(64)`, where index *k* means "the k-th legal action in canonical order (played-card id, then captured-card ids)". The **same index is a different move in different states**: over 20 random states, slot 0 held more than 5 different moves (`test_slot_indices_change_meaning_between_states`). A conventional DQN head `Q(s) ∈ ℝ⁶⁴` would ask output unit *k* to represent a different move from one state to the next. It could not share what it learns about a move across states or slots, and generalisation would suffer badly.

**State-conditioned action representation used instead.** Each legal move is described by its *content*, `c_k = [one-hot played card (40) ‖ captured-cards mask (40)]`, which the observation already provides for every legal slot. The Q-function scores (state, move-content) pairs:

```
Q(o, c_k) = V(h(o)) + ⟨P h(o), g(c_k)⟩ / √C + b(g(c_k))
```

- h is an MLP over the 217 base features; g is an MLP over the candidate.
- The same move gets the same value in whichever slot it appears: the network is permutation-equivariant over slots (tested). Values generalise across states through g.
- Unlike the PPO actor, a state-only term V(h) is included. A softmax ignores it, but Q-values must carry the state's value for bootstrapping.
- The environment interface is unchanged: the agent still answers with a slot index, the argmax of `Q(o, c_k)` over legal slots.

## 2. Transitions in a turn-based game

As for PPO (docs/MAPPO.md §1), each agent's experience is a semi-MDP over **its own decisions**:

```
(o_k, a_k, r_k, o_{k+1}, done_k)
```

- `o_{k+1}` is the agent's observation at its *next* decision. The three other agents' moves happen in between and are part of the environment's dynamics.
- `r_k` is everything credited to the agent in between, read from PettingZoo's cumulative rewards.
- `done_k = 1` only on the last decision of a *terminated* trajectory.
- A *truncated* trajectory (match mode, `max_rounds`) is not done: its last transition bootstraps from the observation at truncation (`Trajectory.final_obs`).
- γ = 0.99 applies once per own decision.
- Inactive agents generate no transitions.

## 3. Algorithm

| Component | Choice |
|---|---|
| Q-network / target | `CandidateQNetwork` (256-wide state MLP × 2, 128-wide candidate MLP × 2), plus a frozen copy as the target |
| Replay | Ring buffer per policy (50,000 transitions), uniform sampling with a seeded RNG. It stores the next state's **legal mask**. Base features are float16 (error < 5e-4), about 2.2 KB per transition including the next observation |
| Exploration | ε-greedy: with probability ε a **uniformly random legal** slot, otherwise the **masked** argmax. ε decays linearly 1.0 → 0.05 over the first 40% of the budget. Evaluation is always greedy |
| Target (double DQN) | a* = argmax over legal(o') of Q_θ(o', a'); y = r + γ(1 − done)·Q_θ⁻(o', a*). The vanilla version (max over legal of Q_θ⁻) is available with `double_dqn: false` |
| Masked max | Illegal slots are filled with the most negative finite float before max/argmax, so an illegal slot can never be chosen, even when its Q-value is huge (tested). A terminal transition stores a dummy next observation with one legal slot, so the max is well defined, and (1 − done) = 0 removes it |
| Loss | Huber (δ = 1) on Q_θ(o, a) − y |
| Optimiser | Adam, lr 2.5e-4, gradient-norm clipping at 10 |
| Replay ratio | 8 sampled transitions per newly collected transition: `ceil(new × 8 / 256)` gradient steps after each collection of 2,048 decisions. Learning starts once a buffer holds 5,000 transitions |
| Target update | Hard copy every 250 gradient steps (`target_update_every`), or Polyak averaging with `tau` < 1 |

## 4. Independent agents and how the two teams are trained

- With `seats.sharing: independent` (default), **each seat has its own Q-network, target network, optimiser and replay buffer** (`seat_0..seat_3`). Partners do not share parameters or data. `team` (one learner per team) and `shared` are also supported.
- **Self-play** (`opponent_mix: {self: 1.0}`): all four seats are learners. Team 0 (seats 0 and 2) and team 1 (seats 1 and 3) are trained *simultaneously*, each against the current versions of the other team. Rewards are team-shared and zero-sum: each round ends with ±(team points − opponent points)/5. Partners are coupled only through this shared reward.
- **Known consequence: non-stationarity.** From each learner's point of view, the other three agents are part of the environment and keep changing. Old transitions in replay describe opponents and partners that no longer exist. The buffer is therefore kept moderate (50k transitions per seat, about the last 200k decisions overall). Fingerprinting replay with training progress, or importance weighting, are known remedies; they are not implemented.
- **Alternative regime:** `opponent_mix` can include baselines (`{self: 0.5, greedy: 0.25, heuristic: 0.25}`). The learners then control one team and the baseline the other, which gives a stationary opponent in those episodes.

## 5. Reproducibility and checkpoints

- Seeds come from the master seed: network init, per-policy replay sampling, exploration (the runner's action generator), environment deals and seat sampling. Two runs with the same seed give identical parameters (tested).
- Checkpoints contain the online and target networks, optimisers, replay RNG states, gradient-step counters and ε. **Replay contents are not checkpointed** (about 100 MB per seat), so a resumed DQN run refills its buffers and is *not* bit-identical to an uninterrupted run. This differs from PPO, whose resume is exact.

## 6. Results

**Status 2026-12-03:**
- The three seeds stopped at 55k–166k of 2M decisions, before their first evaluation (due at 205k). There are **no results**.
- They also stopped before their first checkpoint, so they cannot be resumed and must be restarted.
- See [README.md](../README.md) §7.2.
