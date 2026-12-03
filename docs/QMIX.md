# QMIX for Chkobba teams

Code: `marl/algorithms/qmix/algorithm.py`, `marl/models/mixers.py`, `marl/models/networks.py::AgentQNetwork`, `marl/buffers/team_replay.py`, runner support in `marl/envs/runner.py`, frozen opponents in `marl/envs/seats.py`. Config: `configs/qmix.yaml`. Tests: `tests/test_qmix.py`.

## 1. What is factorised, and what is not

QMIX (Rashid et al., 2018) learns a **cooperative** joint action-value Q_tot as a monotonic function of per-agent utilities. Chkobba has **two competing teams of two**.

**One four-agent QMIX would be wrong.** A monotonic mixer over all four agents makes ∂Q_tot/∂Q_i ≥ 0 for every agent, so the greedy joint action would *also maximise the opponents' utilities*. In a zero-sum game the sum of both teams' returns is constant, so "the joint value of all four agents" carries no learning signal, and the cooperative objective is simply the wrong objective.

**What is implemented instead:** QMIX factorises **one team's** value over its **two partners**:

```
Q_tot(s_team, a⁰, a¹) = Mixer_ψ([Q_θ(o⁰, a⁰), Q_θ(o¹, a¹)], s_team)
```

- Agent 0 is seat t and agent 1 is seat t+2, for team t.
- The reward is the team's own (zero-sum) reward.
- **The opposing team is part of the environment.** Who sits there is an explicit training choice (§5), never something the mixer models.

## 2. Sequential decisions

Partners never act in the same state. The seats move in order (start+k) mod 4, so a team's members alternate with opponents: team-0, team-1, team-0, team-1, and so on.

- **Team decision point:** any step at which one of the team's two agents acts. In round mode that is 18 per round (9 per partner), and the acting partner alternates every time (tested).
- **Joint action at a team decision point:** the acting partner chooses a real move. The waiting partner's only action is **WAIT**, a learner-side pseudo-action that is never sent to the environment. Its utility is Q_θ(o, WAIT), from a separate head on the same state embedding.
- **Team transition:**

  ```
  (s_k, o⁰_k, o¹_k, active_k, a_k, r_k, s_{k+1}, o⁰_{k+1}, o¹_{k+1}, active_{k+1}, done_k)
  ```

  - r_k is the team reward produced by the environment steps in [step_k, step_{k+1}), i.e. this team decision and the opponent move that follows.
  - The runner logs `env.rewards` after every live step together with its step index (exact timing). Team rewards are therefore never double-counted, although both partners receive them (tested, including a synthetic case with rewards in the middle of an episode).
  - done_k = 1 on the team's last decision of a terminated episode.
  - A truncated episode (match mode at `max_rounds`, never observed) drops its last team transition, because it has no next decision point.
- **Discount:** γ = 0.99 applies once **per team decision**.

**Why not a simultaneous formulation?** Treating a "trick" of 4 moves as one joint step would make the second partner's observation depend on information that doesn't exist yet when the first partner acts. Padding to simultaneous steps would also create joint actions that never happen. The team-decision-point formulation with WAIT represents exactly what happens. It is also the standard way PyMARL-style code handles agents that cannot act at a given step (only a no-op available).

## 3. Networks and the centralised state

| Component | Input | Role |
|---|---|---|
| Agent network Q_θ (`AgentQNetwork`), shared by both partners | The agent's **own local observation** (base features + legal candidates) | Candidate Q-values `V(h) + ⟨P h, g(c_k)⟩/√C + b(g(c_k))` (as in `docs/DQN.md` §1: slot indices are state-dependent, so moves are scored by content), plus the WAIT head |
| Mixer ψ (`QMixer`) | Partner utilities [Q⁰, Q¹] and **s_team** | Q_tot (training only) |
| Target copies θ⁻, ψ⁻ | same | Bellman targets |

**Mixer:**

```
Q_tot = w₂(s)ᵀ · ELU(W₁(s)ᵀ q + b₁(s)) + b₂(s)
```

- W₁(s) ∈ ℝ^{2×32} and w₂(s) ∈ ℝ^{32} come from hypernetworks (64 hidden units), passed through |·|.
- Since all weights are non-negative and ELU is increasing, **∂Q_tot/∂Q_i ≥ 0** for every state.
- So maximising each Q_i separately maximises Q_tot (IGM): decentralised greedy play is consistent with the centralised value.
- b₂(s) is a small state-value network.
- Tests cover:
  - non-negative weights under strongly signed random parameters;
  - non-negative gradients;
  - Q_tot never decreasing when any utility increases;
  - an exact manual forward computation;
  - IGM checked by exhaustive search over joint actions.
- VDN (Q_tot = ΣQ_i) is available as `qmix.mixer: vdn`.

**Centralised state s_team** = `encode_state_relative(engine, t)`: the global state (all hands, deck, piles, scores, current and starting player) from **the team's perspective**. The team's own seats are relative seats 0 and 2, and the opponents 1 and 3. It is the same whichever partner is acting; the acting partner is identified by the current-player field.

- Only the mixer receives it, during training.
- Execution uses Q_θ(o, ·) over legal moves and nothing else. A test replaces the mixer's `forward` with a function that raises and plays a full match.

## 4. Learning

- **Replay:** a team-transition ring buffer, 30,000 per team learner, about 6 KB per transition (float16 base features and states). It stores both partners' observations, the acting index and the next legal mask. Terminal rows get a dummy next state with one legal slot.
- **Target (double Q):**

  ```
  a*_j = argmax_{a ∈ legal(o'^j)} Q_θ(o'^j, a)        for the agent acting at the next decision
  y    = r + γ(1 − done) · Mixer_ψ⁻([Q_θ⁻(o'^j, a*_j) | Q_θ⁻(o'^{1−j}, WAIT)], s')
  ```

  Checked by hand against stub networks, both vanilla and double.
- **Loss:** Huber(Q_tot − y), with Adam (lr 2.5e-4) over the agent network and mixer jointly, and gradient-norm clipping at 10.
- **Target networks:** both the agent network and the mixer are copied every 250 gradient steps (or Polyak-averaged with τ < 1). Tested: hard copy, soft averaging, and frozen in between.
- **Exploration:** ε-greedy over legal moves for the acting partner (1.0 → 0.05 over 40% of the budget).
- **Replay ratio:** 8 sampled transitions per new one. Learning starts after 3,000 transitions.

## 5. Opponent-learning setups

`seats.opponent_mix` chooses, per episode, who controls the other team. Every setup is tested.

| Setup | `opponent_mix` | Team learner(s) | Stationary? | Use |
|---|---|---|---|---|
| Random opponents | `{random: 1}` | one team per episode (random side) | yes | sanity check; easy curriculum start |
| Heuristic opponents | `{heuristic: 1}` (or `greedy`) | one team | yes | a non-trivial fixed opponent; QMIX's Dec-POMDP assumptions hold exactly |
| Frozen learned opponents | `{"ippo=runs/.../last.pt": 1}` | one team | yes (the checkpoint is never updated) | training against strong fixed policies; a checkpoint pool for league-style training |
| **Self-play (default)** | `{self: 1}` with `sharing: shared` | **one** team learner plays **both** teams and learns from both teams' transitions | no | symmetric zero-sum training, the same regime as the IPPO/MAPPO experiments |
| Self-play, two learners | `{self: 1}` with `sharing: team` | `team_0` and `team_1` learn separately | no | co-evolving teams, for comparison |

Mixtures such as `{self: 0.5, heuristic: 0.25, "ippo=...": 0.25}` combine them.

**Notes:**
- Against fixed opponents (random, heuristic, frozen), the opponents are a fixed part of the environment's dynamics, so the team faces a stationary cooperative Dec-POMDP. This is exactly QMIX's setting.
- In self-play the opponent keeps changing, so old replay data describes outdated opponents. The buffer is kept moderate (30k team transitions), and mixing in fixed opponents is the recommended remedy if training is unstable.
- `sharing: independent` is rejected for QMIX: the mixer factorises a *team*, so partners must belong to the same learner.

## 6. Limitations specific to this game

- QMIX's main benefit, credit assignment among agents acting *at the same time*, is weaker here: at every team decision only one partner acts. The value factorisation then works mostly through the state-dependent mixing of the actor's utility with the waiting partner's WAIT utility. The waiting utility acts like a learned estimate of how good the position is for the partner.
- The monotonicity constraint limits which joint value functions can be represented (the standard QMIX limitation).
- Like DQN, a resumed run refills its replay buffer, so resume is not bit-identical.

## 7. Evaluation

The protocol is the same as for IPPO and MAPPO (`marl/cli/compare.py`):
- each seed's final `last.pt`, deterministic play;
- full matches to 21 in duplicate format on held-out deal seeds;
- vs random, greedy and heuristic, plus cross-play against IPPO, MAPPO and DQN checkpoints;
- mean ± sd across seeds and pooled Wilson intervals.

*Results: pending — see §8.*

## 8. Results

**Status 2026-12-03:**
- The three seeds stopped at 16k–21k of 2M decisions, before any evaluation or checkpoint. There are **no results**.
- See [README.md](../README.md) §7.2.
