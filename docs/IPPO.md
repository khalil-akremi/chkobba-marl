# IPPO — implementation notes and results

Code: `marl/algorithms/ippo/`, built on the shared PPO code (`marl/algorithms/ppo_base.py`, `ppo_common.py`), rollout runner (`marl/envs/runner.py`), GAE buffer (`marl/buffers/rollout.py`), masked distribution and networks (`marl/models/`). Config: `configs/ippo.yaml`; smoke config: `configs/ippo_smoke.yaml`. Tests: `tests/test_ippo.py`, `tests/test_marl_components.py`.

## Method

- **Independent learners.** By default each seat has its own actor-critic (`seats.sharing: independent`, policies `seat_0..seat_3`). Each learns from its **own local observation only**, with a local critic V(o_i). The partner and opponents are part of the environment from each policy's point of view.
- **Turn-based rollouts.**
  - A transition runs from an agent's decision to its own next decision, and its reward is whatever was credited to the agent in between.
  - GAE runs over the agent's own decisions, with γ = 0.99 per decision and λ = 0.95.
  - Only complete episodes are used.
  - Details are in `docs/MAPPO.md` §1 and §3; IPPO uses the same machinery with a local critic.
- **Masked candidate-scoring actor.** Illegal slots get exactly zero probability, and entropy is computed over legal actions only (`docs/MAPPO.md` §4).
- **PPO.**
  - Clip 0.2, value coefficient 0.5, entropy coefficient 0.01.
  - 4 epochs, minibatches of 1,024, Adam with lr 1e-3 annealed linearly.
  - Gradient-norm clipping at 0.5, separately for actor and critic.
- **Training regime.** Self-play: all four seats are learner policies. Single-round episodes with reward ±(team points − opponent points)/5, 32 parallel environments, 8,192 learner decisions per update, 2M decisions in total.
- **Evaluation.**
  - Deterministic (argmax) policies play **full matches to 21** in the duplicate format (each deal twice, teams swapped) on held-out deal seeds (1,000,000+).
  - Match-score features are zeroed, because the policy was trained on single rounds where they are always 0.
  - Evaluation is separate from training and never feeds back into it.

## Issues found while building it (and how they were checked)

1. **The policy did not move.** In the first version the actor scored `MLP([h(state) ; g(candidate)])`, with the output layer initialised at gain 0.01. On a 400k-decision pilot, approx-KL stayed around 1e-6 per update and entropy stayed flat (0.62, uniform), while the critic did learn (explained variance 0.38).
   - Measured cause: softmax is shift-invariant, so the gradient through the state pathway nearly cancels. Per-element gradients in the state layers were around 4e-7, below Adam's ε. On top of that, a joint gradient clip let the critic's larger gradients shrink the actor's.
   - Fix: a pointer-style bilinear scorer `⟨Q h, g_k⟩/√C + b(g_k)` and separate clipping for actor and critic. KL rose about 100× (7e-5).
2. **The learning rate was too small for this signal.** With one end-of-round reward per 9 decisions, the gradient signal-to-noise ratio is low. lr 3e-4 → KL ≈ 1e-5; 1e-3 → KL ≈ 4e-3 and clip fraction ≈ 0.05 (healthy); 3e-3 → clip fraction 0.16 and rising. **lr = 1e-3 chosen.**

Neither change was chosen by looking at win rates; they were chosen from optimisation diagnostics (KL, clip fraction, entropy).

## Results

**Status 2026-12-03:** no final evaluation has been run yet. Training-time evaluations (100 matches against random and greedy at each point) and the run progress are reported, with what they do and do not support, in [README.md](../README.md) §7. Figures: `docs/figures/`.
