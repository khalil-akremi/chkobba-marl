# RL Infrastructure — Architecture Proposal (Phase 4A)

> **Status (2026-12-03): implemented.** This was the Phase 4A proposal; it is kept as the design record.
> - The code in `marl/` follows it, with two differences in naming: `marl/core/tracking.py` replaces `logging.py`, and the network modules live in `marl/models/networks.py`.
> - Current overview: [README.md](../README.md) §3. Formulation: [METHODS.md](METHODS.md).
> Builds on: `environment/` (PettingZoo AEC env, Phase 2), `agents/` + `evaluation/` (baselines and benchmark, Phase 3), and the design in [ALGORITHM_DESIGN.md](ALGORITHM_DESIGN.md).
> Target algorithms: **IPPO, MAPPO, DQN, QMIX**. Phase 4A builds only the shared infrastructure; each algorithm is a later, separate phase.

---

## 1. What makes this problem specific

| Property | Consequence for the architecture |
|---|---|
| **Turn-based (AEC)**: one of 4 agents acts per env step | Rollouts are collected as *per-agent decision streams*, not per env step. A transition runs from one of my decisions to my next one, and its reward is everything credited to me in between. |
| **Variable legal action set** (1–19 legal of 64 slots; slot meaning changes every state) | Policies and Q-functions **score candidates** (`f(h, candidate_k)`) rather than using fixed output units. Every algorithm masks: sampling, argmax, entropy and Q-targets all run over legal slots only. |
| **Partial observability** | Actors see only the seat-relative local observation. Global state (all hands) is a separate, *training-only* input to centralized critics and mixers. The type system keeps them apart (§4.2). |
| **2 vs 2: cooperative within a team, zero-sum between teams** | Rewards are team-shared and zero-sum (env, Phase 2). The trainer decides which seats a learner controls and who the opponents are (self-play, snapshot pool, baselines). |
| **Seat symmetry** (seat-relative observations) | One shared network can play every seat and both teams. Parameter sharing is a *mapping* from agent → policy id, so shared and independent setups use the same code (§4.5). |
| **Large sparse observation** (5,337 floats, of which 5,120 are candidate features) | Buffers store a **compact form**: base features (217 floats), candidate card ids, captured-card bitmasks and the mask. That is about 3.2 KB instead of 23 KB per transition. It is expanded to dense tensors per minibatch. |

---

## 2. Package layout

A new top-level package, `marl/`, so it doesn't collide with the existing `agents/` and `evaluation/`. One responsibility per module; each algorithm gets its own sub-package.

```
marl/
├── core/
│   ├── interfaces.py      Policy, Algorithm, Trainer ABCs (§4)
│   ├── types.py           DecisionStep, Batch, PolicyInput/CriticInput, compact obs dataclasses
│   ├── config.py          typed config dataclasses, YAML load/save, CLI overrides, validation, hash
│   ├── seeding.py         master seed → SeedSequence tree; global seeding; RNG state capture/restore
│   ├── checkpoint.py      CheckpointManager: atomic save, keep-last-K + best, resume, policy export
│   ├── logging.py         Logger facade + backends (JSONL/CSV always, TensorBoard optional), run dirs
│   └── registry.py        algorithm name → (Algorithm class, config class)
├── envs/
│   ├── preprocessing.py   ObsProcessor: env obs ↔ compact ↔ tensors; seat-relative global state
│   ├── runner.py          turn-based rollout runner over N envs; per-agent decision streams
│   └── seats.py           SeatAssignment: which policy plays each seat this episode
├── models/
│   ├── encoders.py        MLP state encoder (optional GRU later)
│   ├── candidate.py       candidate encoder + scorer (shared by actor, Q-net)
│   ├── distributions.py   MaskedCategorical (safe masking, entropy over legal actions only)
│   ├── heads.py           PolicyHead, ValueHead, QHead (+ WAIT action for QMIX, §5.4)
│   └── mixers.py          VDN (sum) and QMIX (monotonic hypernetwork) mixers
├── buffers/
│   ├── rollout.py         on-policy storage + GAE per agent stream (IPPO/MAPPO)
│   ├── replay.py          off-policy replay with next-state mask (DQN)
│   └── team_episode.py    team-level transitions for value factorization (QMIX)
├── algorithms/
│   ├── ppo_common.py      clipped surrogate, value clipping/normalization, PPO update loop
│   ├── ippo/              (Phase 4B)  algorithm.py, config.py
│   ├── mappo/             (Phase 4C)  algorithm.py, config.py
│   ├── dqn/               (Phase 4D)  algorithm.py, config.py
│   └── qmix/              (Phase 4E)  algorithm.py, config.py
├── training/
│   ├── trainer.py         generic loop: collect → update → log → evaluate → checkpoint
│   └── opponent_pool.py   frozen snapshots + baselines for self-play
├── evaluation/
│   ├── policy_agent.py    PolicyAgent(BaseAgent): a trained policy usable in Simulator/benchmark
│   └── evaluator.py       periodic and offline evaluation on held-out seeds (duplicate format)
└── cli/
    ├── train.py           python -m marl.cli.train --config configs/ippo.yaml --set seed=3
    └── evaluate.py        python -m marl.cli.evaluate --checkpoint runs/.../best.pt --opponents heuristic
configs/                   YAML defaults per algorithm (ippo.yaml, mappo.yaml, dqn.yaml, qmix.yaml)
```

Dependency direction is strictly downward: `cli → training → algorithms → {models, buffers} → envs → core`. `core` and `envs` import no algorithm. The existing `game/`, `environment/`, `agents/` and `evaluation/` are used but not modified, apart from the encoder change proposed in §3.

---

## 3. Shared observation preprocessing (`marl/envs/preprocessing.py`)

The env emits `{"observation": float32[5337], "action_mask": int8[64]}` (layout `environment/encoding.py::OBS_LAYOUT`).

`ObsProcessor` provides three views of the same data:

| View | Contents | Used for |
|---|---|---|
| **Compact** (storage) | `base: float32[217]`, `cand_card: int8[64]` (−1 = padding), `cand_capture: int64[64]` (40-bit captured-card bitmask), `mask: bool[64]` | rollout/replay buffers (~3.2 KB per transition) |
| **Tensor** (model input) | `base [B,217]`, `cand [B,64,80]` (one-hot card ‖ captured mask), `mask [B,64]` | networks; expanded per minibatch on the device |
| **Critic** (training only) | seat-relative global state `[B,422]` (all hands, deck, captured piles, rotated so the evaluated agent is seat 0) | MAPPO critic, QMIX mixer |

A round-trip test (`dense → compact → dense == identity`) pins it down.

**Proposed refactor (decision R2): one encoder for training and evaluation.** Today `encode_observation(engine, player_id)` reads the engine. A trained policy evaluated through the existing `Simulator`/benchmark only receives an `Observation` dataclass. To guarantee identical inputs in training and evaluation, I propose a single function `encode_from_observation(Observation) -> ndarray`. Every field it needs is in `Observation`: hand, table, public history → team piles, last capturer, unseen cards, hand sizes, counters, scores, legal actions. The env would build an `Observation` for the observing seat and call it. This requires the roadmap item P1.4, `Observation.from_engine(engine, player_id)` for any seat. A parity test against the current engine-based encoder protects the change.

**Seat-relative global state.** `env.state()` uses absolute seats, which suits PettingZoo. Critics need an *agent-specific* global state (the MAPPO paper's recommendation) so one shared critic works for every seat. This becomes a new `encode_state(engine, perspective=player_id)` variant, with no change to `env.state()`.

---

## 4. Core interfaces (`marl/core/interfaces.py`)

### 4.1 `Policy` — acting (the common agent interface)

```python
class Policy(ABC):
    policy_id: str
    def act(self, inp: PolicyInput, *, deterministic: bool) -> PolicyOutput: ...
        # PolicyOutput: actions[B], log_probs[B] | None, values[B] | None, hidden | None
    def initial_hidden(self, batch_size: int): ...        # None for feed-forward
    def state_dict(self) / load_state_dict(self, sd): ...
```

- Batched over all decision points currently pending for this policy (across envs and seats).
- `deterministic=True` → masked argmax (evaluation). `False` → masked sampling (PPO) or ε-greedy over legal slots (DQN/QMIX), using the policy's own seeded `torch.Generator`.
- **`PolicyInput` has no global-state field**, so an actor cannot see hidden information by construction.

**Relation to the existing `BaseAgent`.** `Policy` is the batched, tensor-level interface used during training. `marl/evaluation/policy_agent.py::PolicyAgent(BaseAgent)` wraps any `Policy` (deterministic, batch of 1) so trained agents plug into `Simulator`, `benchmark.py` and the env adapter exactly like Random/Greedy/Heuristic. This is the bridge between training and the existing evaluation stack.

### 4.2 `Algorithm` — learning

```python
class Algorithm(ABC):
    requirements: DataRequirements     # on_policy?, needs_global_state?, needs_next_obs?, team_level?
    def policies(self) -> dict[str, Policy]: ...
    def update(self, batch) -> dict[str, float]: ...         # returns metrics
    def state_dict(self) / load_state_dict(self, sd): ...     # nets + optimizers + algo counters
```

`DataRequirements` tells the runner and buffer *what to record*. For example, global state is captured only when `needs_global_state` is set, as for MAPPO and QMIX. Algorithms never touch the env directly.

### 4.3 `Trainer` — the loop (generic, algorithm-agnostic)

```python
class Trainer:
    def __init__(self, cfg, algorithm, runner, buffer, seats, logger, checkpoints, evaluator): ...
    def train(self):
        while env_steps < cfg.total_env_steps:
            seats.sample_episode_lineups()      # self-play / pool / baselines
            steps = runner.collect(...)          # DecisionSteps → buffer
            if buffer.ready(): metrics = algorithm.update(buffer.sample_or_drain())
            logger.log(metrics, step=env_steps)
            if due(eval):  evaluator.run(algorithm.policies(), step)      # separate envs + seeds
            if due(ckpt):  checkpoints.save(step, trainer_state())
```

The same loop works on-policy (drain the buffer every iteration) and off-policy (sample from replay every `train_freq` steps). That difference lives in the buffer and the config, not in the trainer.

### 4.4 Rollout runner and turn-based credit (`marl/envs/runner.py`)

- Holds N env instances (in-process first; a multiprocess version later behind the same API).
- Each tick it gathers every env's acting agent, groups them **by policy id**, does one batched `act` per policy, and steps each env.
- **Decision streams:** for each (env, agent), the runner keeps the last pending decision. Rewards arriving from *any* env step, including opponents' and the partner's moves, are added to that pending decision. When the agent decides again or the episode ends, the pending decision is closed into a `DecisionStep(obs, mask, action, logp, value, reward, done, next_obs, next_mask, global_state, team, policy_id, episode_id, t)`.
- Discounting is per **own decision** (9 per round in round mode), which matches the semi-MDP each agent experiences.
- Only learner-controlled seats are written to the buffer. Opponents (snapshots or baselines) are acted for but not recorded.

### 4.5 Parameter sharing vs independent policies (`marl/envs/seats.py`)

One mechanism covers all configurations: a **policy mapping** `agent → policy_id`, resolved per episode.

| Mode | Mapping | Notes |
|---|---|---|
| `shared` (default) | all learner seats → `"main"` | valid because observations are seat-relative; doubles data in self-play |
| `team_shared` | team 0 → `"team0"`, team 1 → `"team1"` | two co-evolving team policies |
| `independent` | seat i → `"seat_i"` | ablation; four times the parameters |

An optional `agent_id_onehot` feature lets a shared network specialise by seat. It is off by default, because seats are symmetric under the relative encoding.

**Opponents and teammates.** `SeatAssignment` picks, per episode, which *team* the learner controls and who sits on the other:

| Opponent source | Description |
|---|---|
| `self` | the learner itself; both teams' data is used |
| `pool` | a frozen snapshot from `OpponentPool` |
| `baseline` | `random`, `greedy` or `heuristic`, through a `BaselinePolicy` wrapper around the existing `BaseAgent`s |

Mixture weights come from the config (ALGORITHM_DESIGN.md §6.4). Partners are always the learner's own policy, so cooperation is learned within the team.

### 4.6 Action masking (`marl/models/distributions.py`, `heads.py`)

| Where | How the mask is applied |
|---|---|
| Logits | `logits.masked_fill(~mask, finfo.min)`. A large finite value, not `-inf`, avoids NaN in log-softmax and entropy. |
| `MaskedCategorical` | Sampling, `log_prob` and entropy over legal slots only. It asserts that every row has at least one legal action, and that a stored action is legal under its stored mask. |
| Q-learning | Targets use `max` over the **next state's** mask, so replay stores `next_mask`. ε-greedy explores uniformly over legal slots. |
| Candidate scoring | The model is permutation-equivariant over slots: the same candidate gets the same score in any slot. This suits our action space, where the meaning of a slot changes every state. |

---

## 5. How each target algorithm plugs in

| | IPPO | MAPPO | DQN | QMIX |
|---|---|---|---|---|
| Actor input | local obs | local obs | local obs | local obs |
| Learned value | V(local obs) | **V(seat-relative global state)** | Q(local obs, candidate) | Q_i(local obs, candidate) + **mixer(global state)** |
| Buffer | `rollout` | `rollout` (+ state) | `replay` (+ next mask) | `team_episode` (+ state) |
| Update | `ppo_common` | `ppo_common` + value normalization | double-DQN target, target network | TD on Q_tot, target network + mixer |
| Policy sharing | mapping (§4.5) | mapping (§4.5) | mapping (§4.5) | shared within a team (required by the mixer) |
| Shared modules | encoders, candidate scorer, MaskedCategorical, runner, seats, config, logging, checkpoints, evaluator | (same) | (same) | (same) |

### 5.4 QMIX in a turn-based game (**decision R5**)

QMIX mixes the Q-values of teammates who act *at the same time*. Here partners never act simultaneously. Proposed adaptation, the standard pattern for turn-based play in PyMARL-style codebases:

- At each of a team's decision points, the acting partner chooses a real action. The inactive partner has a single learner-side **WAIT** action (index 64, never sent to the env).
- `Q_tot = mixer([Q_active(o, a), Q_inactive(o', WAIT)], s)`, with monotonic mixing conditioned on the global state.
- A team transition runs from one team decision to the next, with the reward accumulated in between (the opponents' moves are part of the environment).

QMIX's usual advantage (credit assignment among simultaneous actors) is therefore *weaker* here. It is kept as a research comparison, and the docs will say so. VDN (sum mixer) comes for free as an ablation.

---

## 6. Configuration (`marl/core/config.py`, `configs/*.yaml`)

- **Typed dataclasses**, nested by component:
  - `ExperimentConfig { seed, total_env_steps, device, run_name }`
  - `EnvConfig { episode_mode, reward_scale, num_envs, ... }`
  - `ModelConfig`
  - `SeatConfig { sharing, opponent_mix }`
  - `EvalConfig { every, deals, opponents }`
  - `CheckpointConfig { every, keep_last, keep_best_by }`
  - `LogConfig { backends }`
  - one `AlgoConfig` subclass per algorithm
- YAML file, then CLI `--set a.b=value` overrides, then validation: unknown keys are errors, and ranges and types are checked.
- The resolved config is saved to the run directory. Its hash goes into `run.json` and the run id.
- Every config field is reachable from the CLI. Nothing is hard-coded inside algorithms.

## 7. Deterministic seeding (`marl/core/seeding.py`)

- One master seed feeds a `numpy.random.SeedSequence`, which `spawn`s independent streams: `torch` (CPU and CUDA), Python `random`, NumPy, one stream per training env, one per policy's exploration, and the opponent pool sampler.
- **Evaluation seeds are separate:** fixed held-out deal range 1,000,000+ (EXPERIMENT_PROTOCOL.md), independent of the training seed, so evaluations of different runs are comparable.
- `set_global_seeds()`, plus an optional `torch.use_deterministic_algorithms(True)`. Checkpoints capture and restore every RNG state, so a resumed run continues the same stream.
- **Determinism guarantee:** bitwise-reproducible on CPU with in-process envs. With CUDA or multiprocess collection, reproducible up to floating-point nondeterminism; this will be documented.

## 8. Checkpoints (`marl/core/checkpoint.py`)

- **Full checkpoint** (`ckpt_<step>.pt`): algorithm `state_dict` (networks, optimizers, counters), trainer counters, RNG states, opponent-pool snapshot ids, resolved config, `OBS_VERSION`, `MAX_ACTIONS` and the git hash.
- Saves are **atomic**: write to a temporary file, then `os.replace`.
- Retention: keep the last K, plus `best.pt` by a configured evaluation metric (for example win rate vs Heuristic).
- **Policy export** (`policy_<id>.pt`): weights plus the model config only, loadable by `PolicyAgent` without the trainer.
- Loading refuses a checkpoint whose `OBS_VERSION` or action space differs from the current code.

## 9. Logging and experiment tracking (`marl/core/logging.py`)

- Run directory `runs/<algo>/<YYYYmmdd-HHMMSS>_<run_name>_s<seed>/`, containing `config.yaml`, `run.json` (git hash and dirty flag, package versions, hardware, config hash), `metrics.jsonl`, `metrics.csv`, `tb/`, `checkpoints/` and `eval/`. `runs/`, `checkpoints/` and `*.pt` are already git-ignored.
- `Logger.log(dict, step)` fans out to the backends. JSONL/CSV are always on. TensorBoard is optional; Weights & Biases is not planned.
- Standard metric names, shared by all algorithms:
  - `train/*`: losses, entropy, KL, clip fraction, explained variance, TD error, ε
  - `rollout/*`: episode return, length, SPS
  - `eval/*`: win rate and CI vs each baseline, score difference

## 10. Training vs evaluation separation (`marl/evaluation/`)

- **Separate env instances and seeds** (held-out range). Policies run `deterministic=True` under `torch.no_grad()`. Nothing evaluation produces reaches a buffer, an optimizer or the opponent pool.
- `Evaluator` reuses the Phase 3 duplicate-format benchmark (`evaluation/benchmark.py`) through `PolicyAgent`, so learned agents and baselines are measured by **the same code**.
- Evaluation runs offline too: `python -m marl.cli.evaluate --checkpoint …` works on any saved policy.

---

## 11. Dependencies

| Package | Why | Note |
|---|---|---|
| `torch` | models, optimizers | RTX 4060 (8 GB) is available. Networks are small and envs CPU-bound, so CPU training is the default and CUDA a config option. |
| `pyyaml` | configs | small |
| `tensorboard` | optional logging backend | can be skipped |

`requirements.txt` needs converting from UTF-16 to UTF-8 at the same time (open item since the audit).

## 12. Phase 4A deliverables (after approval)

1. **`marl/core`** complete (interfaces, types, config, seeding, checkpoint, logging, registry), with unit tests.
2. **`marl/envs`** (preprocessing, runner, seats), with tests:
   - compact round-trip and parity with the env encoder;
   - reward attribution between own turns;
   - only learner seats are recorded;
   - deterministic collection given a seed.
3. **`marl/models`** (encoders, candidate scorer, MaskedCategorical, heads, mixers), with tests:
   - masking never selects an illegal action;
   - entropy over legal actions only;
   - slot-permutation equivariance;
   - QMIX monotonicity.
4. **`marl/buffers`** (rollout + GAE, replay with next mask, team episodes), with tests against hand-computed GAE and targets.
5. **`marl/evaluation`** (`PolicyAgent`, `Evaluator`), with a test that a *random-init* policy plays legal moves in `Simulator`, the env and the benchmark.
6. **`training/trainer.py`** exercised end-to-end with a trivial `RandomPolicyAlgorithm` stub (no learning), which proves the loop, logging, checkpoint/resume and evaluation without implementing any real algorithm.

Then **4B IPPO → 4C MAPPO → 4D DQN → 4E QMIX**, each only adding `marl/algorithms/<name>/` and `configs/<name>.yaml`.

## 13. Decisions requested

| ID | Decision | Recommendation |
|---|---|---|
| R1 | New top-level package name | `marl/` |
| R2 | Single observation encoder built from `Observation`, used by the env and `PolicyAgent` | **Yes**: guarantees identical inputs in training and evaluation |
| R3 | Config format | YAML + typed dataclasses (adds `pyyaml`) |
| R4 | Logging backends | JSONL/CSV + TensorBoard (adds `tensorboard`); no cloud tracking |
| R5 | QMIX turn-based adaptation | WAIT pseudo-action for the inactive partner, team-level transitions |
| R6 | Default parameter sharing | `shared` (one network, all seats, seat-relative inputs) |
| R7 | Device default | CPU, with CUDA selectable in the config |
