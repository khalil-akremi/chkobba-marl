"""Typed training configuration: dataclasses ↔ YAML, with CLI overrides.

Every setting lives in a dataclass field with a default. A YAML file sets a
subset; `--set section.key=value` overrides on top. Unknown keys are errors.
The resolved config is saved with each run and inside every checkpoint.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass
class EnvConfig:
    episode_mode: str = "round"      # "round" | "match" (environment/chkobba_env.py)
    reward_scale: float = 5.0
    target_score: int = 21
    max_rounds: int = 200
    num_envs: int = 16               # parallel env instances in the runner


@dataclass
class ModelConfig:
    hidden: int = 256                # state-encoder width
    layers: int = 2                  # state-encoder depth
    candidate_hidden: int = 128      # per-candidate embedding width


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99              # per own decision
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_value_loss: bool = False
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 1024
    normalize_advantages: bool = True
    target_kl: float | None = None   # early-stop epochs when approx KL exceeds this
    value_norm: bool = False         # running normalisation of value targets (MAPPO default: on)


@dataclass
class DQNConfig:
    learning_rate: float = 2.5e-4
    gamma: float = 0.99              # per own decision
    buffer_size: int = 50_000        # transitions, per policy
    batch_size: int = 256
    learning_starts: int = 5_000     # transitions in a policy's buffer before it learns
    replay_ratio: float = 8.0        # sampled transitions per newly collected transition
    target_update_every: int = 250   # gradient steps between target-network updates
    tau: float = 1.0                 # 1.0 = hard copy; < 1 = Polyak averaging
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fraction: float = 0.4    # fraction of the budget over which ε decays linearly
    max_grad_norm: float = 10.0
    double_dqn: bool = True
    huber_delta: float = 1.0


@dataclass
class QMIXConfig:
    mixer: str = "qmix"              # "qmix" (monotonic hypernetwork mixer) | "vdn" (sum)
    mixer_embed_dim: int = 32
    hypernet_hidden: int = 64
    learning_rate: float = 2.5e-4
    gamma: float = 0.99              # per TEAM decision (18 per round)
    buffer_size: int = 30_000        # team transitions, per team learner (~6 KB each)
    batch_size: int = 128
    learning_starts: int = 3_000
    replay_ratio: float = 8.0
    target_update_every: int = 250
    tau: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fraction: float = 0.4
    max_grad_norm: float = 10.0
    double_q: bool = True
    huber_delta: float = 1.0


@dataclass
class SelfPlayConfig:
    """Opponent pool (used when `seats.opponent_mix` contains "pool")."""
    strategy: str = "latest"         # uniform | latest | recency | pfsp_hard | pfsp_var
    snapshot_every: int = 10         # updates between learner snapshots (v000 is taken at start)
    max_snapshots: int = 20          # active window; older snapshots are retired (kept on disk)
    keep_first: bool = True          # never retire v000 (the initial policy)
    recency_decay: float = 0.8
    baselines: list[str] = field(default_factory=list)          # baselines added as pool entries
    checkpoints: dict[str, str] = field(default_factory=dict)   # label → external checkpoint (cross-play)
    opponent_deterministic: bool = False   # frozen opponents sample (False) or play argmax (True)
    eval_history: int = 3            # historical snapshots evaluated at each evaluation


@dataclass
class SeatConfig:
    # "independent": one policy per seat (seat_0..seat_3);
    # "team": one policy per team, shared by partners (team_0, team_1);
    # "shared": one policy for all seats (seat-relative inputs make this valid).
    sharing: str = "independent"
    # Per-episode opponent sampling weights. "self": all four seats are
    # learner policies; a baseline name: the learner controls one random
    # team, the baseline the other.
    opponent_mix: dict[str, float] = field(default_factory=lambda: {"self": 1.0})


@dataclass
class EvalConfig:
    every_updates: int = 25
    deals: int = 50                  # duplicate format: 2 matches per deal
    opponents: list[str] = field(default_factory=lambda: ["random", "greedy"])
    seed_start: int = 1_000_000      # held-out deal seeds (EXPERIMENT_PROTOCOL.md)
    best_metric: str = "greedy"      # checkpoint "best" = highest win rate vs this


@dataclass
class CheckpointConfig:
    every_updates: int = 25
    keep_last: int = 3


@dataclass
class TrainConfig:
    algo: str = "ippo"
    run_name: str = "ippo"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "cpu"
    torch_threads: int = 4
    total_decisions: int = 1_000_000     # learner decisions collected
    decisions_per_update: int = 8192
    log_every_updates: int = 1
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    qmix: QMIXConfig = field(default_factory=QMIXConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    seats: SeatConfig = field(default_factory=SeatConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def validate(self) -> "TrainConfig":
        errors = []
        if self.env.episode_mode not in ("round", "match"):
            errors.append("env.episode_mode must be 'round' or 'match'")
        if self.algo not in ("ippo", "mappo", "dqn", "qmix"):
            errors.append("algo must be 'ippo', 'mappo', 'dqn' or 'qmix'")
        if self.algo == "qmix":
            if self.seats.sharing not in ("shared", "team"):
                errors.append("qmix factorises a TEAM: seats.sharing must be 'shared' or 'team'")
            if self.qmix.mixer not in ("qmix", "vdn"):
                errors.append("qmix.mixer must be 'qmix' or 'vdn'")
            if not 0 < self.qmix.tau <= 1 or self.qmix.buffer_size <= 0 or self.qmix.batch_size <= 0:
                errors.append("qmix.tau must be in (0, 1]; buffer_size and batch_size positive")
        d = self.dqn
        if d.buffer_size <= 0 or d.batch_size <= 0 or d.target_update_every <= 0 or d.replay_ratio <= 0:
            errors.append("dqn sizes, replay_ratio and target_update_every must be positive")
        if not 0 < d.tau <= 1 or not 0 <= d.gamma <= 1:
            errors.append("dqn.tau must be in (0, 1] and dqn.gamma in [0, 1]")
        if not 0 <= d.epsilon_end <= d.epsilon_start <= 1 or not 0 < d.epsilon_fraction <= 1:
            errors.append("need 0 <= epsilon_end <= epsilon_start <= 1 and 0 < epsilon_fraction <= 1")
        if self.seats.sharing not in ("independent", "team", "shared"):
            errors.append("seats.sharing must be 'independent', 'team' or 'shared'")
        allowed = {"self", "pool", "random", "greedy", "heuristic"}
        from marl.selfplay.strategies import STRATEGIES
        if self.selfplay.strategy not in STRATEGIES:
            errors.append(f"selfplay.strategy must be one of {STRATEGIES}")
        if self.selfplay.snapshot_every <= 0 or self.selfplay.max_snapshots <= 0:
            errors.append("selfplay.snapshot_every and max_snapshots must be positive")
        if set(self.selfplay.baselines) - {"random", "greedy", "heuristic"}:
            errors.append("selfplay.baselines must be baseline names")
        bad_mix = [k for k in self.seats.opponent_mix if k not in allowed and "=" not in k]
        if not self.seats.opponent_mix or bad_mix:
            errors.append(f"seats.opponent_mix keys must be in {sorted(allowed)} or label=checkpoint.pt")
        if any(w < 0 for w in self.seats.opponent_mix.values()) or sum(self.seats.opponent_mix.values()) <= 0:
            errors.append("seats.opponent_mix weights must be >= 0 with a positive sum")
        bad = [o for o in self.eval.opponents if o not in allowed - {"self", "pool"} and "=" not in o]
        if bad:
            errors.append(f"eval.opponents must be baseline names or label=checkpoint.pt, got {bad}")
        for name in ("total_decisions", "decisions_per_update"):
            if getattr(self, name) <= 0:
                errors.append(f"{name} must be positive")
        if self.env.num_envs <= 0 or self.ppo.minibatch_size <= 0 or self.ppo.update_epochs <= 0:
            errors.append("num_envs, minibatch_size and update_epochs must be positive")
        if not 0 <= self.ppo.gamma <= 1 or not 0 <= self.ppo.gae_lambda <= 1:
            errors.append("gamma and gae_lambda must be in [0, 1]")
        if errors:
            raise ValueError("Invalid config:\n  " + "\n  ".join(errors))
        return self


# ---------------------------------------------------------------------------
# dict / YAML conversion
# ---------------------------------------------------------------------------

def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


def from_dict(cls, data: dict | None):
    data = dict(data or {})
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Unknown config key(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if dataclasses.is_dataclass(hints[f.name]):
            value = from_dict(hints[f.name], value)
        kwargs[f.name] = value
    return cls(**kwargs)


def apply_overrides(data: dict, overrides: list[str]) -> dict:
    """Apply `a.b.c=value` strings (value parsed as YAML) to a nested dict."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = data
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return data


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> TrainConfig:
    data = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data = apply_overrides(data, overrides or [])
    return from_dict(TrainConfig, data).validate()


def save_config(cfg: TrainConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)


def config_hash(cfg: TrainConfig) -> str:
    blob = json.dumps(to_dict(cfg), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

