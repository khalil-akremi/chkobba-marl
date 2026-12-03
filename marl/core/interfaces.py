"""Common interfaces for MARL algorithms (see docs/RL_ARCHITECTURE.md §4).

* `Policy`    — acting. Batched; sees only local observations (no global
                 state argument exists, so an actor cannot use hidden
                 information by construction).
* `Algorithm` — learning. Owns policies + optimizers; turns collected
                 trajectories into parameter updates.

The training loop (`marl/training/trainer.py`) only talks to these two.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class PolicyOutput:
    actions: torch.Tensor                  # [B] action slot indices (always legal)
    log_probs: torch.Tensor | None = None  # [B] log π(a|o) under the behaviour policy
    values: torch.Tensor | None = None     # [B] value estimates (actor-critic methods)


class Policy(ABC):

    policy_id: str

    @abstractmethod
    def act(self, base: torch.Tensor, cand: torch.Tensor, mask: torch.Tensor,
            deterministic: bool = False) -> PolicyOutput:
        """Choose one legal action per row. `deterministic=True` = argmax."""

    def action_values(self, base: torch.Tensor, cand: torch.Tensor,
                      mask: torch.Tensor) -> tuple[str, torch.Tensor] | None:
        """Inspection only (no exploration, no RNG): ("probabilities", π(·|o))
        or ("q_values", Q(o,·)), each [B, MAX_ACTIONS]. None = not available."""
        return None

    @abstractmethod
    def state_dict(self) -> dict: ...

    @abstractmethod
    def load_state_dict(self, state: dict) -> None: ...


class Algorithm(ABC):

    name: str

    @abstractmethod
    def policies(self) -> dict[str, Policy]:
        """Policy id → policy. The runner routes each seat to one of these."""

    def before_collect(self, progress: float) -> None:
        """Hook run before each rollout (e.g. set the exploration rate)."""

    def prepare(self, trajectories: list) -> dict:
        """Turn finished trajectories into what `update` consumes
        (on-policy: GAE batches; off-policy: insert into replay)."""
        raise NotImplementedError

    @abstractmethod
    def update(self, batches: dict, progress: float) -> dict[str, float]:
        """One learning step from collected data. `progress` ∈ [0, 1] is the
        fraction of the training budget used (for schedules). Returns metrics."""

    @abstractmethod
    def state_dict(self) -> dict: ...

    @abstractmethod
    def load_state_dict(self, state: dict) -> None: ...
