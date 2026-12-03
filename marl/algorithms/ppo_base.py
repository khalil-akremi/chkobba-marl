"""Shared PPO algorithm skeleton for IPPO and MAPPO.

The two differ only in what the critic sees (`critic_kind`):
    IPPO  → "local":  V(o_i)
    MAPPO → "global": V([s_i ; o_i]), s_i = seat-relative global state
Everything else (masked actors, GAE over each agent's own decisions, PPO
loss, optimisation) is identical, which keeps IPPO-vs-MAPPO comparisons
about the critic and nothing else.
"""

from __future__ import annotations

import torch

from marl.algorithms.ppo_common import ActorCriticPolicy, ppo_update
from marl.buffers.rollout import build_batches
from marl.core.config import TrainConfig
from marl.core.interfaces import Algorithm
from marl.core.seeding import derive_seed
from marl.envs.seats import policy_ids


class PPOAlgorithm(Algorithm):

    name = "ppo"
    critic_kind = "local"

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self._policies = {
            pid: ActorCriticPolicy(pid, cfg.model, critic_kind=self.critic_kind,
                                   value_norm=cfg.ppo.value_norm).to(self.device)
            for pid in policy_ids(cfg.seats.sharing)
        }
        self.optimizers = {
            pid: torch.optim.Adam(p.parameters(), lr=cfg.ppo.learning_rate, eps=1e-5)
            for pid, p in self._policies.items()
        }
        self.generator = torch.Generator().manual_seed(derive_seed(cfg.seed, f"{self.name}/minibatches"))
        self.updates = 0

    def policies(self):
        return self._policies

    def prepare(self, trajectories: list) -> dict:
        return build_batches(trajectories, self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda)

    def update(self, batches: dict, progress: float) -> dict[str, float]:
        lr = self.cfg.ppo.learning_rate * (1.0 - progress if self.cfg.ppo.anneal_lr else 1.0)
        metrics: dict[str, float] = {"train/learning_rate": lr}
        per_policy = {}
        for pid, batch in sorted(batches.items()):
            for group in self.optimizers[pid].param_groups:
                group["lr"] = lr
            self._policies[pid].train()
            per_policy[pid] = ppo_update(self._policies[pid], self.optimizers[pid], batch,
                                         self.cfg.ppo, self.generator, self.device)
            self._policies[pid].eval()
            for k, v in per_policy[pid].items():
                metrics[f"train_{pid}/{k}"] = v
        total = sum(m["samples"] for m in per_policy.values()) or 1.0
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                    "grad_norm", "critic_grad_norm", "explained_var"):
            metrics[f"train/{key}"] = sum(m[key] * m["samples"] for m in per_policy.values()) / total
        self.updates += 1
        return metrics

    def state_dict(self) -> dict:
        return {
            "policies": {pid: p.state_dict() for pid, p in self._policies.items()},
            "optimizers": {pid: o.state_dict() for pid, o in self.optimizers.items()},
            "generator": self.generator.get_state(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict) -> None:
        for pid, sd in state["policies"].items():
            self._policies[pid].load_state_dict(sd)
        for pid, sd in state.get("optimizers", {}).items():
            self.optimizers[pid].load_state_dict(sd)
        if "generator" in state:
            self.generator.set_state(state["generator"])
        self.updates = state.get("updates", 0)
