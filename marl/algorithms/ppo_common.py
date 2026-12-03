"""PPO building blocks shared by IPPO and MAPPO.

* `ActorCriticPolicy` — candidate-scoring actor + critic, masked acting.
  The actor only ever receives the local observation (base features,
  candidates, mask). The critic receives `critic_features(base, state)`:
      critic_kind="local"  → V(o_i)                  (IPPO)
      critic_kind="global" → V([s_i ; o_i])          (MAPPO, centralised)
  where s_i is the seat-relative global state (`encode_state_relative`).
* `ppo_update` — clipped surrogate objective, value loss (optionally
  clipped, optionally on normalised targets), entropy bonus, minibatch SGD,
  separate gradient-norm clipping for actor and critic, optional KL stop.

    L = −E[min(ρ Â, clip(ρ, 1−ε, 1+ε) Â)] + c_v · L_V − c_e · H[π(·|o)]
    ρ = π_θ(a|o) / π_old(a|o), computed over the *masked* distribution.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from environment.encoding import REL_STATE_DIM
from marl.buffers.rollout import PolicyBatch
from marl.core.config import ModelConfig, PPOConfig
from marl.core.interfaces import Policy, PolicyOutput
from marl.envs.preprocessing import BASE_DIM, to_tensors
from marl.models.distributions import MaskedCategorical
from marl.models.networks import CandidateActor, Critic
from marl.models.value_norm import ValueNorm

CRITIC_KINDS = ("local", "global")


class ActorCriticPolicy(Policy, nn.Module):

    def __init__(self, policy_id: str, model: ModelConfig, critic_kind: str = "local",
                 value_norm: bool = False):
        nn.Module.__init__(self)
        if critic_kind not in CRITIC_KINDS:
            raise ValueError(f"critic_kind must be one of {CRITIC_KINDS}")
        self.policy_id = policy_id
        self.critic_kind = critic_kind
        self.actor = CandidateActor(BASE_DIM, model.hidden, model.layers, model.candidate_hidden)
        critic_dim = BASE_DIM + (REL_STATE_DIM if critic_kind == "global" else 0)
        self.critic = Critic(critic_dim, model.hidden, model.layers)
        # Only created when used, so IPPO checkpoints keep their original keys.
        self.value_norm = ValueNorm() if value_norm else None

    @property
    def needs_global_state(self) -> bool:
        return self.critic_kind == "global"

    # ------------------------------------------------------------------ actor

    def distribution(self, base, cand, mask) -> MaskedCategorical:
        return MaskedCategorical(self.actor(base, cand), mask)

    @torch.no_grad()
    def act(self, base, cand, mask, deterministic: bool = False, generator=None) -> PolicyOutput:
        """Decentralised execution: local observation only (no state argument)."""
        dist = self.distribution(base, cand, mask)
        actions = dist.mode() if deterministic else dist.sample(generator)
        return PolicyOutput(actions, dist.log_prob(actions), None)

    @torch.no_grad()
    def action_values(self, base, cand, mask):
        return "probabilities", self.distribution(base, cand, mask).probs

    # ----------------------------------------------------------------- critic

    def critic_features(self, base: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        if self.critic_kind == "local":
            return base
        if state is None:
            raise ValueError("A centralised critic needs the global state")
        return torch.cat([state, base], dim=-1)

    def value_raw(self, critic_x: torch.Tensor) -> torch.Tensor:
        """Critic output (normalised space when value normalisation is on)."""
        return self.critic(critic_x)

    def value(self, critic_x: torch.Tensor) -> torch.Tensor:
        """Value in return units (what GAE uses)."""
        v = self.critic(critic_x)
        return self.value_norm.denormalize(v) if self.value_norm is not None else v

    # nn.Module already provides state_dict / load_state_dict.
    def state_dict(self, *args, **kwargs):
        return nn.Module.state_dict(self, *args, **kwargs)

    def load_state_dict(self, state, *args, **kwargs):
        return nn.Module.load_state_dict(self, state, *args, **kwargs)


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    var = np.var(returns)
    return float("nan") if var == 0 else float(1 - np.var(returns - values) / var)


def ppo_update(policy: ActorCriticPolicy, optimizer: torch.optim.Optimizer, batch: PolicyBatch,
               cfg: PPOConfig, generator: torch.Generator, device="cpu") -> dict[str, float]:
    n = len(batch)
    # Observations stay compact; each minibatch is expanded to dense tensors
    # on its own (a full 8k-sample batch would be ~170 MB of candidate features).
    states = torch.as_tensor(batch.states, device=device) if batch.states is not None else None
    actions = torch.as_tensor(batch.actions, device=device)
    old_logp = torch.as_tensor(batch.log_probs, device=device)
    old_values = torch.as_tensor(batch.values, device=device)
    advantages = torch.as_tensor(batch.advantages, device=device)
    returns = torch.as_tensor(batch.returns, device=device)

    # Value targets: in normalised space when ValueNorm is used. Statistics
    # are updated with this batch's returns *before* the epochs (as in the
    # MAPPO reference implementation).
    vnorm = policy.value_norm
    if vnorm is not None:
        vnorm.update(returns)
        targets = vnorm.normalize(returns)
        old_v_space = vnorm.normalize(old_values)
    else:
        targets, old_v_space = returns, old_values

    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                             "grad_norm", "critic_grad_norm")}
    mb = min(cfg.minibatch_size, n)
    stopped_early = False

    for _ in range(cfg.update_epochs):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, mb):
            idx = perm[start:start + mb].to(device)
            base, cand, mask = to_tensors(batch.obs.index(idx.cpu().numpy()), device)
            critic_x = policy.critic_features(base, states[idx] if states is not None else None)
            dist = policy.distribution(base, cand, mask)
            logp = dist.log_prob(actions[idx])
            entropy = dist.entropy().mean()
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()

            adv = advantages[idx]
            if cfg.normalize_advantages and len(idx) > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            pg_loss = torch.max(
                -adv * ratio,
                -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()

            values = policy.value_raw(critic_x)
            if cfg.clip_value_loss:
                clipped = old_v_space[idx] + (values - old_v_space[idx]).clamp(-cfg.clip_coef, cfg.clip_coef)
                v_loss = 0.5 * torch.max((values - targets[idx]) ** 2, (clipped - targets[idx]) ** 2).mean()
            else:
                v_loss = 0.5 * ((values - targets[idx]) ** 2).mean()

            loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            # Clip actor and critic separately: a joint clip lets the (larger)
            # critic gradients shrink the actor's step.
            grad_norm = nn.utils.clip_grad_norm_(policy.actor.parameters(), cfg.max_grad_norm)
            critic_grad_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                clip_frac = ((ratio - 1).abs() > cfg.clip_coef).float().mean().item()
            for k, v in (("policy_loss", pg_loss.item()), ("value_loss", v_loss.item()),
                         ("entropy", entropy.item()), ("approx_kl", approx_kl),
                         ("clip_frac", clip_frac), ("grad_norm", float(grad_norm)),
                         ("critic_grad_norm", float(critic_grad_norm))):
                stats[k].append(v)

        if cfg.target_kl is not None and np.mean(stats["approx_kl"][-((n + mb - 1) // mb):]) > cfg.target_kl:
            stopped_early = True
            break

    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["explained_var"] = explained_variance(batch.values, batch.returns)
    out["samples"] = float(n)
    out["kl_early_stop"] = float(stopped_early)
    return out
