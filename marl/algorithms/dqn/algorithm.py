"""Independent (double) DQN for turn-based Chkobba — see docs/DQN.md.

* One Q-network + target network + replay buffer per policy id
  (`seats.sharing`: independent → one per seat; team / shared also work).
* Q(o, c_k) scores each legal candidate by its content
  (`CandidateQNetwork`), because action slot k means a different move in
  every state.
* Transitions are per own decision (semi-MDP): o_{k+1} is the agent's next
  decision observation; γ applies once per own decision.
* Exploration: ε-greedy where both the greedy choice and the random choice
  are restricted to legal slots.
* Target (double DQN):
      a* = argmax_{a' ∈ legal(o')} Q_θ(o', a')
      y  = r + γ (1 − done) Q_θ⁻(o', a*)
  (vanilla: y = r + γ (1 − done) max_{a' ∈ legal(o')} Q_θ⁻(o', a')).
  Loss: Huber(Q_θ(o, a) − y); gradient-norm clipping; target network
  updated every `target_update_every` gradient steps (hard copy, or Polyak
  averaging with τ < 1).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from marl.buffers.replay import ReplayBuffer, ReplaySample
from marl.core.config import TrainConfig
from marl.core.interfaces import Algorithm, Policy, PolicyOutput
from marl.core.seeding import derive_seed
from marl.envs.preprocessing import BASE_DIM, to_tensors
from marl.envs.seats import policy_ids
from marl.models.networks import CandidateQNetwork, masked_max


def epsilon_at(progress: float, start: float, end: float, fraction: float) -> float:
    """Linear decay from `start` to `end` over the first `fraction` of training."""
    return end + (start - end) * max(0.0, 1.0 - progress / fraction)


class DQNPolicy(Policy, nn.Module):

    has_critic = False             # the runner records no values / log-probs
    needs_global_state = False

    def __init__(self, policy_id: str, model_cfg):
        nn.Module.__init__(self)
        self.policy_id = policy_id
        self.q = CandidateQNetwork(BASE_DIM, model_cfg.hidden, model_cfg.layers, model_cfg.candidate_hidden)
        self.target = copy.deepcopy(self.q)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.epsilon = 0.0

    @torch.no_grad()
    def act(self, base, cand, mask, deterministic: bool = False, generator=None) -> PolicyOutput:
        mask = mask.bool()
        _, greedy = masked_max(self.q(base, cand), mask)
        if deterministic or self.epsilon <= 0:
            return PolicyOutput(greedy)
        explore = torch.rand(len(mask), generator=generator) < self.epsilon
        random_legal = torch.multinomial(mask.float(), 1, generator=generator).squeeze(-1)
        return PolicyOutput(torch.where(explore, random_legal, greedy))

    @torch.no_grad()
    def action_values(self, base, cand, mask):
        return "q_values", self.q(base, cand)

    def state_dict(self, *args, **kwargs):
        return nn.Module.state_dict(self, *args, **kwargs)

    def load_state_dict(self, state, *args, **kwargs):
        return nn.Module.load_state_dict(self, state, *args, **kwargs)


def bellman_targets(online: nn.Module, target: nn.Module, sample: ReplaySample,
                    gamma: float, double: bool, device="cpu") -> torch.Tensor:
    """y = r + γ (1 − done) Q_target(o', a*) with a* restricted to legal(o')."""
    nb, nc, nm = to_tensors(sample.next_obs, device)
    r = torch.as_tensor(sample.rewards, device=device)
    d = torch.as_tensor(sample.dones, device=device)
    with torch.no_grad():
        q_next_target = target(nb, nc)
        if double:
            _, a_star = masked_max(online(nb, nc), nm)
            next_v = q_next_target.gather(1, a_star[:, None]).squeeze(1)
        else:
            next_v, _ = masked_max(q_next_target, nm)
        return r + gamma * (1.0 - d) * next_v


class DQN(Algorithm):

    name = "dqn"

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        d = cfg.dqn
        self._policies = {pid: DQNPolicy(pid, cfg.model).to(self.device) for pid in policy_ids(cfg.seats.sharing)}
        self.optimizers = {pid: torch.optim.Adam(p.q.parameters(), lr=d.learning_rate, eps=1e-5)
                           for pid, p in self._policies.items()}
        self.buffers = {pid: ReplayBuffer(d.buffer_size, derive_seed(cfg.seed, f"dqn/replay/{pid}"))
                        for pid in self._policies}
        self.grad_steps = {pid: 0 for pid in self._policies}
        self.epsilon = d.epsilon_start
        self.updates = 0

    def policies(self):
        return self._policies

    def before_collect(self, progress: float) -> None:
        d = self.cfg.dqn
        self.epsilon = epsilon_at(progress, d.epsilon_start, d.epsilon_end, d.epsilon_fraction)
        for p in self._policies.values():
            p.epsilon = self.epsilon

    def prepare(self, trajectories: list) -> dict:
        new = {pid: 0 for pid in self._policies}
        for traj in trajectories:
            new[traj.policy_id] += self.buffers[traj.policy_id].add_trajectory(traj)
        return new

    def update(self, new_transitions: dict, progress: float) -> dict[str, float]:
        d = self.cfg.dqn
        metrics: dict[str, float] = {"train/epsilon": self.epsilon}
        losses, qs, tds, gns = [], [], [], []
        for pid, n_new in sorted(new_transitions.items()):
            buf = self.buffers[pid]
            metrics[f"train_{pid}/buffer"] = float(len(buf))
            if len(buf) < d.learning_starts or n_new == 0:
                continue
            steps = max(1, math.ceil(n_new * d.replay_ratio / d.batch_size))
            policy, opt = self._policies[pid], self.optimizers[pid]
            for _ in range(steps):
                stats = self._gradient_step(policy, opt, buf.sample(d.batch_size))
                self.grad_steps[pid] += 1
                if self.grad_steps[pid] % d.target_update_every == 0:
                    self._update_target(policy)
                losses.append(stats["loss"]); qs.append(stats["q"]); tds.append(stats["td"]); gns.append(stats["grad_norm"])
            metrics[f"train_{pid}/grad_steps"] = float(self.grad_steps[pid])
        if losses:
            metrics.update({"train/loss": float(np.mean(losses)), "train/q_mean": float(np.mean(qs)),
                            "train/td_abs": float(np.mean(tds)), "train/grad_norm": float(np.mean(gns)),
                            "train/gradient_steps": float(len(losses))})
        self.updates += 1
        return metrics

    def _gradient_step(self, policy: DQNPolicy, opt, sample: ReplaySample) -> dict:
        d = self.cfg.dqn
        y = bellman_targets(policy.q, policy.target, sample, d.gamma, d.double_dqn, self.device)
        base, cand, mask = to_tensors(sample.obs, self.device)
        actions = torch.as_tensor(sample.actions, device=self.device)
        q_all = policy.q(base, cand)
        q = q_all.gather(1, actions[:, None]).squeeze(1)
        loss = nn.functional.huber_loss(q, y, delta=d.huber_delta)
        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(policy.q.parameters(), d.max_grad_norm)
        opt.step()
        return {"loss": loss.item(), "q": q.mean().item(), "td": (q - y).abs().mean().item(), "grad_norm": float(gn)}

    def _update_target(self, policy: DQNPolicy) -> None:
        tau = self.cfg.dqn.tau
        with torch.no_grad():
            for t, s in zip(policy.target.parameters(), policy.q.parameters()):
                t.mul_(1 - tau).add_(tau * s)

    def state_dict(self) -> dict:
        # Replay contents are not checkpointed (≈ 100 MB per policy); a resumed
        # run refills its buffers, so resume is not bit-identical for DQN.
        return {
            "policies": {pid: p.state_dict() for pid, p in self._policies.items()},
            "optimizers": {pid: o.state_dict() for pid, o in self.optimizers.items()},
            "replay_rng": {pid: b.rng_state() for pid, b in self.buffers.items()},
            "grad_steps": dict(self.grad_steps),
            "epsilon": self.epsilon,
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict) -> None:
        for pid, sd in state["policies"].items():
            self._policies[pid].load_state_dict(sd)
        for pid, sd in state.get("optimizers", {}).items():
            self.optimizers[pid].load_state_dict(sd)
        for pid, s in state.get("replay_rng", {}).items():
            self.buffers[pid].set_rng_state(s)
        self.grad_steps.update(state.get("grad_steps", {}))
        self.epsilon = state.get("epsilon", self.epsilon)
        for p in self._policies.values():
            p.epsilon = self.epsilon
        self.updates = state.get("updates", 0)
