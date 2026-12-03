"""QMIX for one Chkobba team of two partners — see docs/QMIX.md.

What is factorised: the team's joint action-value over its TWO partners,

    Q_tot(s_team, a⁰, a¹) = Mixer_ψ( [Q_θ(o⁰, a⁰), Q_θ(o¹, a¹)], s_team )

* Q_θ is one agent network shared by both partners (`AgentQNetwork`;
  seat-relative observations make the partners symmetric). An acting
  partner's utility is the candidate Q-value of its move; the waiting
  partner's is Q_θ(o, WAIT).
* The mixer (monotonic hypernetwork, `marl/models/mixers.py`) sees the
  team-perspective global state during training only. Acting uses only
  Q_θ(o, ·) over legal moves (decentralised execution); by monotonicity the
  per-agent greedy choice maximises Q_tot.
* The opposing team is NOT part of the mixer: Chkobba is zero-sum between
  teams, and a monotonic mixer over all four agents would make maximising
  the opponents' utilities part of the team's objective. Opponents are part
  of the environment (baselines, frozen checkpoints, or self-play) —
  `seats.opponent_mix`.

Learner layout (`seats.sharing`):
    "shared" → one team learner ("main") controls both teams in self-play and
               learns from both teams' transitions (teams are symmetric
               under team-relative inputs);
    "team"   → two separate team learners ("team_0", "team_1").

Target (double Q, per team decision, γ once per team decision):
    a*_j = argmax_{a ∈ legal(o'^j)} Q_θ(o'^j, a)      for the acting agent
    y    = r + γ (1 − done) Mixer_ψ⁻( [Q_θ⁻(o'^j, a*_j) | Q_θ⁻(o'^{1-j}, WAIT)], s' )
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from environment.encoding import REL_STATE_DIM
from marl.algorithms.dqn.algorithm import epsilon_at
from marl.buffers.team_replay import (
    TeamReplayBuffer, TeamSample, group_team_episodes, team_transitions,
)
from marl.core.config import TrainConfig
from marl.core.interfaces import Algorithm, Policy, PolicyOutput
from marl.core.seeding import derive_seed
from marl.envs.preprocessing import BASE_DIM, to_tensors
from marl.envs.seats import policy_ids
from marl.models.mixers import QMixer, VDNMixer
from marl.models.networks import AgentQNetwork, masked_max

N_AGENTS = 2


class QMIXPolicy(Policy, nn.Module):
    """One team learner: shared agent network + mixer (+ target copies)."""

    has_critic = False
    needs_global_state = False
    needs_team_view = True          # runner records partner observation + team state

    def __init__(self, policy_id: str, cfg: TrainConfig):
        nn.Module.__init__(self)
        self.policy_id = policy_id
        m, q = cfg.model, cfg.qmix
        self.agent = AgentQNetwork(BASE_DIM, m.hidden, m.layers, m.candidate_hidden)
        mixer_cls = QMixer if q.mixer == "qmix" else VDNMixer
        self.mixer = mixer_cls(N_AGENTS, REL_STATE_DIM, q.mixer_embed_dim, q.hypernet_hidden)
        self.target_agent = copy.deepcopy(self.agent)
        self.target_mixer = copy.deepcopy(self.mixer)
        for p in [*self.target_agent.parameters(), *self.target_mixer.parameters()]:
            p.requires_grad_(False)
        self.epsilon = 0.0

    @torch.no_grad()
    def act(self, base, cand, mask, deterministic: bool = False, generator=None) -> PolicyOutput:
        """Decentralised execution: Q_θ(o, ·) over legal moves; no state, no mixer."""
        mask = mask.bool()
        _, greedy = masked_max(self.agent(base, cand), mask)
        if deterministic or self.epsilon <= 0:
            return PolicyOutput(greedy)
        explore = torch.rand(len(mask), generator=generator) < self.epsilon
        random_legal = torch.multinomial(mask.float(), 1, generator=generator).squeeze(-1)
        return PolicyOutput(torch.where(explore, random_legal, greedy))

    @torch.no_grad()
    def action_values(self, base, cand, mask):
        """Per-agent utilities Q_i(o_i, ·) — what greedy execution maximises."""
        return "q_values", self.agent(base, cand)

    def learnable_parameters(self):
        return [*self.agent.parameters(), *self.mixer.parameters()]

    def state_dict(self, *args, **kwargs):
        return nn.Module.state_dict(self, *args, **kwargs)

    def load_state_dict(self, state, *args, **kwargs):
        return nn.Module.load_state_dict(self, state, *args, **kwargs)


def _agent_values(net: AgentQNetwork, obs_j, is_active: torch.Tensor, actions=None,
                  select_net: AgentQNetwork | None = None, device="cpu") -> torch.Tensor:
    """Utility of agent j per sample: the chosen (or best legal) candidate
    value where j acts, Q(o, WAIT) where j waits.

    actions given        → Q(o, a) for the stored action
    actions None         → max over legal (double Q: argmax by `select_net`)
    """
    base, cand, mask = to_tensors(obs_j, device)
    q_cand = net(base, cand)
    q_wait = net.wait_value(base)
    if actions is not None:
        idx = actions.clamp(min=0)
        acting_value = q_cand.gather(1, idx[:, None]).squeeze(1)
    else:
        safe = mask.clone()
        safe[~is_active, 0] = True            # waiting rows have no legal moves; value unused
        if select_net is None:
            acting_value, _ = masked_max(q_cand, safe)
        else:
            _, a_star = masked_max(select_net(base, cand), safe)
            acting_value = q_cand.gather(1, a_star[:, None]).squeeze(1)
    return torch.where(is_active, acting_value, q_wait)


def chosen_agent_qs(net: AgentQNetwork, sample: TeamSample, device="cpu") -> torch.Tensor:
    """[B, 2] utilities of the taken joint action (move for the actor, WAIT for the partner)."""
    active = torch.as_tensor(sample.active, device=device)
    actions = torch.as_tensor(sample.actions, device=device)
    cols = []
    for j in (0, 1):
        is_active = active == j
        cols.append(_agent_values(net, sample.obs[j], is_active,
                                  actions=torch.where(is_active, actions, torch.zeros_like(actions)),
                                  device=device))
    return torch.stack(cols, dim=-1)


def team_targets(policy: QMIXPolicy, sample: TeamSample, gamma: float, double: bool, device="cpu") -> torch.Tensor:
    """y = r + γ (1 − done) Q_tot⁻(s', greedy legal joint action)."""
    nxt = torch.as_tensor(sample.next_active, device=device)
    r = torch.as_tensor(sample.rewards, device=device)
    d = torch.as_tensor(sample.dones, device=device)
    s_next = torch.as_tensor(sample.next_state, device=device)
    with torch.no_grad():
        cols = [
            _agent_values(policy.target_agent, sample.next_obs[j], nxt == j,
                          select_net=policy.agent if double else None, device=device)
            for j in (0, 1)
        ]
        q_tot_next = policy.target_mixer(torch.stack(cols, dim=-1), s_next)
        return r + gamma * (1.0 - d) * q_tot_next


class QMIX(Algorithm):

    name = "qmix"

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        q = cfg.qmix
        self._policies = {pid: QMIXPolicy(pid, cfg).to(self.device) for pid in policy_ids(cfg.seats.sharing)}
        self.optimizers = {pid: torch.optim.Adam(p.learnable_parameters(), lr=q.learning_rate, eps=1e-5)
                           for pid, p in self._policies.items()}
        self.buffers = {pid: TeamReplayBuffer(q.buffer_size, derive_seed(cfg.seed, f"qmix/replay/{pid}"))
                        for pid in self._policies}
        self.grad_steps = {pid: 0 for pid in self._policies}
        self.epsilon = q.epsilon_start
        self.updates = 0

    def policies(self):
        return self._policies

    def before_collect(self, progress: float) -> None:
        q = self.cfg.qmix
        self.epsilon = epsilon_at(progress, q.epsilon_start, q.epsilon_end, q.epsilon_fraction)
        for p in self._policies.values():
            p.epsilon = self.epsilon

    def prepare(self, trajectories: list) -> dict:
        new = {pid: 0 for pid in self._policies}
        for (_, _team), partners in sorted(group_team_episodes(trajectories).items()):
            pid = partners[0].policy_id
            for t in team_transitions(partners):
                self.buffers[pid].add(t)
                new[pid] += 1
        return new

    def update(self, new_transitions: dict, progress: float) -> dict[str, float]:
        q = self.cfg.qmix
        metrics: dict[str, float] = {"train/epsilon": self.epsilon}
        losses, qtots, tds, gns = [], [], [], []
        for pid, n_new in sorted(new_transitions.items()):
            buf = self.buffers[pid]
            metrics[f"train_{pid}/buffer"] = float(len(buf))
            if len(buf) < q.learning_starts or n_new == 0:
                continue
            steps = max(1, math.ceil(n_new * q.replay_ratio / q.batch_size))
            policy, opt = self._policies[pid], self.optimizers[pid]
            for _ in range(steps):
                s = self._gradient_step(policy, opt, buf.sample(q.batch_size))
                self.grad_steps[pid] += 1
                if self.grad_steps[pid] % q.target_update_every == 0:
                    self.update_targets(policy)
                losses.append(s["loss"]); qtots.append(s["q_tot"]); tds.append(s["td"]); gns.append(s["grad_norm"])
            metrics[f"train_{pid}/grad_steps"] = float(self.grad_steps[pid])
        if losses:
            metrics.update({"train/loss": float(np.mean(losses)), "train/q_mean": float(np.mean(qtots)),
                            "train/td_abs": float(np.mean(tds)), "train/grad_norm": float(np.mean(gns)),
                            "train/gradient_steps": float(len(losses))})
        self.updates += 1
        return metrics

    def _gradient_step(self, policy: QMIXPolicy, opt, sample: TeamSample) -> dict:
        q = self.cfg.qmix
        y = team_targets(policy, sample, q.gamma, q.double_q, self.device)
        qs = chosen_agent_qs(policy.agent, sample, self.device)
        q_tot = policy.mixer(qs, torch.as_tensor(sample.state, device=self.device))
        loss = nn.functional.huber_loss(q_tot, y, delta=q.huber_delta)
        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(policy.learnable_parameters(), q.max_grad_norm)
        opt.step()
        return {"loss": loss.item(), "q_tot": q_tot.mean().item(),
                "td": (q_tot - y).abs().mean().item(), "grad_norm": float(gn)}

    def update_targets(self, policy: QMIXPolicy) -> None:
        tau = self.cfg.qmix.tau
        with torch.no_grad():
            for tgt, src in ((policy.target_agent, policy.agent), (policy.target_mixer, policy.mixer)):
                for t, s in zip(tgt.parameters(), src.parameters()):
                    t.mul_(1 - tau).add_(tau * s)

    def state_dict(self) -> dict:
        return {
            "policies": {pid: p.state_dict() for pid, p in self._policies.items()},
            "optimizers": {pid: o.state_dict() for pid, o in self.optimizers.items()},
            "replay_rng": {pid: b.rng.bit_generator.state for pid, b in self.buffers.items()},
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
            self.buffers[pid].rng.bit_generator.state = s
        self.grad_steps.update(state.get("grad_steps", {}))
        self.epsilon = state.get("epsilon", self.epsilon)
        for p in self._policies.values():
            p.epsilon = self.epsilon
        self.updates = state.get("updates", 0)
