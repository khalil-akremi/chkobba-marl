"""Value-factorisation mixers for one team of `n_agents` partners.

QMIX (Rashid et al., 2018):

    Q_tot(q, s) = w₂(s)ᵀ · ELU( W₁(s)ᵀ q + b₁(s) ) + b₂(s)

with q = (Q_1, …, Q_n) the partners' chosen-action values and s the
centralised (team-perspective) global state. The weights W₁(s) ∈ ℝ^{n×E}
and w₂(s) ∈ ℝ^{E} are produced by hypernetworks and passed through |·|, so
every weight on the path from q to Q_tot is non-negative; with ELU
monotonically increasing this guarantees

    ∂Q_tot / ∂Q_i ≥ 0    for every agent i and every state s.

Consequence (the IGM property): maximising each Q_i separately maximises
Q_tot, so decentralised greedy action selection is consistent with the
centralised value. Biases b₁(s), b₂(s) are unconstrained (b₂ is a small
state-value network); they let Q_tot depend on s beyond the agents' values.

VDN: Q_tot = Σ_i Q_i (a special case; no state input).
"""

from __future__ import annotations

import torch
from torch import nn


class QMixer(nn.Module):

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32, hypernet_hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, hypernet_hidden), nn.ReLU(),
                                      nn.Linear(hypernet_hidden, n_agents * embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, hypernet_hidden), nn.ReLU(),
                                      nn.Linear(hypernet_hidden, embed_dim))
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def weights(self, state: torch.Tensor):
        """Non-negative mixing weights (exposed for tests)."""
        w1 = self.hyper_w1(state).abs().view(-1, self.n_agents, self.embed_dim)
        w2 = self.hyper_w2(state).abs().view(-1, self.embed_dim, 1)
        return w1, w2

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """agent_qs [B, n_agents], state [B, state_dim] → Q_tot [B]."""
        if agent_qs.shape[-1] != self.n_agents:
            raise ValueError(f"expected {self.n_agents} agent values, got {agent_qs.shape[-1]}")
        w1, w2 = self.weights(state)
        b1 = self.hyper_b1(state).view(-1, 1, self.embed_dim)
        hidden = nn.functional.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)   # [B, 1, E]
        b2 = self.hyper_b2(state).view(-1, 1, 1)
        return (torch.bmm(hidden, w2) + b2).view(-1)


class VDNMixer(nn.Module):

    def __init__(self, n_agents: int, *_, **__):
        super().__init__()
        self.n_agents = n_agents

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        return agent_qs.sum(-1)
