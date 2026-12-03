"""Actor (candidate scoring) and critic networks.

Actor: the meaning of action slot k changes every state (it is the k-th
legal action in canonical order), so the actor does not have one output
unit per slot. It embeds the state (base features) and each candidate
(played card + captured cards), and scores each pair:

    logit_k = MLP([h(state) ; g(candidate_k)])

The same candidate therefore gets the same score whatever slot it is in
(permutation-equivariant over slots). Illegal slots are masked by
`MaskedCategorical`.

Critic (IPPO): V(local observation) from the base features only.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from environment.encoding import CANDIDATE_DIM


def mlp(in_dim: int, hidden: int, layers: int) -> nn.Sequential:
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    return nn.Sequential(*mods)


def orthogonal_init(module: nn.Module, gain: float = np.sqrt(2)) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain)
            nn.init.zeros_(m.bias)


class CandidateActor(nn.Module):
    """Pointer-style scorer:

        logit_k = ⟨Q h(state), g(candidate_k)⟩ / √C  +  b(g(candidate_k))

    Why a dot product: adding the same amount to every logit does not change
    a softmax, so what matters is how the *state* changes the *ranking* of
    candidates. In the bilinear term the gradient reaching the state
    embedding is Σ_k (1[a=k] − π_k) g_k, which does not cancel. (A first
    version scored MLP([h ; g_k]) and its state-path gradients nearly
    cancelled, so the policy did not move during training; see docs/IPPO.md.)
    """

    def __init__(self, base_dim: int, hidden: int = 256, layers: int = 2, candidate_hidden: int = 128):
        super().__init__()
        self.state = mlp(base_dim, hidden, layers)
        self.candidate = nn.Sequential(
            nn.Linear(CANDIDATE_DIM, candidate_hidden), nn.Tanh(),
            nn.Linear(candidate_hidden, candidate_hidden), nn.Tanh(),
        )
        self.query = nn.Linear(hidden, candidate_hidden)
        self.bias = nn.Linear(candidate_hidden, 1)
        self.scale = candidate_hidden ** -0.5
        orthogonal_init(self)
        nn.init.orthogonal_(self.query.weight, 0.1)      # small initial logits: near-uniform policy
        nn.init.orthogonal_(self.bias.weight, 0.01)

    def forward(self, base: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        q = self.query(self.state(base))                       # [B, C]
        g = self.candidate(cand)                               # [B, A, C]
        dot = torch.einsum("bc,bac->ba", q, g) * self.scale    # [B, A]
        return dot + self.bias(g).squeeze(-1)                  # raw logits


class Critic(nn.Module):

    def __init__(self, in_dim: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.body = mlp(in_dim, hidden, layers)
        self.head = nn.Linear(hidden, 1)
        orthogonal_init(self.body)
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)


class CandidateQNetwork(nn.Module):
    """State-conditioned action values for a variable legal action set.

        Q(o, c_k) = V(h) + ⟨P h, g(c_k)⟩ / √C + b(g(c_k))

    Action slot k has no fixed meaning (it is the k-th legal action in
    canonical order), so a Q-head with one output per slot would have to
    relearn what each unit means in every state. Here a move is described by
    its content c_k (played card one-hot ‖ captured-cards mask), so the same
    move gets the same value whichever slot it occupies (permutation-
    equivariant, tested), and values generalise across states through the
    shared candidate embedding g.

    Unlike the PPO actor, a state-only term V(h) is needed: softmax ignores
    it, but Q-values must carry the state's value for Bellman targets.
    """

    def __init__(self, base_dim: int, hidden: int = 256, layers: int = 2, candidate_hidden: int = 128):
        super().__init__()
        self.state = mlp(base_dim, hidden, layers)
        self.candidate = nn.Sequential(
            nn.Linear(CANDIDATE_DIM, candidate_hidden), nn.Tanh(),
            nn.Linear(candidate_hidden, candidate_hidden), nn.Tanh(),
        )
        self.query = nn.Linear(hidden, candidate_hidden)
        self.bias = nn.Linear(candidate_hidden, 1)
        self.state_value = nn.Linear(hidden, 1)
        self.scale = candidate_hidden ** -0.5
        orthogonal_init(self)
        for head in (self.query, self.bias, self.state_value):
            nn.init.orthogonal_(head.weight, 0.1)

    def forward(self, base: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        h = self.state(base)                                   # [B, H]
        g = self.candidate(cand)                               # [B, A, C]
        q = torch.einsum("bc,bac->ba", self.query(h), g) * self.scale
        return q + self.bias(g).squeeze(-1) + self.state_value(h)   # [B, A] (mask outside)


def masked_max(q: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(max value, argmax) over legal slots only. Every row needs ≥ 1 legal slot."""
    mask = mask.bool()
    if not bool(mask.any(-1).all()):
        raise ValueError("Every row needs at least one legal action")
    masked = q.masked_fill(~mask, torch.finfo(q.dtype).min)
    values, idx = masked.max(dim=-1)
    return values, idx


class AgentQNetwork(CandidateQNetwork):
    """Per-agent utility for QMIX: candidate Q-values for an acting agent,
    plus Q(o, WAIT) for a partner who is not on turn.

    In Chkobba partners never act at the same time. At each team decision
    point one partner chooses a real move and the other can only WAIT (a
    learner-side pseudo-action, never sent to the environment). Q(o, WAIT)
    is a separate head on the same state embedding.
    """

    def __init__(self, base_dim: int, hidden: int = 256, layers: int = 2, candidate_hidden: int = 128):
        super().__init__(base_dim, hidden, layers, candidate_hidden)
        self.wait_head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.wait_head.weight, 0.1)
        nn.init.zeros_(self.wait_head.bias)

    def wait_value(self, base: torch.Tensor) -> torch.Tensor:
        return self.wait_head(self.state(base)).squeeze(-1)
