"""Categorical distribution restricted to legal actions.

Illegal logits are replaced by the most negative finite float (not -inf, which
can produce NaN through 0 * -inf in entropy/log-softmax). Probabilities of
illegal actions are therefore exactly 0 after softmax, sampling and argmax
can only return legal actions, and entropy is computed over legal actions only.
"""

from __future__ import annotations

import torch


class MaskedCategorical:

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor):
        mask = mask.bool()
        if not bool(mask.any(-1).all()):
            raise ValueError("Every row needs at least one legal action")
        self.mask = mask
        self.logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        self.log_probs_all = torch.log_softmax(self.logits, dim=-1)
        self.probs = self.log_probs_all.exp() * mask      # exact zeros off-mask

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return torch.multinomial(self.probs, 1, generator=generator).squeeze(-1)

    def mode(self) -> torch.Tensor:
        return self.logits.argmax(dim=-1)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        actions = actions.long()
        legal = self.mask.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        if not bool(legal.all()):
            raise ValueError("log_prob of an illegal action")
        return self.log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    def entropy(self) -> torch.Tensor:
        terms = torch.where(self.mask, self.probs * self.log_probs_all, torch.zeros_like(self.probs))
        return -terms.sum(-1)
