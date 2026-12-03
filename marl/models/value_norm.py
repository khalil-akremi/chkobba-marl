"""Running normalisation of value targets ("ValueNorm", Yu et al. 2022, MAPPO).

The critic predicts values in a normalised space; targets are normalised
with running statistics before the regression loss, and predictions are
de-normalised before they enter GAE. This keeps the critic's regression
problem well scaled whatever the reward scale is.

Statistics are exponential moving averages with bias correction
(debiasing term), updated once per PPO update with that update's returns:

    m ← β m + (1−β) mean(x)      s ← β s + (1−β) mean(x²)      d ← β d + (1−β)
    μ = m / d                    σ² = max(s / d − μ², σ²_min)
"""

from __future__ import annotations

import torch
from torch import nn


class ValueNorm(nn.Module):

    def __init__(self, beta: float = 0.995, epsilon: float = 1e-5, min_var: float = 1e-2):
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon
        self.min_var = min_var
        self.register_buffer("running_mean", torch.zeros(()))
        self.register_buffer("running_mean_sq", torch.zeros(()))
        self.register_buffer("debias", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().float()
        self.running_mean.mul_(self.beta).add_((1 - self.beta) * x.mean())
        self.running_mean_sq.mul_(self.beta).add_((1 - self.beta) * (x ** 2).mean())
        self.debias.mul_(self.beta).add_(1 - self.beta)

    def mean_var(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.debias.clamp(min=self.epsilon)
        mean = self.running_mean / d
        var = (self.running_mean_sq / d - mean ** 2).clamp(min=self.min_var)
        return mean, var

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.mean_var()
        return (x - mean) / var.sqrt()

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.mean_var()
        return x * var.sqrt() + mean
