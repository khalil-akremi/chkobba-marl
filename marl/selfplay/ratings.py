"""Ratings.

* Online Elo (used during training): after each learner-vs-entry round,
      E = 1 / (1 + 10^((R_opp − R_learner)/400))
      R_learner += K (S − E),   R_opp −= K (S − E)      S ∈ {1, ½, 0}
  Cheap and order-dependent; only used for monitoring and the "elo"
  sampling strategy.
* Bradley–Terry (used by the tournament): maximum-likelihood strengths
  from a pairwise win matrix (ties count ½), fitted with the MM algorithm
  (Hunter, 2004); reported on the Elo scale (400·log10), anchored so the
  mean rating is 1500. Order-independent, so it is what results tables use.
"""

from __future__ import annotations

import math

import numpy as np


def expected_score(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def elo_update(r_a: float, r_b: float, score_a: float, k: float = 4.0) -> tuple[float, float]:
    delta = k * (score_a - expected_score(r_a, r_b))
    return r_a + delta, r_b - delta


def bradley_terry(wins: np.ndarray, iters: int = 2000, tol: float = 1e-10, prior: float = 0.5) -> np.ndarray:
    """wins[i, j] = (fractional) wins of i over j. Returns Elo-scale ratings.

    `prior` adds that many virtual half-wins in each direction for every
    pair that played, which keeps ratings finite for undefeated players.
    """
    w = np.asarray(wins, dtype=float).copy()
    n = len(w)
    games = w + w.T
    played = games > 0
    w = w + prior * played
    games = w + w.T
    p = np.ones(n)
    total_wins = w.sum(1)
    for _ in range(iters):
        denom = np.array([sum(games[i, j] / (p[i] + p[j]) for j in range(n) if j != i and games[i, j] > 0)
                          for i in range(n)])
        new = np.where(denom > 0, total_wins / np.maximum(denom, 1e-300), p)
        new = new / np.exp(np.mean(np.log(new)))
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return 1500 + 400 * np.log10(p) - np.mean(400 * np.log10(p))
