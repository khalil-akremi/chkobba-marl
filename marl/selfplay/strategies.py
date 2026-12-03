"""Opponent sampling strategies over the active pool entries.

Every strategy returns non-negative weights; the pool samples with them.
`p` is the learner's current estimated win probability against each entry
(an exponential moving average of training outcomes, prior 0.5).

uniform    all active entries equally (fictitious-self-play style)
latest     only the most recent snapshot (classic self-play against the
           latest frozen copy)
recency    w ∝ decay^(age), age = versions since the snapshot was taken
pfsp_hard  w ∝ (1 − p)²  — prioritised fictitious self-play, focusing on
           opponents the learner still loses to (AlphaStar, Vinyals 2019)
pfsp_var   w ∝ p (1 − p) — focus on evenly matched opponents
Non-snapshot entries (baselines, external checkpoints) have age 0 for
`recency` and are never "latest" unless the pool holds no snapshot.
"""

from __future__ import annotations

import numpy as np

STRATEGIES = ("uniform", "latest", "recency", "pfsp_hard", "pfsp_var")


def sampling_weights(strategy: str, entries: list, recency_decay: float = 0.8) -> np.ndarray:
    if not entries:
        raise ValueError("the opponent pool is empty")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    n = len(entries)
    if strategy == "uniform":
        w = np.ones(n)
    elif strategy == "latest":
        snaps = [i for i, e in enumerate(entries) if e.kind == "snapshot"]
        w = np.zeros(n)
        if snaps:
            w[max(snaps, key=lambda i: entries[i].version)] = 1.0
        else:
            w[:] = 1.0
    elif strategy == "recency":
        newest = max((e.version for e in entries if e.kind == "snapshot"), default=0)
        ages = np.array([newest - e.version if e.kind == "snapshot" else 0 for e in entries], float)
        w = recency_decay ** ages
    else:
        p = np.array([e.p_win for e in entries])
        w = (1 - p) ** 2 if strategy == "pfsp_hard" else p * (1 - p)
        w = w + 1e-3            # never starve an entry completely
    return w / w.sum()
