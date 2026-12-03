"""Small, dependency-free statistics helpers for evaluation reports."""

from __future__ import annotations

from math import sqrt
from statistics import mean, stdev

Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Exact bounds at the extremes (avoids 1e-17 rounding outside [p, p]).
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def mean_interval(values: list[float], z: float = Z_95) -> tuple[float, float, float]:
    """Mean with a normal-approximation 95 % interval: (mean, low, high)."""
    if not values:
        return (float("nan"),) * 3
    m = mean(values)
    if len(values) < 2:
        return (m, m, m)
    half = z * stdev(values) / sqrt(len(values))
    return (m, m - half, m + half)
