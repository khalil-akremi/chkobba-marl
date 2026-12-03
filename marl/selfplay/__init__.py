"""Controlled self-play: versioned snapshots, opponent pool, matchmaking,
per-version tracking and tournaments. See docs/SELFPLAY.md."""

from marl.selfplay.pool import OpponentPool, PoolEntry
from marl.selfplay.strategies import STRATEGIES, sampling_weights

__all__ = ["OpponentPool", "PoolEntry", "STRATEGIES", "sampling_weights"]
