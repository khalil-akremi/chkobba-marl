"""Deterministic seeding.

One master seed → `numpy.random.SeedSequence` → independent child seeds for
each consumer (torch, python `random`, numpy, every env, the seat sampler).
Adding a consumer later never changes the seeds of existing ones, because
each consumer is addressed by a fixed name.
"""

from __future__ import annotations

import random
import zlib

import numpy as np
import torch


def derive_seed(master: int, name: str) -> int:
    """Stable 32-bit seed for consumer `name` under `master`."""
    key = zlib.crc32(name.encode())
    seq = np.random.SeedSequence([master, key])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def set_global_seeds(master: int, deterministic_torch: bool = True) -> None:
    random.seed(derive_seed(master, "python"))
    np.random.seed(derive_seed(master, "numpy"))
    torch.manual_seed(derive_seed(master, "torch"))
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
