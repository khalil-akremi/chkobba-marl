"""Checkpoint management.

* Full checkpoints (`ckpt_<update>.pt`): algorithm state (networks,
  optimizers, counters), trainer counters, RNG states, resolved config and
  compatibility metadata. Written atomically (temp file + os.replace).
* Keeps the last `keep_last` full checkpoints plus `best.pt`.
* Loading refuses checkpoints whose observation/action layout differs from
  the current code.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from environment.encoding import MAX_ACTIONS, OBS_DIM, OBS_VERSION

FORMAT_VERSION = 1


def compatibility() -> dict:
    return {
        "format": FORMAT_VERSION,
        "obs_version": OBS_VERSION,
        "obs_dim": OBS_DIM,
        "max_actions": MAX_ACTIONS,
    }


def save_atomic(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    meta = payload.get("compat", {})
    expected = compatibility()
    if meta != expected:
        raise ValueError(
            f"Checkpoint {path} is incompatible with this code: {meta} != {expected}"
        )
    return payload


class CheckpointManager:

    def __init__(self, directory: str | Path, keep_last: int = 3):
        self.dir = Path(directory)
        self.keep_last = keep_last
        self.best_score: float | None = None

    def save(self, update: int, state: dict) -> Path:
        path = self.dir / f"ckpt_{update:06d}.pt"
        save_atomic({"compat": compatibility(), "update": update, **state}, path)
        self._prune()
        save_atomic({"compat": compatibility(), "update": update, **state}, self.dir / "last.pt")
        return path

    def save_best(self, update: int, score: float, state: dict) -> bool:
        if self.best_score is not None and score <= self.best_score:
            return False
        self.best_score = score
        save_atomic({"compat": compatibility(), "update": update, "best_score": score, **state},
                    self.dir / "best.pt")
        return True

    def _prune(self) -> None:
        ckpts = sorted(self.dir.glob("ckpt_*.pt"))
        for old in ckpts[:-self.keep_last] if self.keep_last > 0 else []:
            old.unlink()

    def latest(self) -> Path | None:
        ckpts = sorted(self.dir.glob("ckpt_*.pt"))
        return ckpts[-1] if ckpts else None
