"""Observation preprocessing shared by every algorithm.

The env observation (`environment/encoding.py::OBS_LAYOUT`) is a flat
float32 vector: 217 "base" features followed by a 64 × 80 candidate block
(one-hot played card ‖ captured-cards mask for each legal action slot).

Three views:

* flat      — what the env returns (5,337 floats per observation)
* compact   — what buffers store (~1.5 KB): base floats, candidate card ids
              (int16, −1 = empty slot), captured cards as 40-bit masks
              (int64), legal mask (bool)
* tensors   — what networks consume: base [B,217], cand [B,64,80], mask [B,64]

`flat → compact → tensors` reproduces the flat candidate block exactly
(tested in tests/test_marl_preprocessing.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from environment.encoding import (
    CANDIDATE_DIM, MAX_ACTIONS, NUM_CARDS, OBS_DIM, OBS_SLICES,
)

BASE_DIM = OBS_SLICES["candidates"].start
assert OBS_SLICES["candidates"].stop == OBS_DIM, "candidates must be the last block"

_BITS = (np.int64(1) << np.arange(NUM_CARDS, dtype=np.int64))
_BITS_T = torch.tensor(_BITS)


@dataclass
class CompactObs:
    base: np.ndarray          # float32 [N, BASE_DIM]
    cand_card: np.ndarray     # int16   [N, MAX_ACTIONS]  (−1 = no candidate)
    cand_capture: np.ndarray  # int64   [N, MAX_ACTIONS]  bit i = card id i captured
    mask: np.ndarray          # bool    [N, MAX_ACTIONS]

    def __len__(self) -> int:
        return len(self.base)

    def index(self, idx) -> "CompactObs":
        return CompactObs(self.base[idx], self.cand_card[idx], self.cand_capture[idx], self.mask[idx])

    @staticmethod
    def concat(parts: list["CompactObs"]) -> "CompactObs":
        return CompactObs(
            np.concatenate([p.base for p in parts]),
            np.concatenate([p.cand_card for p in parts]),
            np.concatenate([p.cand_capture for p in parts]),
            np.concatenate([p.mask for p in parts]),
        )


def compact(flat: np.ndarray, mask: np.ndarray) -> CompactObs:
    """flat [N, OBS_DIM] (or [OBS_DIM]) + mask [N, 64] → CompactObs."""
    flat = np.atleast_2d(np.asarray(flat, dtype=np.float32))
    mask = np.atleast_2d(np.asarray(mask)).astype(bool)
    n = flat.shape[0]
    cand = flat[:, BASE_DIM:].reshape(n, MAX_ACTIONS, CANDIDATE_DIM)
    card_part = cand[:, :, :NUM_CARDS] > 0.5
    has_card = card_part.any(-1)
    card = np.where(has_card, card_part.argmax(-1), -1).astype(np.int16)
    capture = ((cand[:, :, NUM_CARDS:] > 0.5).astype(np.int64) * _BITS).sum(-1)
    if not np.array_equal(has_card, mask):
        raise ValueError("Candidate slots and action mask disagree")
    return CompactObs(flat[:, :BASE_DIM].copy(), card, capture, mask)


def to_tensors(obs: CompactObs, device: str | torch.device = "cpu"):
    """CompactObs → (base [B,217], cand [B,64,80], mask [B,64]) float/bool tensors."""
    base = torch.as_tensor(obs.base, device=device)
    card = torch.as_tensor(obs.cand_card.astype(np.int64), device=device)
    bits = torch.as_tensor(obs.cand_capture, device=device)
    mask = torch.as_tensor(obs.mask, device=device)

    b = card.shape[0]
    card_onehot = torch.zeros(b, MAX_ACTIONS, NUM_CARDS, device=device)
    valid = card >= 0
    card_onehot[valid] = torch.nn.functional.one_hot(card[valid], NUM_CARDS).float()
    captured = ((bits.unsqueeze(-1) & _BITS_T.to(device)) != 0).float()
    cand = torch.cat([card_onehot, captured], dim=-1)
    return base, cand, mask


def expand_flat(obs: CompactObs) -> np.ndarray:
    """CompactObs → flat [N, OBS_DIM] (inverse of `compact`, for tests/debugging)."""
    base, cand, _ = to_tensors(obs)
    return torch.cat([base, cand.reshape(len(obs), -1)], dim=1).numpy()
