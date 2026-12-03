"""Experience replay for off-policy learners (DQN).

One transition per *own decision* of an agent (turn-based semi-MDP, as for
PPO, docs/MAPPO.md §1):

    (o_k, a_k, r_k, o_{k+1}, done_k)

with o_{k+1} the agent's observation at its next decision (other agents'
moves happen in between and are part of the environment), r_k everything
credited to the agent in between, and done_k = 1 on the last decision of a
terminated trajectory. A truncated trajectory's last transition is *not*
done: its next observation is the observation at truncation.

Storage is a fixed-capacity ring buffer of compact observations; the
next-state legal mask is stored so Bellman targets can take the max over
legal next actions only. Terminal transitions get a dummy next observation
(all zeros, one legal slot) that is multiplied by (1 − done) and never
affects the target.

Base features are stored as float16 to halve memory (values are counts and
fractions in [0, 1]; worst-case rounding error < 5e-4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.encoding import MAX_ACTIONS
from marl.buffers.rollout import Trajectory
from marl.envs.preprocessing import BASE_DIM, CompactObs


@dataclass
class ReplaySample:
    obs: CompactObs
    actions: np.ndarray       # int64 [B]
    rewards: np.ndarray       # float32 [B]
    next_obs: CompactObs
    dones: np.ndarray         # float32 [B]


class ReplayBuffer:

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.size = 0
        self.added = 0
        c, a = capacity, MAX_ACTIONS
        self._obs = self._alloc(c, a)
        self._next = self._alloc(c, a)
        self.actions = np.zeros(c, np.int64)
        self.rewards = np.zeros(c, np.float32)
        self.dones = np.zeros(c, np.float32)

    @staticmethod
    def _alloc(c, a) -> dict:
        return {
            "base": np.zeros((c, BASE_DIM), np.float16),
            "cand_card": np.full((c, a), -1, np.int8),
            "cand_capture": np.zeros((c, a), np.int64),
            "mask": np.zeros((c, a), bool),
        }

    def __len__(self) -> int:
        return self.size

    def nbytes(self) -> int:
        arrays = [*self._obs.values(), *self._next.values(), self.actions, self.rewards, self.dones]
        return sum(x.nbytes for x in arrays)

    def _write(self, store: dict, i: int, o: CompactObs | None) -> None:
        if o is None:                      # terminal: dummy, one legal slot
            store["base"][i] = 0
            store["cand_card"][i] = -1
            store["cand_card"][i, 0] = 0
            store["cand_capture"][i] = 0
            store["mask"][i] = False
            store["mask"][i, 0] = True
            return
        store["base"][i] = o.base[0]
        store["cand_card"][i] = o.cand_card[0]
        store["cand_capture"][i] = o.cand_capture[0]
        store["mask"][i] = o.mask[0]

    def add(self, obs: CompactObs, action: int, reward: float, next_obs: CompactObs | None, done: bool) -> None:
        if not obs.mask[0, action]:
            raise ValueError("stored action must be legal under its mask")
        if not done and next_obs is None:
            raise ValueError("non-terminal transitions need a next observation")
        i = self.pos
        self._write(self._obs, i, obs)
        self._write(self._next, i, None if done else next_obs)
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1

    def add_trajectory(self, traj: Trajectory) -> int:
        """Insert every own-decision transition of a finished trajectory."""
        if not (traj.terminated or traj.truncated):
            raise ValueError("Only finished trajectories can be stored")
        n = len(traj)
        for k in range(n):
            last = k == n - 1
            if last:
                done = traj.terminated
                nxt = None if done else traj.final_obs
                if not done and nxt is None:
                    continue           # truncated without a final observation: skip
            else:
                done, nxt = False, traj.obs[k + 1]
            self.add(traj.obs[k], traj.actions[k], traj.rewards[k], nxt, done)
        return n

    def _view(self, store: dict, idx) -> CompactObs:
        return CompactObs(store["base"][idx].astype(np.float32), store["cand_card"][idx].astype(np.int16),
                          store["cand_capture"][idx], store["mask"][idx])

    def sample(self, batch_size: int) -> ReplaySample:
        if self.size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return ReplaySample(self._view(self._obs, idx), self.actions[idx], self.rewards[idx],
                            self._view(self._next, idx), self.dones[idx])

    # -- checkpointing (optional: large) --------------------------------------
    def rng_state(self):
        return self.rng.bit_generator.state

    def set_rng_state(self, state) -> None:
        self.rng.bit_generator.state = state
