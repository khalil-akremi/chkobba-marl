"""Team-level transitions and replay for QMIX (see docs/QMIX.md §3).

Partners never act simultaneously. A *team decision point* is any step at
which one of the team's two agents acts. With agent order fixed by seat
(agent 0 = seat t, agent 1 = seat t + 2 for team t), one team transition is

    (s_k, o⁰_k, o¹_k, active_k, a_k, r_k, s_{k+1}, o⁰_{k+1}, o¹_{k+1}, active_{k+1}, done_k)

* s_k: team-perspective global state (`encode_state_relative(engine, t)`),
  for the mixer only;
* o^j_k: agent j's own observation at that moment — for the acting agent it
  includes its legal candidates and mask; the waiting partner has no
  candidates (its only action is WAIT);
* a_k: the acting agent's action slot; the waiting partner's action is WAIT;
* r_k: team reward produced by env steps in [step_k, step_{k+1}) — taken
  from exact per-step reward events (`RolloutRunner` logs `env.rewards`
  after every live step), so team rewards are never double-counted;
* done_k = 1 on the team's last decision of a terminated episode.

Truncated episodes: the last team transition has no next decision point and
is dropped (truncation only exists in match mode at `max_rounds`, never
observed in practice).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.encoding import MAX_ACTIONS, REL_STATE_DIM
from marl.buffers.rollout import Trajectory
from marl.envs.preprocessing import BASE_DIM, CompactObs


@dataclass
class TeamDecision:
    step: int
    active: int                       # 0 or 1 (agent index within the team)
    obs: tuple[CompactObs, CompactObs]
    action: int
    state: np.ndarray


@dataclass
class TeamTransition:
    state: np.ndarray
    obs: tuple[CompactObs, CompactObs]
    active: int
    action: int
    reward: float
    next_state: np.ndarray | None
    next_obs: tuple[CompactObs, CompactObs] | None
    next_active: int
    done: bool


def team_transitions(partners: list[Trajectory]) -> list[TeamTransition]:
    """Merge the two partners' own-decision trajectories of one episode."""
    if len(partners) != 2:
        raise ValueError("QMIX needs both partners of a team to be learner-controlled")
    a, b = sorted(partners, key=lambda t: t.seat)
    if a.seat % 2 != b.seat % 2 or a.episode != b.episode:
        raise ValueError("trajectories are not partners of the same episode")
    for t in (a, b):
        if not (len(t.team_states) == len(t.partner_obs) == len(t.steps) == len(t)):
            raise ValueError("trajectory lacks team views (policy.needs_team_view not set?)")

    decisions = []
    for j, traj in enumerate((a, b)):
        for k in range(len(traj)):
            own, partner = traj.obs[k], traj.partner_obs[k]
            obs = (own, partner) if j == 0 else (partner, own)
            decisions.append(TeamDecision(traj.steps[k], j, obs, traj.actions[k], traj.team_states[k]))
    decisions.sort(key=lambda d: d.step)

    events = a.team_reward_events
    if not np.isclose(sum(r for _, r in events), sum(a.rewards), atol=1e-6):
        raise ValueError("team reward events disagree with the agent's own rewards")

    out = []
    for i, d in enumerate(decisions):
        last = i == len(decisions) - 1
        upper = float("inf") if last else decisions[i + 1].step
        reward = float(sum(r for s, r in events if d.step <= s < upper))
        if last:
            if not a.terminated:
                continue            # truncated: no next team decision point
            out.append(TeamTransition(d.state, d.obs, d.active, d.action, reward, None, None, 0, True))
        else:
            n = decisions[i + 1]
            out.append(TeamTransition(d.state, d.obs, d.active, d.action, reward, n.state, n.obs, n.active, False))
    return out


def group_team_episodes(trajectories: list[Trajectory]) -> dict[tuple[int, int], list[Trajectory]]:
    groups: dict = {}
    for t in trajectories:
        groups.setdefault((t.episode, t.seat % 2), []).append(t)
    return groups


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

def _alloc_obs(c: int) -> dict:
    return {
        "base": np.zeros((c, BASE_DIM), np.float16),
        "cand_card": np.full((c, MAX_ACTIONS), -1, np.int8),
        "cand_capture": np.zeros((c, MAX_ACTIONS), np.int64),
        "mask": np.zeros((c, MAX_ACTIONS), bool),
    }


@dataclass
class TeamSample:
    state: np.ndarray
    obs: tuple[CompactObs, CompactObs]
    active: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_state: np.ndarray
    next_obs: tuple[CompactObs, CompactObs]
    next_active: np.ndarray
    dones: np.ndarray


class TeamReplayBuffer:
    """Ring buffer of team transitions (~6 KB each; float16 base/state)."""

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.pos = self.size = self.added = 0
        c = capacity
        self.state = np.zeros((c, REL_STATE_DIM), np.float16)
        self.next_state = np.zeros((c, REL_STATE_DIM), np.float16)
        self.obs = [_alloc_obs(c), _alloc_obs(c)]
        self.next_obs = [_alloc_obs(c), _alloc_obs(c)]
        self.active = np.zeros(c, np.int8)
        self.next_active = np.zeros(c, np.int8)
        self.actions = np.zeros(c, np.int64)
        self.rewards = np.zeros(c, np.float32)
        self.dones = np.zeros(c, np.float32)

    def __len__(self) -> int:
        return self.size

    def nbytes(self) -> int:
        arrays = [self.state, self.next_state, self.active, self.next_active, self.actions,
                  self.rewards, self.dones]
        arrays += [x for store in (*self.obs, *self.next_obs) for x in store.values()]
        return sum(a.nbytes for a in arrays)

    @staticmethod
    def _write(store: dict, i: int, o: CompactObs | None, dummy_legal: bool) -> None:
        if o is None:
            store["base"][i] = 0
            store["cand_card"][i] = -1
            store["cand_capture"][i] = 0
            store["mask"][i] = False
            if dummy_legal:
                store["cand_card"][i, 0] = 0
                store["mask"][i, 0] = True
            return
        store["base"][i] = o.base[0]
        store["cand_card"][i] = o.cand_card[0]
        store["cand_capture"][i] = o.cand_capture[0]
        store["mask"][i] = o.mask[0]

    def add(self, t: TeamTransition) -> None:
        if not t.obs[t.active].mask[0, t.action]:
            raise ValueError("the acting agent's action must be legal under its mask")
        if t.obs[1 - t.active].mask[0].any():
            raise ValueError("the waiting partner must have no legal moves")
        i = self.pos
        self.state[i] = t.state
        for j in (0, 1):
            self._write(self.obs[j], i, t.obs[j], dummy_legal=False)
        self.active[i] = t.active
        self.actions[i] = t.action
        self.rewards[i] = t.reward
        self.dones[i] = float(t.done)
        if t.done:
            self.next_state[i] = 0
            self.next_active[i] = 0
            self._write(self.next_obs[0], i, None, dummy_legal=True)    # safe masked max
            self._write(self.next_obs[1], i, None, dummy_legal=False)
        else:
            self.next_state[i] = t.next_state
            self.next_active[i] = t.next_active
            for j in (0, 1):
                self._write(self.next_obs[j], i, t.next_obs[j], dummy_legal=False)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1

    @staticmethod
    def _view(store: dict, idx) -> CompactObs:
        return CompactObs(store["base"][idx].astype(np.float32), store["cand_card"][idx].astype(np.int16),
                          store["cand_capture"][idx], store["mask"][idx])

    def sample(self, batch_size: int) -> TeamSample:
        if self.size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return TeamSample(
            self.state[idx].astype(np.float32),
            (self._view(self.obs[0], idx), self._view(self.obs[1], idx)),
            self.active[idx].astype(np.int64), self.actions[idx], self.rewards[idx],
            self.next_state[idx].astype(np.float32),
            (self._view(self.next_obs[0], idx), self._view(self.next_obs[1], idx)),
            self.next_active[idx].astype(np.int64), self.dones[idx],
        )
