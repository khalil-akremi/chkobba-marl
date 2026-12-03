"""On-policy storage and Generalised Advantage Estimation.

Data arrives as complete *agent trajectories*: the sequence of one agent's
own decisions in one episode. In this turn-based game a transition spans
from one of the agent's decisions to its next one; its reward is everything
credited to that agent in between (opponents' and partner's moves included).
GAE therefore runs over each agent's own decisions, with γ applied per own
decision.

    δ_t = r_t + γ (1 − done_t) V_{t+1} − V_t
    A_t = δ_t + γ λ (1 − done_t) A_{t+1}
    R_t = A_t + V_t                                    (value target)

A truncated trajectory (match mode, `max_rounds` reached) is not terminal:
its last step bootstraps from `bootstrap_value`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from marl.envs.preprocessing import CompactObs


@dataclass
class Trajectory:
    policy_id: str
    obs: list = field(default_factory=list)        # CompactObs rows (length-1 each)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    states: list = field(default_factory=list)     # global states (centralised critics only)
    terminated: bool = False
    truncated: bool = False
    bootstrap_value: float = 0.0
    final_obs: CompactObs | None = None            # observation at truncation (off-policy bootstrap)
    # Bookkeeping for team-level learners (QMIX):
    seat: int = -1
    episode: int = -1
    steps: list = field(default_factory=list)          # env (live) step index of each decision
    partner_obs: list = field(default_factory=list)    # partner's (waiting) observation at each decision
    team_states: list = field(default_factory=list)    # team-perspective global state at each decision
    team_reward_events: list = field(default_factory=list)  # [(step index, team reward)] in this episode

    def __len__(self) -> int:
        return len(self.actions)


def compute_gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float,
                terminated: bool, bootstrap_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """GAE for one trajectory. Returns (advantages, returns)."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    next_value = 0.0 if terminated else float(bootstrap_value)
    gae = 0.0
    for t in reversed(range(n)):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        next_value = values[t]
    return adv, adv + values.astype(np.float32)


@dataclass
class PolicyBatch:
    obs: CompactObs
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    states: np.ndarray | None = None               # [N, REL_STATE_DIM] for centralised critics

    def __len__(self) -> int:
        return len(self.actions)


def build_batches(trajectories: list[Trajectory], gamma: float, lam: float) -> dict[str, PolicyBatch]:
    """Group finished trajectories by policy and compute GAE for each."""
    grouped: dict[str, list] = {}
    for traj in trajectories:
        if len(traj) == 0:
            continue
        if not (traj.terminated or traj.truncated):
            raise ValueError("Only finished trajectories can be used")
        rewards = np.asarray(traj.rewards, dtype=np.float32)
        values = np.asarray(traj.values, dtype=np.float32)
        adv, ret = compute_gae(rewards, values, gamma, lam, traj.terminated, traj.bootstrap_value)
        grouped.setdefault(traj.policy_id, []).append((traj, adv, ret))

    batches = {}
    for pid, items in grouped.items():
        has_states = all(len(t.states) == len(t) for t, _, _ in items) and len(items[0][0].states) > 0
        batches[pid] = PolicyBatch(
            obs=CompactObs.concat([o for t, _, _ in items for o in t.obs]),
            actions=np.concatenate([np.asarray(t.actions, dtype=np.int64) for t, _, _ in items]),
            log_probs=np.concatenate([np.asarray(t.log_probs, dtype=np.float32) for t, _, _ in items]),
            values=np.concatenate([np.asarray(t.values, dtype=np.float32) for t, _, _ in items]),
            advantages=np.concatenate([a for _, a, _ in items]),
            returns=np.concatenate([r for _, _, r in items]),
            states=np.stack([s for t, _, _ in items for s in t.states]).astype(np.float32)
            if has_states else None,
        )
    return batches
