"""Independent PPO (IPPO).

Each policy learns from its own local observations with its own critic
V(o) — no centralised information. By default each seat has its own policy
(`seats.sharing: independent`); `shared` / `team` are also supported
(still IPPO: the critic stays local).

All other agents, including the partner, are part of the environment from
each policy's point of view; the team-shared, zero-sum reward from the env is
the only coupling.
"""

from __future__ import annotations

from marl.algorithms.ppo_base import PPOAlgorithm


class IPPO(PPOAlgorithm):

    name = "ippo"
    critic_kind = "local"
