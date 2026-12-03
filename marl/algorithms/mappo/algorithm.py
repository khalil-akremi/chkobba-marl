"""Multi-Agent PPO (MAPPO) for turn-based Chkobba — see docs/MAPPO.md.

Centralised training, decentralised execution:
  * actors π(a | o_i) use only agent i's local observation (they have no
    input for anything else, so hidden information cannot reach them);
  * the critic V([s_i ; o_i]) sees the seat-relative global state s_i
    (all hands, deck, piles) during training only.

Turn-based handling (shared with IPPO through the runner and buffer):
transitions span from an agent's decision to its own next decision;
rewards arriving in between (from any agent's move) are credited to that
transition; GAE bootstraps from the critic's value at the agent's next
decision state; inactive agents produce no samples.
"""

from __future__ import annotations

from marl.algorithms.ppo_base import PPOAlgorithm


class MAPPO(PPOAlgorithm):

    name = "mappo"
    critic_kind = "global"
