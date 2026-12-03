"""Who plays each seat in a training episode.

Parameter sharing is a mapping seat → policy id:
    "independent" → seat s uses policy "seat_s" (four separate networks)
    "team"        → seat s uses policy "team_{s % 2}" (partners share)
    "shared"      → every seat uses policy "main"

Opponents are sampled per episode from `opponent_mix` weights:
    "self"        → all four seats are learner policies (self-play; every
                    seat's data is used)
    baseline name → the learner controls one randomly chosen team, the
                    other team is that baseline (`agents/`), not recorded.
    "label=path"  → the other team is a FROZEN trained policy loaded from a
                    checkpoint (deterministic, never updated), not recorded.
    "pool"        → the other team is an entry drawn from the opponent pool
                    (frozen snapshots of the learner, baselines, external
                    checkpoints; marl/selfplay/pool.py) with the pool's
                    sampling strategy. The entry id is recorded per episode.

Team assignment / seat rotation: in every non-"self" episode the learner's
team is drawn uniformly (seats {0,2} or {1,3}), and the environment draws
the round's first player uniformly, so every policy plays every seat and
turn position.
Partners are always learner policies, so cooperation is learned within a team.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agents import make_agent
from agents.base_agent import BaseAgent


def policy_ids(sharing: str) -> list[str]:
    if sharing == "shared":
        return ["main"]
    if sharing == "team":
        return ["team_0", "team_1"]
    return [f"seat_{s}" for s in range(4)]


def seat_policy_id(sharing: str, seat: int) -> str:
    if sharing == "shared":
        return "main"
    if sharing == "team":
        return f"team_{seat % 2}"
    return f"seat_{seat}"


@dataclass
class EpisodeLineup:
    opponent: str                          # "self", a baseline name, a checkpoint label or a pool entry id
    learner_seats: tuple[int, ...]
    policy_of_seat: dict[int, str]         # learner seats only
    baselines: dict[int, BaseAgent]        # baseline seats only
    from_pool: bool = False


class SeatSampler:

    def __init__(self, sharing: str, opponent_mix: dict[str, float], seed: int,
                 pool=None, opponent_deterministic: bool = False):
        if "pool" in opponent_mix and pool is None:
            raise ValueError("opponent_mix uses 'pool' but no OpponentPool was given")
        self.pool = pool
        self.opponent_deterministic = opponent_deterministic
        self._loaded: dict = {}
        self.sharing = sharing
        self.names = list(opponent_mix)
        weights = np.asarray([opponent_mix[n] for n in self.names], dtype=float)
        self.probs = weights / weights.sum()
        self.rng = np.random.default_rng(seed)
        self._frozen: dict = {}

    def _frozen_factory(self, spec: str):
        if spec not in self._frozen:
            from marl.evaluation.evaluator import opponent_factory
            self._frozen[spec] = opponent_factory(spec)[1]
        return self._frozen[spec]

    def _pool_factory(self, entry):
        if entry.kind == "baseline":
            return lambda seat: make_agent(entry.spec, seat)
        from marl.evaluation.evaluator import checkpoint_factory
        if len(self._loaded) > 64:                      # drop policies of retired entries
            active = {e.path for e in self.pool.active()}
            self._loaded = {k: v for k, v in self._loaded.items() if k in active}
        return checkpoint_factory(entry.path, entry.id, self._loaded, deterministic=self.opponent_deterministic)

    def sample(self) -> EpisodeLineup:
        opponent = self.names[int(self.rng.choice(len(self.names), p=self.probs))]
        from_pool = opponent == "pool"
        factory = None
        if from_pool:
            entry = self.pool.sample(self.rng)
            opponent, factory = entry.id, self._pool_factory(entry)
        if opponent == "self" and not from_pool:
            seats = (0, 1, 2, 3)
            baselines = {}
        else:
            team = int(self.rng.integers(2))
            seats = (team, team + 2)
            baselines = {}
            for s in (1 - team, 3 - team):
                agent_seed = int(self.rng.integers(2**31 - 1))
                if factory is not None:
                    agent = factory(s)
                    agent.reset(seed=agent_seed)
                elif "=" in opponent:
                    agent = self._frozen_factory(opponent)(s)
                    agent.reset(seed=agent_seed)
                else:
                    agent = make_agent(opponent, s, seed=agent_seed)
                baselines[s] = agent
        return EpisodeLineup(
            opponent=opponent,
            learner_seats=seats,
            policy_of_seat={s: seat_policy_id(self.sharing, s) for s in seats},
            baselines=baselines,
            from_pool=from_pool,
        )
