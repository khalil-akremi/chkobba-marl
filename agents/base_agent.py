
import random
from abc import ABC, abstractmethod

from game.action import Action
from agents.decision import DecisionInfo
from agents.observation import Observation


class BaseAgent(ABC):
    """Common interface for every Chkobba agent.

    An agent sits in one seat (`agent_id` 0-3, team = seat % 2), receives an
    `Observation` on its turn and returns one of `observation.legal_actions`.

    Randomness: each agent owns `self.rng`, seeded with `seed`.
    `reset(seed)` re-seeds it (use this for reproducible evaluation, e.g. one
    seed per match); `reset()` without a seed keeps the current RNG stream.
    """

    def __init__(
        self,
        agent_id: int,
        name: str = "BaseAgent",
        seed: int | None = None
    ):

        if agent_id not in range(4):
            raise ValueError(
                "Agent ID must be between 0 and 3"
            )

        self.agent_id = agent_id
        self.team_id = agent_id % 2
        self.name = name

        self.seed = seed
        self.rng = random.Random(seed)

    @abstractmethod
    def select_action(
        self,
        observation: Observation
    ) -> Action:

        pass

    def decision_info(
        self,
        observation: Observation
    ) -> DecisionInfo | None:
        """Per-legal-action probabilities or Q-values for inspection, or
        None when the agent has none (the baselines). Must not consume
        `self.rng` or change any state, so calling it never alters play."""

        return None

    def reset(self, seed: int | None = None):

        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)

    def _check_observation(self, observation: Observation):

        if observation.player_id != self.agent_id:
            raise ValueError(
                "Observation belongs to another agent"
            )

        if not observation.legal_actions:
            raise ValueError(
                "No legal actions available"
            )

    def _choose_best(self, observation: Observation, score) -> Action:
        """Legal action with the highest `score(action)`; exact ties are
        broken uniformly at random with the agent's RNG."""

        scored = [
            (score(action), action)
            for action in observation.legal_actions
        ]

        best = max(s for s, _ in scored)

        candidates = [
            a for s, a in scored
            if _close(s, best)
        ]

        return self.rng.choice(candidates)

    def __str__(self) -> str:

        return (
            f"{self.name} "
            f"(Agent {self.agent_id}, "
            f"Team {self.team_id})"
        )


def _close(a, b, tol: float = 1e-9) -> bool:

    if isinstance(a, tuple):
        return all(_close(x, y, tol) for x, y in zip(a, b))

    return abs(a - b) <= tol
