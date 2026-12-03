
from agents.base_agent import BaseAgent
from agents.observation import Observation
from game.action import Action


class RandomAgent(BaseAgent):
    """Uniformly random legal action."""

    def __init__(
        self,
        agent_id: int,
        seed: int | None = None
    ):

        super().__init__(
            agent_id=agent_id,
            name="RandomAgent",
            seed=seed
        )

    def select_action(
        self,
        observation: Observation
    ) -> Action:

        self._check_observation(observation)

        return self.rng.choice(observation.legal_actions)
