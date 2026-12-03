
from agents.base_agent import BaseAgent
from agents.features import (
    STATIC_WEIGHTS, card_value, cards_value, is_chkobba, is_final_move,
)
from agents.observation import Observation
from game.action import Action


class GreedyAgent(BaseAgent):
    """Maximise the value captured by this move, ignoring what happens next.

    Score of an action (see `agents/features.py` for the card values):

    * capture: value of every card taken (played card + captured cards)
      + 1 for a chkobba (never on the final move of a round, as in the rules);
    * discard: 0.

    Among equal scores, discard the *least valuable* card (keeps valuable
    cards for later captures and hands the opponents as little as possible).
    Remaining exact ties are broken at random with the agent's seeded RNG.
    """

    def __init__(
        self,
        agent_id: int,
        seed: int | None = None
    ):

        super().__init__(
            agent_id=agent_id,
            name="GreedyAgent",
            seed=seed
        )

    def select_action(
        self,
        observation: Observation
    ) -> Action:

        self._check_observation(observation)

        final = is_final_move(observation)

        def score(action: Action):
            return (
                immediate_gain(action, observation.table, final),
                0.0 if action.is_capture else -card_value(action.card),
            )

        return self._choose_best(observation, score)


def immediate_gain(action: Action, table, final_move: bool, weights=STATIC_WEIGHTS) -> float:

    if not action.is_capture:
        return 0.0

    gain = cards_value([action.card, *action.captured], weights)

    if is_chkobba(action, table, final_move):
        gain += weights.chkobba

    return gain
