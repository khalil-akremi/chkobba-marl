
from functools import lru_cache

from agents.base_agent import BaseAgent
from agents.features import (
    CardWeights, card_value, cards_value, dynamic_weights,
    expected_max_over_random_hand, is_chkobba, is_final_move,
    last_capturer, round_piles, unseen_cards,
)
from agents.observation import Observation
from game.action import Action
from game.card import Card, Rank, Suit
from game.rules import Rules


class HeuristicAgent(BaseAgent):
    """One-ply lookahead: my immediate gain minus the next opponent's
    expected best reply.

        score(a) = own_gain(a) − E[best reply value of the next opponent]

    Each term, and why:

    * **Immediate captures / valuable cards / chkobba** — `own_gain` values
      captured cards with the documented card values (`agents/features.py`)
      plus 1 per chkobba.
    * **Team-aware, round-aware values** — card values come from
      `dynamic_weights` on *team* piles (partners' captures count together):
      categories already secured by either team are worth 0.
    * **Avoid opponent advantages** — the next player is always an opponent.
      Their hand is modelled as a uniformly random subset of the cards I
      cannot see (`unseen_cards`), of the size I know they hold; for every
      card they might hold I compute their best capture on the table I leave
      (including chkobbas), and take the exact expectation of the best one
      (`expected_max_over_random_hand`). The round reward is a point
      *difference*, so an opponent point costs as much as one of mine: the
      penalty weight is exactly 1.
    * **Endgame** — on the final move of a round, the last capturer collects
      the leftover table (`GameEngine._finish_round`): a final capture also
      gains the rest of the table; a final discard hands table + card to the
      last capturer's team (positive if that is my team, negative if not).
      Chkobba is impossible on the final move. The same applies to an
      opponent reply that is the final move.

    Tie-breaks: as GreedyAgent (discard the least valuable card), then the
    seeded RNG.
    """

    def __init__(
        self,
        agent_id: int,
        seed: int | None = None
    ):

        super().__init__(
            agent_id=agent_id,
            name="HeuristicAgent",
            seed=seed
        )

    def select_action(
        self,
        observation: Observation
    ) -> Action:

        self._check_observation(observation)

        context = _Context(observation)

        def score(action: Action):
            return (
                context.own_gain(action) - context.opponent_reply(action),
                0.0 if action.is_capture else -card_value(action.card),
            )

        return self._choose_best(observation, score)


class _Context:
    """Per-decision quantities shared by every candidate action."""

    def __init__(self, obs: Observation):

        self.obs = obs
        self.me = obs.player_id
        self.team = obs.team_id
        self.opponent = (self.me + 1) % 4

        self.final = is_final_move(obs)
        self.piles = round_piles(obs)
        self.weights = dynamic_weights(self.piles)
        self.unseen = unseen_cards(obs)
        self.last_capturer = last_capturer(obs)

        # After my move, does the next opponent play the round's last card?
        self.reply_is_final = (
            obs.remaining_deck == 0
            and sum(obs.hand_sizes) == 2
        )

        size = obs.hand_sizes[self.opponent]

        if size == 0 and obs.remaining_deck > 0:
            # my move ends the deal; everyone receives three new cards
            size = 3

        self.opponent_hand_size = size

    # ------------------------------------------------------------- my move

    def own_gain(self, action: Action) -> float:

        w = self.weights
        table = self.obs.table

        if action.is_capture:

            gain = cards_value([action.card, *action.captured], w)

            if is_chkobba(action, table, self.final):
                gain += w.chkobba

            if self.final:
                leftovers = [c for c in table if c not in action.captured]
                gain += cards_value(leftovers, w)

            return gain

        if self.final and self.last_capturer is not None:
            value = cards_value([*table, action.card], w)
            return value if self.last_capturer % 2 == self.team else -value

        return 0.0

    # ------------------------------------------------- opponent's best reply

    def opponent_reply(self, action: Action) -> float:

        if self.final or self.opponent_hand_size == 0:
            return 0.0

        if action.is_capture:
            new_table = tuple(c for c in self.obs.table if c not in action.captured)
            piles = {t: list(p) for t, p in self.piles.items()}
            piles[self.team] += [action.card, *action.captured]
            weights = dynamic_weights(piles)
            capturer_after = self.me
        else:
            new_table = (*self.obs.table, action.card)
            weights = self.weights
            capturer_after = self.last_capturer

        values = [
            self._reply_value(card, new_table, weights, capturer_after)
            for card in self.unseen
        ]

        return expected_max_over_random_hand(values, self.opponent_hand_size)

    def _reply_value(self, card, table, weights: CardWeights, capturer_after) -> float:
        """Value, for the opponent, of playing `card` on `table`."""

        options = _capture_options(card.value, table)

        if options:

            best = float("-inf")

            for captured in options:

                value = cards_value([card, *captured], weights)

                if self.reply_is_final:
                    value += cards_value(
                        [c for c in table if c not in captured], weights
                    )
                elif len(captured) == len(table):
                    value += weights.chkobba

                best = max(best, value)

            return best

        if self.reply_is_final and capturer_after is not None:
            value = cards_value([*table, card], weights)
            opponent_team = self.opponent % 2
            return value if capturer_after % 2 == opponent_team else -value

        return 0.0


@lru_cache(maxsize=65536)
def _capture_options(value: int, table: tuple) -> tuple:
    """Capture options depend only on the played card's value (a probe card
    of that value stands in for the real one; it is never on the table)."""
    probe = Card(Suit.HEARTS, Rank(value))
    return tuple(Rules.get_capture_options(probe, list(table)))
