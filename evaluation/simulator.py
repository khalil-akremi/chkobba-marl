
from dataclasses import dataclass

from game.game_engine import GameEngine

from agents.base_agent import BaseAgent
from agents.observation import Observation


CATEGORIES = ("karta", "dinari", "bermila", "haya", "chkobba")

ILLEGAL_ACTION_POLICIES = ("raise", "fallback")


@dataclass
class MatchResult:

    seed: int | None

    winner: int | None

    team0_score: int
    team1_score: int

    rounds: int
    total_moves: int

    team0_chkobbas: int
    team1_chkobbas: int

    truncated: bool = False

    # Added in Phase 3 (all default to "nothing recorded").
    team0_illegal_actions: int = 0
    team1_illegal_actions: int = 0

    # Points per category (karta, dinari, bermila, haya, chkobba) summed
    # over the match's rounds.
    team0_category_points: tuple[int, ...] = (0, 0, 0, 0, 0)
    team1_category_points: tuple[int, ...] = (0, 0, 0, 0, 0)

    # team 0 points − team 1 points, one entry per completed round.
    round_point_diffs: tuple[int, ...] = ()


class Simulator:

    def __init__(
        self,
        target_score: int = 21,
        max_rounds: int = 200,
        illegal_action_policy: str = "raise"
    ):

        if target_score <= 0 or max_rounds <= 0:
            raise ValueError(
                "Limits must be positive"
            )

        if illegal_action_policy not in ILLEGAL_ACTION_POLICIES:
            raise ValueError(
                f"illegal_action_policy must be one of {ILLEGAL_ACTION_POLICIES}"
            )

        self.target_score = target_score
        self.max_rounds = max_rounds

        # "raise": an illegal action stops the match (engine ValueError).
        # "fallback": the illegal action is counted, and the first legal
        # action in a fixed order (card id, then captured ids) is played
        # instead so the match can finish.
        self.illegal_action_policy = illegal_action_policy

    def play_match(
        self,
        agents: list[BaseAgent],
        seed: int | None = None
    ) -> MatchResult:

        if (
            len(agents) != 4
            or sorted(a.agent_id for a in agents)
            != [0, 1, 2, 3]
        ):
            raise ValueError(
                "Exactly four unique agents required"
            )

        agents_by_id = {
            agent.agent_id: agent
            for agent in agents
        }

        engine = GameEngine(
            seed=seed,
            target_score=self.target_score
        )

        for agent in agents:
            agent.reset()

        engine.start_match()

        total_moves = 0

        team_chkobbas = {0: 0, 1: 0}
        illegal = {0: 0, 1: 0}
        categories = {0: [0] * 5, 1: [0] * 5}
        round_diffs = []

        while not engine.match_over:

            while not engine.round_over:

                player_id = engine.current_player_id

                agent = agents_by_id[player_id]

                observation = (
                    Observation.from_engine(engine)
                )

                action = agent.select_action(
                    observation
                )

                if (
                    self.illegal_action_policy == "fallback"
                    and action not in observation.legal_actions
                ):
                    illegal[player_id % 2] += 1
                    action = _fallback_action(observation)

                engine.step(action)

                total_moves += 1

            # Record completed round statistics
            for team_id in range(2):

                score = engine.round_scores[team_id]

                team_chkobbas[team_id] += score.chkobba

                for i, name in enumerate(CATEGORIES):
                    categories[team_id][i] += getattr(score, name)

            round_diffs.append(
                engine.round_scores[0].total
                - engine.round_scores[1].total
            )

            if engine.match_over:
                break

            if engine.round_number >= self.max_rounds:
                break

            engine.start_round()

        return MatchResult(
            seed=seed,
            winner=engine.winner,

            team0_score=engine.match_scores[0],
            team1_score=engine.match_scores[1],

            rounds=engine.round_number,
            total_moves=total_moves,

            team0_chkobbas=team_chkobbas[0],
            team1_chkobbas=team_chkobbas[1],

            truncated=not engine.match_over,

            team0_illegal_actions=illegal[0],
            team1_illegal_actions=illegal[1],

            team0_category_points=tuple(categories[0]),
            team1_category_points=tuple(categories[1]),

            round_point_diffs=tuple(round_diffs)
        )


def _fallback_action(observation: Observation):

    return min(
        observation.legal_actions,
        key=lambda a: (
            a.card.id,
            tuple(sorted(c.id for c in a.captured))
        )
    )
