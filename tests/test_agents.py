
import dataclasses
import random

import pytest

from agents.base_agent import BaseAgent
from agents.observation import Observation
from agents.random_agent import RandomAgent
from evaluation.simulator import Simulator
from game.game_engine import GameEngine

from engine_helpers import hide_and_shuffle_unknown_cards


@pytest.fixture
def engine():
    game = GameEngine(seed=42)
    game.start_match()
    return game


def agents(seed=0):
    return [RandomAgent(i, seed=seed * 10 + i) for i in range(4)]


# ------------------------------------------------------------------ Observation

class TestObservation:

    def test_fields_describe_current_player(self, engine):
        obs = Observation.from_engine(engine)
        p = engine.current_player
        assert obs.player_id == p.player_id and obs.team_id == p.team_id
        assert obs.hand == tuple(p.hand)
        assert obs.table == tuple(engine.table)
        assert obs.hand_sizes == (3, 3, 3, 3)
        assert obs.remaining_deck == 24
        assert obs.legal_actions == tuple(engine.get_legal_actions())

    def test_has_no_field_exposing_hidden_information(self):
        names = {f.name for f in dataclasses.fields(Observation)}
        assert not names & {"hands", "deck", "players", "engine", "other_hands"}

    def test_unchanged_when_hidden_cards_are_reshuffled(self):
        for seed in range(20):
            engine = GameEngine(seed=seed)
            engine.start_match()
            rng = random.Random(seed)
            for _ in range(rng.randint(0, 30)):
                engine.step(rng.choice(engine.get_legal_actions()))
            viewer = engine.current_player_id
            other = hide_and_shuffle_unknown_cards(engine, viewer, seed)
            assert Observation.from_engine(engine) == Observation.from_engine(other)

    def test_is_immutable(self, engine):
        obs = Observation.from_engine(engine)
        with pytest.raises(dataclasses.FrozenInstanceError):
            obs.hand = ()

    def test_raises_when_no_turn_is_active(self, engine):
        rng = random.Random(0)
        while not engine.round_over:
            engine.step(rng.choice(engine.get_legal_actions()))
        with pytest.raises(RuntimeError):
            Observation.from_engine(engine)


# ------------------------------------------------------------------ Agents

class TestAgents:

    def test_base_agent_is_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent(0)

    @pytest.mark.parametrize("bad", [-1, 4])
    def test_invalid_agent_id(self, bad):
        with pytest.raises(ValueError):
            RandomAgent(bad)

    def test_team_assignment(self):
        assert [RandomAgent(i).team_id for i in range(4)] == [0, 1, 0, 1]

    def test_random_agent_returns_legal_action(self, engine):
        agent = RandomAgent(0, seed=1)
        for _ in range(50):
            obs = Observation.from_engine(engine)
            agent.agent_id = obs.player_id
            action = agent.select_action(obs)
            assert action in obs.legal_actions
            engine.step(action)
            if engine.round_over:
                break

    def test_random_agent_is_reproducible(self, engine):
        obs = Observation.from_engine(engine)
        picks_a = [RandomAgent(0, seed=5).select_action(obs) for _ in range(3)]
        a, b = RandomAgent(0, seed=5), RandomAgent(0, seed=5)
        assert [a.select_action(obs) for _ in range(10)] == [b.select_action(obs) for _ in range(10)]
        assert len(set(picks_a)) == 1

    def test_random_agent_rejects_other_players_observation(self, engine):
        obs = Observation.from_engine(engine)
        with pytest.raises(ValueError):
            RandomAgent((obs.player_id + 1) % 4).select_action(obs)

    def test_random_agent_rejects_empty_legal_actions(self, engine):
        obs = dataclasses.replace(Observation.from_engine(engine), legal_actions=())
        with pytest.raises(ValueError):
            RandomAgent(obs.player_id).select_action(obs)


# ------------------------------------------------------------------ Simulator

class TestSimulator:

    @pytest.mark.parametrize("lineup", [
        lambda: agents()[:3],
        lambda: agents() + [RandomAgent(0)],
        lambda: [RandomAgent(0), RandomAgent(0), RandomAgent(2), RandomAgent(3)],
    ])
    def test_rejects_invalid_lineups(self, lineup):
        with pytest.raises(ValueError):
            Simulator().play_match(lineup(), seed=0)

    @pytest.mark.parametrize("kwargs", [{"target_score": 0}, {"max_rounds": 0}])
    def test_rejects_invalid_limits(self, kwargs):
        with pytest.raises(ValueError):
            Simulator(**kwargs)

    def test_result_is_consistent(self):
        result = Simulator().play_match(agents(), seed=3)
        w = result.winner
        scores = {0: result.team0_score, 1: result.team1_score}
        assert w in (0, 1) and not result.truncated
        assert scores[w] >= 21 and scores[w] > scores[1 - w]
        assert result.total_moves == 36 * result.rounds
        assert result.seed == 3

    def test_agent_order_in_list_does_not_matter(self):
        a = Simulator().play_match(agents(1), seed=4)
        b = Simulator().play_match(list(reversed(agents(1))), seed=4)
        assert a == b

    def test_is_deterministic(self):
        assert Simulator().play_match(agents(2), seed=5) == Simulator().play_match(agents(2), seed=5)

    def test_truncation(self):
        result = Simulator(target_score=10_000, max_rounds=2).play_match(agents(), seed=1)
        assert result.truncated and result.winner is None
        assert result.rounds == 2 and result.total_moves == 72

    def test_chkobba_totals_match_engine(self):
        sim_result = Simulator(target_score=10_000, max_rounds=3).play_match(agents(3), seed=9)
        engine = GameEngine(seed=9, target_score=10_000)
        engine.start_match()
        lineup = {a.agent_id: a for a in agents(3)}
        totals = [0, 0]
        for _ in range(3):
            while not engine.round_over:
                obs = Observation.from_engine(engine)
                engine.step(lineup[obs.player_id].select_action(obs))
            for t in (0, 1):
                totals[t] += engine.round_scores[t].chkobba
            if engine.round_number < 3:
                engine.start_round()
        assert [sim_result.team0_chkobbas, sim_result.team1_chkobbas] == totals
