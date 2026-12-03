"""Tests for the baseline agents (Random, Greedy, Heuristic) and their features."""

import itertools
import random
from math import isclose

import pytest

from agents import AGENT_REGISTRY, GreedyAgent, HeuristicAgent, RandomAgent, make_agent
from agents.features import (
    STATIC_WEIGHTS, card_value, dynamic_weights, expected_max_over_random_hand,
    is_final_move, last_capturer, round_piles, unseen_cards,
)
from agents.heuristic_agent import _Context
from agents.observation import Observation
from environment import env as make_env
from environment.agent_adapter import agent_action, play_env_episode
from evaluation.simulator import Simulator
from game.action import Action
from game.game_engine import GameEngine
from game.rules import Rules

from engine_helpers import ALL_CARDS, C, cards, final_position

AGENT_CLASSES = [RandomAgent, GreedyAgent, HeuristicAgent]


def make_obs(hand, table, player_id=0, history=(), hand_sizes=None,
             remaining_deck=24, match_scores=(0, 0)):
    """Hand-built observation; legal actions come from the real rules."""
    hand, table = tuple(hand), tuple(table)
    if hand_sizes is None:
        hand_sizes = tuple(len(hand) if i == player_id else 3 for i in range(4))
    return Observation(
        player_id=player_id, team_id=player_id % 2,
        hand=hand, table=table, match_scores=match_scores,
        captured_counts=(0, 0, 0, 0), chkobba_counts=(0, 0, 0, 0),
        hand_sizes=hand_sizes, remaining_deck=remaining_deck,
        round_number=1, deal_number=1, move_number=0,
        history=tuple(history),
        legal_actions=tuple(Rules.get_legal_actions(list(hand), list(table))),
    )


def lineup(classes, seed=0):
    return [cls(i, seed=seed * 10 + i) for i, cls in enumerate(classes)]


# =========================================================================
# Shared interface: every agent
# =========================================================================

@pytest.mark.parametrize("cls", AGENT_CLASSES)
class TestCommonInterface:

    def test_only_legal_actions_in_full_matches(self, cls):
        sim = Simulator()          # "raise": any illegal action fails the test
        for seed in range(3):
            result = sim.play_match(lineup([cls] * 4, seed), seed=seed)
            assert not result.truncated

    def test_legal_in_mixed_lineups(self, cls):
        sim = Simulator()
        others = [c for c in AGENT_CLASSES if c is not cls]
        for seed, other in enumerate(others):
            sim.play_match(lineup([cls, other, cls, other], seed), seed=seed)
            sim.play_match(lineup([other, cls, other, cls], seed), seed=seed)

    def test_every_seat(self, cls):
        engine = GameEngine(seed=1)
        for seat in range(4):
            engine.start_match(starting_player_id=seat)
            obs = Observation.from_engine(engine)
            assert cls(seat, seed=0).select_action(obs) in obs.legal_actions

    def test_same_seed_same_match(self, cls):
        a = Simulator().play_match(lineup([cls, RandomAgent] * 2, 3), seed=7)
        b = Simulator().play_match(lineup([cls, RandomAgent] * 2, 3), seed=7)
        assert a == b

    def test_reset_with_seed_reproduces(self, cls):
        agents = lineup([cls] * 4, 1)
        first = Simulator().play_match(agents, seed=5)
        Simulator().play_match(agents, seed=6)            # advance RNG streams
        for agent in agents:
            agent.reset(seed=agent.agent_id + 10)
        again = Simulator().play_match(agents, seed=5)
        assert first == again

    def test_reset_without_seed_keeps_stream(self, cls):
        agent = cls(0, seed=3)
        state = agent.rng.getstate()
        agent.reset()
        assert agent.rng.getstate() == state and agent.seed == 3

    def test_rejects_other_players_observation(self, cls):
        obs = make_obs(cards("7D"), [], player_id=1)
        with pytest.raises(ValueError):
            cls(0).select_action(obs)

    def test_rejects_empty_legal_actions(self, cls):
        obs = make_obs((), cards("3H"), hand_sizes=(0, 3, 3, 3))
        with pytest.raises(ValueError):
            cls(0).select_action(obs)

    def test_single_legal_action(self, cls):
        obs = make_obs(cards("7D"), cards("7H", "2C"))
        assert cls(0, seed=0).select_action(obs) == Action(C("7D"), (C("7H"),))

    @pytest.mark.parametrize("mode", ["round", "match"])
    def test_plays_inside_environment(self, cls, mode):
        env = make_env(episode_mode=mode)
        policies = {f"player_{i}": (cls if i % 2 == 0 else GreedyAgent)(i, seed=i)
                    for i in range(4)}
        totals = play_env_episode(env, policies, seed=11)
        assert env.agents == []
        assert totals["player_0"] == totals["player_2"] == -totals["player_1"]

    def test_environment_episode_is_deterministic(self, cls):
        def run():
            policies = {f"player_{i}": cls(i, seed=i) for i in range(4)}
            return play_env_episode(make_env(), policies, seed=3)
        assert run() == run()


class TestRegistryAndAdapter:

    def test_registry(self):
        assert set(AGENT_REGISTRY) == {"random", "greedy", "heuristic"}
        agent = make_agent("heuristic", 2, seed=4)
        assert isinstance(agent, HeuristicAgent) and agent.agent_id == 2 and agent.seed == 4
        with pytest.raises(ValueError):
            make_agent("minimax", 0)

    def test_adapter_rejects_wrong_seat(self):
        env = make_env()
        env.reset(seed=0)
        seat = int(env.agent_selection[-1])
        with pytest.raises(ValueError):
            agent_action(env, env.agent_selection, GreedyAgent((seat + 1) % 4))

    def test_adapter_returns_valid_index(self):
        env = make_env()
        env.reset(seed=0)
        agent = env.agent_selection
        index = agent_action(env, agent, HeuristicAgent(int(agent[-1]), seed=0))
        assert env.observe(agent)["action_mask"][index] == 1


# =========================================================================
# Features
# =========================================================================

class TestFeatures:

    def test_card_values(self):
        w = STATIC_WEIGHTS
        assert isclose(card_value(C("KS")), 1 / 21)
        assert isclose(card_value(C("5D")), 1 / 21 + 1 / 6)
        assert isclose(card_value(C("7H")), 1 / 21 + 1 / 3)
        assert isclose(card_value(C("6C")), 1 / 21 + (6 / 16) / 3)
        assert isclose(card_value(C("7D")), 1 / 21 + 1 / 6 + 1 / 3 + 1)
        # a sure majority of a category is worth one point
        assert isclose(21 * w.karta, 1) and isclose(6 * w.dinari, 1)
        assert isclose(3 * w.seven, 1)

    def test_public_features_match_engine_state(self):
        for seed in range(10):
            engine = GameEngine(seed=seed)
            engine.start_match()
            rng = random.Random(seed)
            while not engine.round_over:
                obs = Observation.from_engine(engine)
                me = obs.player_id
                piles = round_piles(obs)
                for team in (0, 1):
                    expected = [c for p in engine.players if p.team_id == team for c in p.captured]
                    assert sorted(c.id for c in piles[team]) == sorted(c.id for c in expected)
                hidden = [c for p in engine.players if p.player_id != me for c in p.hand]
                hidden += engine.deck.cards
                assert set(unseen_cards(obs)) == set(hidden)
                assert last_capturer(obs) == engine.last_capture_player_id
                total_left = sum(len(p.hand) for p in engine.players)
                assert is_final_move(obs) == (len(engine.deck) == 0 and total_left == 1)
                engine.step(rng.choice(engine.get_legal_actions()))

    def test_dynamic_weights(self):
        diamonds = [c for c in ALL_CARDS if c.suit.name == "DIAMONDS"]
        assert dynamic_weights({0: [], 1: []}) == STATIC_WEIGHTS
        assert dynamic_weights({0: ALL_CARDS[:21], 1: []}).karta == 0
        assert dynamic_weights({0: [], 1: diamonds[:6]}).dinari == 0
        assert dynamic_weights({0: diamonds[:5], 1: []}).dinari == STATIC_WEIGHTS.dinari
        w = dynamic_weights({0: cards("7H", "7C", "7S"), 1: []})
        assert w.seven == 0 and w.six == 0
        w = dynamic_weights({0: cards("7H", "7C"), 1: cards("7S", "7D")})
        assert w.seven == 0 and isclose(w.six, 1 / 3)
        w = dynamic_weights({0: cards("7H", "7C", "6H", "6C", "6S"), 1: cards("7S", "7D")})
        assert w.six == 0

    @pytest.mark.parametrize("seed", range(20))
    def test_expected_max_matches_bruteforce(self, seed):
        rng = random.Random(seed)
        values = [rng.choice([0, 0, 0.1, 0.5, 1.0, -0.3]) for _ in range(rng.randint(1, 9))]
        h = rng.randint(1, len(values))
        hands = list(itertools.combinations(values, h))
        brute = sum(max(hand) for hand in hands) / len(hands)
        assert isclose(expected_max_over_random_hand(values, h), brute, abs_tol=1e-12)

    def test_expected_max_edge_cases(self):
        assert expected_max_over_random_hand([], 3) == 0
        assert expected_max_over_random_hand([1.0, 2.0], 0) == 0
        assert expected_max_over_random_hand([1.0, 2.0], 5) == 2.0


# =========================================================================
# GreedyAgent
# =========================================================================

class TestGreedy:

    def test_prefers_haya_to_cheap_chkobba(self):
        obs = make_obs(cards("7D", "AC"), cards("7S", "AH", "KC"))
        # 7♦x7♠ = haya + two sevens; A♣xA♥ leaves cards (no chkobba either way)
        assert GreedyAgent(0, seed=0).select_action(obs).card == C("7D")

    def test_prefers_chkobba_to_small_capture(self):
        obs = make_obs(cards("AC", "5D"), cards("AH"))
        # A♣ sweeps the table (+1); 5♦ cannot capture
        assert GreedyAgent(0, seed=0).select_action(obs) == Action(C("AC"), (C("AH"),))

    def test_chooses_most_valuable_capture_option(self):
        obs = make_obs(cards("7H"), cards("7C", "7D", "KS"))
        assert GreedyAgent(0, seed=0).select_action(obs) == Action(C("7H"), (C("7D"),))

    def test_discards_least_valuable_card(self):
        obs = make_obs(cards("7D", "6C", "KS"), [])
        for seed in range(10):
            assert GreedyAgent(0, seed=seed).select_action(obs) == Action(C("KS"))

    def test_equal_options_broken_by_seeded_rng(self):
        obs = make_obs(cards("KS", "QC"), [])
        picks = {GreedyAgent(0, seed=s).select_action(obs) for s in range(30)}
        assert picks == {Action(C("KS")), Action(C("QC"))}
        assert all(GreedyAgent(0, seed=4).select_action(obs) == GreedyAgent(0, seed=4).select_action(obs)
                   for _ in range(5))

    def test_no_chkobba_value_on_final_move(self):
        # Final move: both captures sweep, but chkobba does not count; greedy
        # still picks the more valuable cards (the diamond).
        obs = make_obs(cards("5D"), cards("5H"), hand_sizes=(1, 0, 0, 0), remaining_deck=0)
        assert is_final_move(obs)
        assert GreedyAgent(0).select_action(obs) == Action(C("5D"), (C("5H"),))


# =========================================================================
# HeuristicAgent
# =========================================================================

class TestHeuristic:

    def test_avoids_setting_up_an_opponent_chkobba(self):
        # 2♥ on [3♣] lets any 5 (or a 2/3) sweep; K♠ on [3♣] cannot be swept
        # in one move (3 + 10 > 10). Greedy sees no difference.
        obs = make_obs(cards("2H", "KS"), cards("3C"))
        for seed in range(10):
            assert HeuristicAgent(0, seed=seed).select_action(obs) == Action(C("KS"))
        greedy = {GreedyAgent(0, seed=s).select_action(obs) for s in range(30)}
        assert greedy == {Action(C("2H")), Action(C("KS"))}

    def test_takes_chkobba(self):
        obs = make_obs(cards("5C", "KS"), cards("2H", "3D"))
        assert HeuristicAgent(0, seed=0).select_action(obs) == Action(C("5C"), (C("2H"), C("3D")))

    def test_final_capture_collects_leftovers(self):
        obs = make_obs(cards("5H"), cards("5C", "7D", "KS"), hand_sizes=(1, 0, 0, 0), remaining_deck=0)
        ctx = _Context(obs)
        action = Action(C("5H"), (C("5C"),))
        assert isclose(ctx.own_gain(action), card_value(C("5H")) + card_value(C("5C"))
                       + card_value(C("7D")) + card_value(C("KS")))
        assert ctx.opponent_reply(action) == 0

    @pytest.mark.parametrize("capturer, sign", [(2, 1), (1, -1)])
    def test_final_discard_hands_leftovers_to_last_capturer(self, capturer, sign):
        history = [(capturer, Action(C("4H"), (C("4C"),)))]
        obs = make_obs(cards("AS"), cards("KS"), history=history,
                       hand_sizes=(1, 0, 0, 0), remaining_deck=0)
        value = card_value(C("AS")) + card_value(C("KS"))
        assert isclose(_Context(obs).own_gain(Action(C("AS"))), sign * value)

    def test_opponent_reply_counts_known_hand_size(self):
        obs = make_obs(cards("2H", "KS"), cards("3C"), hand_sizes=(2, 0, 3, 3), remaining_deck=0)
        assert _Context(obs).opponent_reply(Action(C("2H"))) == 0  # opponent has no cards

    def test_new_deal_gives_opponent_three_cards(self):
        obs = make_obs(cards("KS"), cards("3C"), hand_sizes=(1, 0, 0, 0), remaining_deck=12)
        ctx = _Context(obs)
        assert ctx.opponent_hand_size == 3 and ctx.opponent_reply(Action(C("KS"))) > 0

    def test_ignores_decided_category(self):
        # Team 0 already holds 6 diamonds → more diamonds are worth only a card.
        history = [(0, Action(C("6D"), (C("AD"), C("5D")))), (2, Action(C("QD"), (C("2D"), C("6H")))),
                   (0, Action(C("4D"), (C("4H"),)))]
        obs = make_obs(cards("3D", "6S"), cards("3H", "6C", "KC", "QC"), history=history,
                       hand_sizes=(2, 2, 2, 3))
        ctx = _Context(obs)
        assert ctx.weights.dinari == 0
        assert isclose(ctx.own_gain(Action(C("3D"), (C("3H"),))), 2 / 21)

    def test_reply_on_final_move_includes_leftovers(self):
        # After my move only the next opponent's card remains: if they capture
        # they also collect the leftovers.
        obs = make_obs(cards("KS"), cards("5C", "7D"), hand_sizes=(1, 1, 0, 0), remaining_deck=0)
        ctx = _Context(obs)
        assert ctx.reply_is_final
        table_after = (C("5C"), C("7D"), C("KS"))
        w = ctx.weights
        # a 5 captures 5♣ and, being the last card, also collects 7♦ and K♠
        assert isclose(ctx._reply_value(C("5H"), table_after, w, None),
                       sum(card_value(c) for c in cards("5H", "5C", "7D", "KS")))
        # a card that cannot capture: leftovers go to the last capturer (none yet)
        assert ctx._reply_value(C("AH"), table_after, w, None) == 0
        # ...or to my team if I had captured before → negative for the opponent
        assert ctx._reply_value(C("AH"), table_after, w, 0) < 0
        assert 0 < ctx.opponent_reply(Action(C("KS"))) < card_value(C("7D"))
