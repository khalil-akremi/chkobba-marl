"""Phase 2 validation of the Chkobba game engine.

Sections follow the validation priorities:
 1. cards & deck          4. legal actions        7. termination
 2. distribution & hands  5. captures             8. card conservation
 3. turn order & teams    6. chkobba & scoring    9. determinism
plus invalid actions and empty hand/table edge cases.
"""

import copy
import dataclasses
import random

import pytest

from game.action import Action
from game.card import Card, Rank, Suit
from game.deck import Deck
from game.game_engine import GameEngine
from game.rules import Rules

from engine_helpers import (
    ALL_CARDS, C, as_oracle_set, assert_conservation, cards, final_position,
    oracle_legal_actions, play_full_match, reference_round_points, snapshot,
)


@pytest.fixture
def engine():
    game = GameEngine(seed=42)
    game.start_match()
    return game


# =========================================================================
# 1. Card representation and deck initialisation
# =========================================================================

class TestCardsAndDeck:

    def test_rank_values_are_capture_values(self):
        assert [r.value for r in Rank] == list(range(1, 11))
        assert (Rank.QUEEN.value, Rank.JACK.value, Rank.KING.value) == (8, 9, 10)

    def test_card_id_is_a_bijection_onto_0_39(self):
        suits = list(Suit)
        ids = {}
        for card in ALL_CARDS:
            assert 0 <= card.id < 40
            assert suits[card.id // 10] == card.suit
            assert card.id % 10 + 1 == card.value
            ids[card.id] = card
        assert len(ids) == 40

    def test_cards_are_immutable_and_hashable(self):
        card = C("7D")
        with pytest.raises(dataclasses.FrozenInstanceError):
            card.rank = Rank.ACE
        assert len({C("7D"), C("7D"), C("7H")}) == 2
        assert C("7D") == Card(Suit.DIAMONDS, Rank.SEVEN)

    @pytest.mark.parametrize("code, text", [
        ("7D", "7♦"), ("AH", "A♥"), ("QC", "Q♣"), ("JS", "J♠"), ("KD", "K♦"),
    ])
    def test_card_str(self, code, text):
        assert str(C(code)) == text

    def test_new_deck_is_complete_and_ordered(self):
        deck = Deck(seed=0)
        assert deck.cards == ALL_CARDS

    def test_reset_restores_full_deck_after_dealing(self):
        deck = Deck(seed=0)
        deck.shuffle()
        deck.deal(25)
        deck.reset()
        assert sorted(c.id for c in deck.cards) == list(range(40))

    def test_deal_takes_cards_from_the_end(self):
        deck = Deck(seed=3)
        deck.shuffle()
        expected = list(reversed(deck.cards[-3:]))
        assert deck.deal(3) == expected

    def test_deal_zero_and_invalid_counts(self):
        deck = Deck()
        assert deck.deal(0) == []
        assert len(deck) == 40
        with pytest.raises(ValueError):
            deck.deal(-1)
        deck.deal(40)
        with pytest.raises(ValueError):
            deck.deal(1)

    def test_different_seeds_give_different_orders(self):
        a, b = Deck(seed=1), Deck(seed=2)
        a.shuffle()
        b.shuffle()
        assert a.cards != b.cards


# =========================================================================
# 2. Card distribution and player hands
# =========================================================================

class TestDistribution:

    @pytest.mark.parametrize("start", range(4))
    def test_initial_deal_matches_deck_order(self, start):
        engine = GameEngine(seed=11)
        engine.start_match(starting_player_id=start)

        deck = Deck(seed=11)
        deck.reset()
        deck.shuffle()
        assert engine.table == deck.deal(4)
        for offset in range(4):
            assert engine.players[(start + offset) % 4].hand == deck.deal(3)
        assert engine.deck.cards == deck.cards

    def test_initial_zones_are_disjoint_and_complete(self, engine):
        hands = [c for p in engine.players for c in p.hand]
        zones = engine.table + hands + engine.deck.cards
        assert len(engine.table) == 4 and len(hands) == 12 and len(engine.deck) == 24
        assert len(set(zones)) == 40
        assert all(p.captured == [] and p.chkobbas == 0 for p in engine.players)

    def test_hands_refill_exactly_at_deal_boundaries(self, engine):
        rng = random.Random(0)
        for move in range(1, 37):
            engine.step(rng.choice(engine.get_legal_actions()))
            if move in (12, 24):
                assert [len(p.hand) for p in engine.players] == [3, 3, 3, 3]
                assert engine.deal_number == move // 12 + 1
            elif move < 36:
                assert sum(len(p.hand) for p in engine.players) == 12 - move % 12
        assert engine.round_over and engine.deal_number == 3

    def test_deck_size_after_each_deal(self, engine):
        rng = random.Random(1)
        sizes = []
        for _ in range(36):
            engine.step(rng.choice(engine.get_legal_actions()))
            sizes.append(len(engine.deck))
        assert sizes[:11] == [24] * 11
        assert sizes[11:23] == [12] * 12
        assert sizes[23:] == [0] * 13

    def test_current_player_never_has_empty_hand(self):
        for seed in range(20):
            engine = GameEngine(seed=seed)
            engine.start_match()

            def check(e, action, before):
                if not e.round_over:
                    assert e.current_player.has_cards()
                    assert e.get_legal_actions()

            play_full_match(engine, random.Random(seed), on_step=check)

    def test_new_round_deals_fresh_cards(self, engine):
        first_round = snapshot(engine)
        play_full_match_round(engine, random.Random(0))
        engine.start_round()
        assert snapshot(engine)[2:4] != first_round[2:4]
        assert len(engine.table) == 4 and len(engine.deck) == 24
        assert all(len(p.hand) == 3 for p in engine.players)
        assert all(p.captured == [] and p.chkobbas == 0 for p in engine.players)
        assert engine.history == [] and engine.last_capture_player_id is None


def play_full_match_round(engine, rng):
    while not engine.round_over:
        engine.step(rng.choice(engine.get_legal_actions()))


# =========================================================================
# 3. Turn order and team relationships
# =========================================================================

class TestTurnsAndTeams:

    @pytest.mark.parametrize("start", range(4))
    def test_players_move_in_seat_order_for_a_whole_round(self, start):
        engine = GameEngine(seed=5)
        engine.start_match(starting_player_id=start)
        rng = random.Random(5)
        movers = []
        while not engine.round_over:
            movers.append(engine.current_player_id)
            engine.step(rng.choice(engine.get_legal_actions()))
        assert movers == [(start + k) % 4 for k in range(36)]
        assert [pid for pid, _ in engine.history] == movers

    def test_teams_alternate_every_move(self, engine):
        rng = random.Random(2)
        teams = []
        while not engine.round_over:
            teams.append(engine.current_player.team_id)
            engine.step(rng.choice(engine.get_legal_actions()))
        assert all(a != b for a, b in zip(teams, teams[1:]))

    def test_partners_and_opponents(self, engine):
        p = engine.players
        assert p[0].team_id == p[2].team_id == 0
        assert p[1].team_id == p[3].team_id == 1

    @pytest.mark.parametrize("start", range(4))
    def test_round_starter_rotates_each_round(self, start):
        engine = GameEngine(seed=9, target_score=10_000)
        engine.start_match(starting_player_id=start)
        rng = random.Random(9)
        starters = []
        for _ in range(6):
            starters.append(engine.current_player_id)
            play_full_match_round(engine, rng)
            engine.start_round()
        assert starters == [(start + r) % 4 for r in range(6)]

    def test_start_match_rejects_invalid_starting_player(self):
        engine = GameEngine(seed=0)
        for bad in (-1, 4):
            with pytest.raises(ValueError):
                engine.start_match(starting_player_id=bad)

    def test_start_match_without_arguments_is_backward_compatible(self):
        a = GameEngine(seed=21)
        a.start_match()
        b = GameEngine(seed=21)
        b.start_match(seed=None, starting_player_id=0)
        assert snapshot(a) == snapshot(b)
        assert a.current_player_id == 0


# =========================================================================
# 4 & 5. Legal action generation and capture rules
# =========================================================================

class TestLegalActions:

    def test_matches_bruteforce_oracle_on_random_positions(self):
        rng = random.Random(1234)
        for _ in range(3000):
            pool = ALL_CARDS[:]
            rng.shuffle(pool)
            hand = pool[:rng.randint(1, 3)]
            table = pool[3:3 + rng.randint(0, 12)]
            actions = Rules.get_legal_actions(hand, table)
            assert len(actions) == len(set(actions)), "duplicate legal action"
            assert as_oracle_set(actions) == oracle_legal_actions(hand, table)

    def test_matches_oracle_along_real_games(self):
        for seed in range(30):
            engine = GameEngine(seed=seed)
            engine.start_match()
            rng = random.Random(seed)
            while not engine.match_over:
                while not engine.round_over:
                    actions = engine.get_legal_actions()
                    hand, table = engine.current_player.hand, engine.table
                    assert as_oracle_set(actions) == oracle_legal_actions(hand, table)
                    for a in actions:
                        assert a.card in hand
                        assert set(a.captured) <= set(table)
                        assert len(set(a.captured)) == len(a.captured)
                        if a.is_capture:
                            assert sum(c.value for c in a.captured) == a.card.value
                    engine.step(rng.choice(actions))
                if not engine.match_over:
                    engine.start_round()

    def test_empty_hand_has_no_actions(self):
        assert Rules.get_legal_actions([], cards("3H", "4C")) == []

    def test_empty_table_gives_one_discard_per_card(self):
        hand = cards("7D", "KS", "AH")
        assert Rules.get_legal_actions(hand, []) == [Action(c) for c in hand]

    def test_no_capture_possible(self):
        hand = cards("AH", "2C")
        table = cards("KS", "QD", "5C")
        assert Rules.get_legal_actions(hand, table) == [Action(c) for c in hand]

    def test_three_direct_captures(self):
        table = cards("7H", "7C", "7S", "AD")
        actions = Rules.get_legal_actions([C("7D")], table)
        assert as_oracle_set(actions) == {
            (C("7D"), frozenset([C("7H")])),
            (C("7D"), frozenset([C("7C")])),
            (C("7D"), frozenset([C("7S")])),
        }

    def test_direct_capture_blocks_combinations_only_for_that_card(self):
        hand = cards("7D", "5C")
        table = cards("7H", "2S", "3C")
        assert as_oracle_set(Rules.get_legal_actions(hand, table)) == {
            (C("7D"), frozenset([C("7H")])),
            (C("5C"), frozenset(cards("2S", "3C"))),
        }

    def test_capture_mandatory_per_card_but_other_card_may_discard(self):
        hand = cards("7D", "AC")
        table = cards("3H", "4S")
        actions = Rules.get_legal_actions(hand, table)
        assert Action(C("7D")) not in actions
        assert Action(C("AC")) in actions
        assert Action(C("7D"), (C("3H"), C("4S"))) in actions

    def test_king_with_several_combinations(self):
        table = cards("AH", "2C", "3S", "4D", "6H")
        options = {frozenset(o) for o in Rules.get_capture_options(C("KS"), table)}
        assert options == {
            frozenset(cards("4D", "6H")),
            frozenset(cards("AH", "3S", "6H")),
            frozenset(cards("AH", "2C", "3S", "4D")),
        }

    def test_same_value_cards_in_different_combinations(self):
        table = cards("3H", "3C", "4S")
        options = {frozenset(o) for o in Rules.get_capture_options(C("7D"), table)}
        assert options == {frozenset(cards("3H", "4S")), frozenset(cards("3C", "4S"))}

    def test_combination_of_equal_values(self):
        options = Rules.get_capture_options(C("6D"), cards("3H", "3C"))
        assert [frozenset(o) for o in options] == [frozenset(cards("3H", "3C"))]

    def test_capture_options_never_include_single_non_matching_card(self):
        # a 5 cannot "capture" a lone 2 or 3; only exact values or sums of >=2
        assert Rules.get_capture_options(C("5D"), cards("2H")) == []

    def test_no_legal_actions_once_round_is_over(self, engine):
        play_full_match_round(engine, random.Random(0))
        assert engine.get_legal_actions() == []


class TestActionIdentity:
    """Regression tests for audit bug B3 (capture order sensitivity)."""

    def test_capture_order_does_not_matter(self):
        a = Action(C("7D"), (C("3H"), C("4S")))
        b = Action(C("7D"), (C("4S"), C("3H")))
        assert a == b and hash(a) == hash(b)

    def test_duplicated_capture_is_a_different_action(self):
        assert Action(C("7D"), (C("7H"), C("7H"))) != Action(C("7D"), (C("7H"),))

    def test_different_card_or_capture_is_different(self):
        base = Action(C("7D"), (C("7H"),))
        assert base != Action(C("7C"), (C("7H"),))
        assert base != Action(C("7D"), (C("7S"),))
        assert base != Action(C("7D"))
        assert base != "Play 7♦"

    def test_engine_accepts_reordered_capture(self, engine):
        engine.current_player.hand = [C("7D")]
        engine.table = cards("3H", "4S")
        result = engine.step(Action(C("7D"), (C("4S"), C("3H"))))
        assert engine.table == []
        assert result["is_chkobba"]


# =========================================================================
# Invalid actions — every rejection must leave the state untouched
# =========================================================================

class TestInvalidActions:

    @pytest.fixture
    def position(self, engine):
        engine.current_player.hand = cards("7D", "AC", "5H")
        engine.table = cards("7H", "3S", "4C", "2D")
        return engine

    @pytest.mark.parametrize("action", [
        Action(C("KS")),                                 # card not in hand
        Action(C("KS"), (C("3S"), C("4C"), C("2D"))),    # card not in hand
        Action(C("7D")),                                 # must capture
        Action(C("7D"), (C("3S"), C("4C"))),             # combo while direct exists
        Action(C("5H"), (C("3S"),)),                     # wrong sum
        Action(C("5H"), (C("3S"), C("4C"))),             # wrong sum
        Action(C("5H"), (C("2D"), C("3H"))),             # 3H not on table
        Action(C("5H"), (C("2D"), C("2D"), C("3S"))),    # duplicated card
        Action(C("7D"), (C("7H"), C("7H"))),             # duplicated card
        Action(C("5H")),                                 # must capture 2+3
        "not an action",
        None,
    ])
    def test_illegal_action_rejected_without_side_effects(self, position, action):
        before = snapshot(position)
        with pytest.raises(ValueError):
            position.step(action)
        assert snapshot(position) == before

    def test_step_after_round_over(self, engine):
        play_full_match_round(engine, random.Random(0))
        with pytest.raises(RuntimeError):
            engine.step(Action(C("7D")))

    def test_step_after_match_over(self, engine):
        play_full_match(engine, random.Random(0))
        before = snapshot(engine)
        with pytest.raises(RuntimeError):
            engine.step(Action(C("7D")))
        assert snapshot(engine) == before

    def test_start_round_while_round_in_progress(self, engine):
        with pytest.raises(RuntimeError):
            engine.start_round()

    def test_start_round_after_match_over(self, engine):
        play_full_match(engine, random.Random(0))
        with pytest.raises(RuntimeError):
            engine.start_round()

    def test_invalid_target_score(self):
        for bad in (0, -5):
            with pytest.raises(ValueError):
                GameEngine(target_score=bad)

    def test_player_cannot_play_from_empty_hand(self, engine):
        engine.players[1].hand = []
        with pytest.raises(ValueError):
            engine.players[1].play_card(C("7D"))


# =========================================================================
# 6. Chkobba and end-of-round scoring
# =========================================================================

class TestChkobba:

    def test_combination_that_clears_table_is_chkobba(self, engine):
        engine.current_player.hand = [C("7D"), C("AC")]
        engine.table = cards("3H", "4S")
        result = engine.step(Action(C("7D"), (C("3H"), C("4S"))))
        assert result["is_chkobba"] and engine.players[0].chkobbas == 1
        assert set(result["captured_cards"]) == set(cards("7D", "3H", "4S"))

    def test_capture_that_leaves_cards_is_not_chkobba(self, engine):
        engine.current_player.hand = [C("7D")]
        engine.table = cards("7H", "4S")
        result = engine.step(Action(C("7D"), (C("7H"),)))
        assert not result["is_chkobba"] and engine.players[0].chkobbas == 0
        assert engine.table == [C("4S")]

    def test_discard_on_empty_table_is_not_chkobba(self, engine):
        engine.current_player.hand = [C("7D")]
        engine.table = []
        result = engine.step(Action(C("7D")))
        assert not result["is_chkobba"] and engine.table == [C("7D")]
        assert result["captured_cards"] == []

    def test_last_move_combination_sweep_is_not_chkobba(self, engine):
        final_position(engine, [], C("7D"), table=cards("3H", "4S"), last_capturer=0)
        result = engine.step(Action(C("7D"), (C("3H"), C("4S"))))
        assert engine.round_over and not result["is_chkobba"]
        assert engine.players[3].chkobbas == 0
        assert {C("7D"), C("3H"), C("4S")} <= set(engine.players[3].captured)
        assert_conservation(engine)

    def test_chkobbas_from_both_partners_add_up(self, engine):
        final_position(engine, ALL_CARDS[:20], C("AH"), chkobbas=(2, 1, 3, 0))
        engine.step(Action(C("AH")))
        assert engine.round_scores[0].chkobba == 5
        assert engine.round_scores[1].chkobba == 1


class TestRoundScoring:

    def _finish(self, engine, team0, last_card=C("AH"), **kwargs):
        final_position(engine, team0, last_card, **kwargs)
        engine.step(Action(last_card))
        assert engine.round_over
        assert_conservation(engine)
        return engine.round_scores

    def test_full_sweep(self, engine):
        scores = self._finish(engine, ALL_CARDS, last_capturer=0)
        assert (scores[0].karta, scores[0].dinari, scores[0].bermila, scores[0].haya) == (1, 1, 1, 1)
        assert scores[0].total == 4 and scores[1].total == 0

    def test_all_ties_give_nothing_but_haya(self, engine):
        # Each team: 20 cards, 5 diamonds, 2 sevens, 2 sixes. Team 0 has 7♦.
        team0 = cards("AD", "2D", "3D", "4D", "7D", "7H", "6H", "6C")
        others = [c for c in ALL_CARDS
                  if c.suit != Suit.DIAMONDS and c.rank not in (Rank.SIX, Rank.SEVEN)]
        team0 += others[:12]
        assert C("AH") in team0
        scores = self._finish(engine, team0, last_capturer=0)
        assert (scores[0].karta, scores[0].dinari, scores[0].bermila) == (0, 0, 0)
        assert (scores[1].karta, scores[1].dinari, scores[1].bermila) == (0, 0, 0)
        assert scores[0].haya == 1 and scores[1].haya == 0
        assert (scores[0].total, scores[1].total) == (1, 0)

    def test_haya_and_dinari_can_go_to_different_teams(self, engine):
        team0 = [C("7D")] + [c for c in ALL_CARDS if c.suit == Suit.HEARTS]
        scores = self._finish(engine, team0, last_capturer=0)
        assert scores[0].haya == 1 and scores[0].dinari == 0
        assert scores[1].dinari == 1 and scores[1].haya == 0

    def test_bermila_decided_by_sevens_before_sixes(self, engine):
        team0 = cards("7H", "7C", "7S", "AH")             # 3 sevens, 0 sixes
        scores = self._finish(engine, team0, last_capturer=0)
        assert scores[0].bermila == 1 and scores[1].bermila == 0

    def test_bermila_sixes_break_seven_tie(self, engine):
        team0 = cards("7H", "7C", "6H", "6C", "6S", "AH")  # 2-2 sevens, 3-1 sixes
        scores = self._finish(engine, team0, last_capturer=0)
        assert scores[0].bermila == 1 and scores[1].bermila == 0

    def test_bermila_with_no_sevens_on_one_side(self, engine):
        team0 = cards("6H", "6C", "6S", "6D", "AH")        # 0-4 sevens, 4-0 sixes
        scores = self._finish(engine, team0, last_capturer=0)
        assert scores[0].bermila == 0 and scores[1].bermila == 1

    @pytest.mark.parametrize("last_capturer", [1, 2])
    def test_leftovers_go_to_last_capturer_and_count(self, engine, last_capturer):
        # 19 cards per team before the end; the two leftovers (K♠ on the
        # table + the discarded A♠) decide karta. The last capturer is not
        # the player who makes the last move (player 3).
        team0 = [c for c in ALL_CARDS if c.suit in (Suit.HEARTS, Suit.CLUBS)][:19]
        final_position(engine, team0, C("AS"), table=[C("KS")],
                       last_capturer=last_capturer)
        engine.step(Action(C("AS")))
        assert engine.table == []
        assert {C("AS"), C("KS")} <= set(engine.players[last_capturer].captured)
        winner = last_capturer % 2
        assert engine.round_scores[winner].karta == 1
        assert engine.round_scores[1 - winner].karta == 0
        assert_conservation(engine)

    def test_scores_match_reference_implementation_in_real_games(self):
        for seed in range(40):
            engine = GameEngine(seed=seed)
            engine.start_match()
            totals = {0: 0, 1: 0}

            def check(e):
                ref = reference_round_points(e.players)
                for t in (0, 1):
                    s = e.round_scores[t]
                    got = dict(karta=s.karta, dinari=s.dinari, bermila=s.bermila,
                               haya=s.haya, chkobba=s.chkobba, total=s.total)
                    assert got == ref[t]
                    totals[t] += s.total
                assert e.match_scores == totals

            play_full_match(engine, random.Random(seed), on_round_end=check)

    def test_at_most_one_team_wins_each_category(self):
        engine = GameEngine(seed=7)
        engine.start_match()

        def check(e):
            s0, s1 = e.round_scores[0], e.round_scores[1]
            for cat in ("karta", "dinari", "bermila", "haya"):
                assert getattr(s0, cat) + getattr(s1, cat) <= 1
            assert s0.haya + s1.haya == 1    # 7♦ always ends in some pile

        play_full_match(engine, random.Random(7), on_round_end=check)


# =========================================================================
# 7. Game termination
# =========================================================================

class TestTermination:

    @pytest.mark.parametrize("seed", range(25))
    def test_random_matches_terminate_with_valid_winner(self, seed):
        engine = GameEngine(seed=seed)
        engine.start_match()
        play_full_match(engine, random.Random(seed))
        w = engine.winner
        assert engine.match_over and engine.round_over and w in (0, 1)
        assert engine.match_scores[w] >= engine.target_score
        assert engine.match_scores[w] > engine.match_scores[1 - w]
        assert engine.round_number <= 30

    def _final_round(self, engine, match_scores, team0, chkobbas=(0, 0, 0, 0)):
        engine.match_scores = dict(match_scores)
        final_position(engine, team0, C("AH"), last_capturer=0, chkobbas=chkobbas)
        engine.step(Action(C("AH")))

    def _one_one_round(self):
        # Ties everywhere, team 0 gets haya, team 1 gets one chkobba → 1-1.
        team0 = cards("AD", "2D", "3D", "4D", "7D", "7H", "6H", "6C")
        others = [c for c in ALL_CARDS
                  if c.suit != Suit.DIAMONDS and c.rank not in (Rank.SIX, Rank.SEVEN)]
        return team0 + others[:12]

    def test_tie_at_or_above_target_continues(self, engine):
        self._final_round(engine, {0: 20, 1: 20}, self._one_one_round(), chkobbas=(0, 1, 0, 0))
        assert engine.match_scores == {0: 21, 1: 21}
        assert not engine.match_over and engine.winner is None and engine.round_over
        engine.start_round()                         # play goes on
        assert engine.round_number == 2

    def test_both_cross_target_higher_wins(self, engine):
        # team 0: haya (1); team 1: two chkobbas (2) → 21 vs 22
        self._final_round(engine, {0: 20, 1: 20}, self._one_one_round(), chkobbas=(0, 2, 0, 0))
        assert engine.match_scores == {0: 21, 1: 22}
        assert engine.match_over and engine.winner == 1

    def test_only_one_team_crosses_target(self, engine):
        self._final_round(engine, {0: 20, 1: 20}, self._one_one_round())
        assert engine.match_scores == {0: 21, 1: 20}
        assert engine.match_over and engine.winner == 0

    def test_reaching_exact_target_wins(self, engine):
        self._final_round(engine, {0: 17, 1: 3}, ALL_CARDS)
        assert engine.match_scores == {0: 21, 1: 3}
        assert engine.match_over and engine.winner == 0

    def test_below_target_does_not_end_match(self, engine):
        self._final_round(engine, {0: 16, 1: 3}, ALL_CARDS)
        assert engine.match_scores[0] == 20
        assert not engine.match_over and engine.winner is None

    def test_custom_target_one(self):
        engine = GameEngine(seed=3, target_score=1)
        engine.start_match()
        play_full_match(engine, random.Random(3))
        assert engine.match_over
        assert max(engine.match_scores.values()) >= 1

    def test_round_without_any_capture_currently_raises(self, engine):
        """Documents current behaviour for audit bug B5 / decision D4.

        If the table still holds cards at the end of a round and nobody has
        captured, `_finish_round` has no one to give them to and raises.
        Never seen in random play; the rule for this case is undecided, so
        this test pins today's behaviour rather than endorsing it.
        """
        final_position(engine, [], C("AH"), table=[C("KS")], last_capturer=0)
        engine.last_capture_player_id = None
        with pytest.raises(RuntimeError, match="No player has captured"):
            engine.step(Action(C("AH")))


# =========================================================================
# 8. No card is ever duplicated or lost
# =========================================================================

class TestConservation:

    @pytest.mark.parametrize("seed", range(30))
    def test_conservation_every_step_of_full_matches(self, seed):
        engine = GameEngine(seed=seed)
        engine.start_match()
        assert_conservation(engine)

        def check(e, action, before):
            assert_conservation(e)
            # the mover lost exactly the played card
            # (captured cards left the table, discards joined it)
            if not e.round_over and not action.is_capture:
                assert action.card in e.table

        play_full_match(
            engine, random.Random(seed),
            on_step=check,
            on_round_end=assert_conservation,
        )

    def test_captured_pile_only_grows_within_round(self, engine):
        rng = random.Random(4)
        while not engine.round_over:
            before = [list(p.captured) for p in engine.players]
            engine.step(rng.choice(engine.get_legal_actions()))
            for old, p in zip(before, engine.players):
                assert p.captured[:len(old)] == old


# =========================================================================
# 9. Determinism
# =========================================================================

class TestDeterminism:

    def _trajectory(self, seed, policy_seed):
        engine = GameEngine(seed=seed)
        engine.start_match()
        log = []
        play_full_match(
            engine, random.Random(policy_seed),
            on_step=lambda e, a, b: log.append((a, snapshot(e))),
        )
        return log

    def test_same_seed_same_policy_same_match(self):
        assert self._trajectory(13, 0) == self._trajectory(13, 0)

    def test_different_seeds_give_different_matches(self):
        assert self._trajectory(13, 0)[0] != self._trajectory(14, 0)[0]

    def test_same_state_and_action_give_same_next_state(self):
        for seed in range(10):
            engine = GameEngine(seed=seed)
            engine.start_match()
            rng = random.Random(seed)
            while not engine.match_over:
                actions = engine.get_legal_actions()
                if actions:
                    action = rng.choice(actions)
                    twin = copy.deepcopy(engine)
                    # unrelated global randomness must not leak into the engine
                    random.seed(seed * 1000 + engine.move_number)
                    r1 = engine.step(action)
                    random.seed(12345)
                    r2 = twin.step(action)
                    assert r1 == r2
                    assert snapshot(engine) == snapshot(twin)
                else:
                    twin = copy.deepcopy(engine)
                    engine.start_round()
                    twin.start_round()
                    assert snapshot(engine) == snapshot(twin)

    def test_legal_actions_are_reproducible(self, engine):
        twin = copy.deepcopy(engine)
        assert engine.get_legal_actions() == twin.get_legal_actions()
        assert engine.get_legal_actions() == engine.get_legal_actions()

    def test_start_match_replays_same_seed(self):
        engine = GameEngine(seed=8)
        engine.start_match()
        first = snapshot(engine)
        play_full_match_round(engine, random.Random(0))
        engine.start_match()
        assert snapshot(engine) == first

    def test_start_match_with_new_seed_starts_new_deal(self):
        engine = GameEngine(seed=8)
        engine.start_match()
        first = snapshot(engine)
        engine.start_match(seed=9)
        fresh = GameEngine(seed=9)
        fresh.start_match()
        assert snapshot(engine) != first
        assert snapshot(engine) == snapshot(fresh)
