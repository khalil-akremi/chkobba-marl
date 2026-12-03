"""Public-knowledge features and card values shared by the baseline agents.

Everything here is computed from an `Observation` only, so agents built on
it never use hidden information.

Card values — rationale
-----------------------
A round awards one point for each of four *majority* categories plus one
point per chkobba (`game/scoring.py`):

==========  ==================  ==============================
category    decided by          cards needed for a sure win
==========  ==================  ==============================
karta       most cards          21 of 40
dinari      most diamonds       6 of 10
bermila     most sevens         3 of 4  (tie → most sixes, 3 of 4)
haya        holding 7♦          1 (the card itself)
chkobba     each table sweep    —
==========  ==================  ==============================

Haya and chkobba are *exact*: capturing 7♦ or sweeping the table is worth
exactly one point. A majority point has no exact per-card value, so the
agents use the **linear majority approximation**: each card of a category
is worth ``1 / (cards needed for a sure majority)``, i.e. collecting a sure
majority is worth the full point. Sixes only matter when sevens tie 2–2;
with each seven equally likely to end on either side that happens with
probability C(4,2)/2⁴ = 6/16, so a six is worth ``6/16 × 1/3``.

The values of one card add up: 7♦ counts as a card, a diamond, a seven and
haya.

`dynamic_weights` refines this with what is already known this round: a
category whose majority is already secured by either team is worth nothing
more, and once sevens are split 2–2 sixes decide bermila outright.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

from agents.observation import Observation
from game.action import Action
from game.card import Card, Rank, Suit


HAYA = Card(Suit.DIAMONDS, Rank.SEVEN)

KARTA_MAJORITY = 21
DINARI_MAJORITY = 6
SEVENS_MAJORITY = 3
SIXES_MAJORITY = 3
P_SEVENS_TIE = 6 / 16


@dataclass(frozen=True)
class CardWeights:
    karta: float = 1 / KARTA_MAJORITY
    dinari: float = 1 / DINARI_MAJORITY
    seven: float = 1 / SEVENS_MAJORITY
    six: float = P_SEVENS_TIE / SIXES_MAJORITY
    haya: float = 1.0
    chkobba: float = 1.0


STATIC_WEIGHTS = CardWeights()


def card_value(card: Card, w: CardWeights = STATIC_WEIGHTS) -> float:
    value = w.karta
    if card.suit == Suit.DIAMONDS:
        value += w.dinari
    if card.rank == Rank.SEVEN:
        value += w.seven
    elif card.rank == Rank.SIX:
        value += w.six
    if card == HAYA:
        value += w.haya
    return value


def cards_value(cards, w: CardWeights = STATIC_WEIGHTS) -> float:
    return sum(card_value(c, w) for c in cards)


# ---------------------------------------------------------------------------
# Public knowledge derived from the observation
# ---------------------------------------------------------------------------

def round_piles(obs: Observation) -> dict[int, list[Card]]:
    """Cards captured so far this round by each team (from public history)."""
    piles: dict[int, list[Card]] = {0: [], 1: []}
    for player_id, action in obs.history:
        if action.is_capture:
            piles[player_id % 2].extend([action.card, *action.captured])
    return piles


def last_capturer(obs: Observation) -> int | None:
    for player_id, action in reversed(obs.history):
        if action.is_capture:
            return player_id
    return None


def unseen_cards(obs: Observation) -> list[Card]:
    """Cards the player cannot locate: other players' hands plus the deck."""
    seen = set(obs.hand) | set(obs.table)
    for _, action in obs.history:
        seen.add(action.card)
        seen.update(action.captured)
    return [
        Card(suit, rank)
        for suit in Suit
        for rank in Rank
        if Card(suit, rank) not in seen
    ]


def is_final_move(obs: Observation) -> bool:
    """True when the acting player plays the last card of the round."""
    return obs.remaining_deck == 0 and sum(obs.hand_sizes) == 1


def is_chkobba(action: Action, table, final_move: bool) -> bool:
    return (
        not final_move
        and action.is_capture
        and set(action.captured) == set(table)
    )


def dynamic_weights(piles: dict[int, list[Card]]) -> CardWeights:
    """Static weights with already-decided categories set to zero."""

    def count(team, pred):
        return sum(1 for c in piles[team] if pred(c))

    def decided(pred, majority):
        return max(count(0, pred), count(1, pred)) >= majority

    karta = 0.0 if decided(lambda c: True, KARTA_MAJORITY) else STATIC_WEIGHTS.karta
    dinari = 0.0 if decided(lambda c: c.suit == Suit.DIAMONDS, DINARI_MAJORITY) else STATIC_WEIGHTS.dinari

    is_seven = lambda c: c.rank == Rank.SEVEN
    is_six = lambda c: c.rank == Rank.SIX
    sevens = (count(0, is_seven), count(1, is_seven))

    if max(sevens) >= SEVENS_MAJORITY:
        seven = six = 0.0                       # bermila already decided
    elif sevens == (2, 2):
        seven = 0.0                             # no sevens left to fight for
        six = 0.0 if decided(is_six, SIXES_MAJORITY) else 1 / SIXES_MAJORITY
    else:
        seven = STATIC_WEIGHTS.seven
        six = 0.0 if decided(is_six, SIXES_MAJORITY) else STATIC_WEIGHTS.six

    return CardWeights(karta=karta, dinari=dinari, seven=seven, six=six)


# ---------------------------------------------------------------------------
# Opponent-reply model
# ---------------------------------------------------------------------------

def expected_max_over_random_hand(values: list[float], hand_size: int) -> float:
    """E[max value] when a player holds a uniformly random `hand_size`-subset
    of a pool whose cards have the given `values` and plays the best one.

    Exact under the uniform-hand assumption: with values sorted in decreasing
    order, the i-th value is the maximum exactly when the hand contains it
    but none of the i-1 better cards.
    """
    pool = len(values)
    if pool == 0 or hand_size <= 0:
        return 0.0
    h = min(hand_size, pool)
    total_hands = comb(pool, h)
    expected, previous = 0.0, 0.0
    for i, value in enumerate(sorted(values, reverse=True), start=1):
        p_best_in_top_i = 1.0 - comb(pool - i, h) / total_hands
        expected += value * (p_best_in_top_i - previous)
        previous = p_best_in_top_i
    return expected
