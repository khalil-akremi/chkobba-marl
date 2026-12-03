"""Shared helpers for engine/environment tests.

Contains *independent* reference implementations (legal actions, round
scoring) written without using `game.rules` or `game.scoring`, so the
engine can be checked against a second implementation of the same rules.
"""

import copy
import random

from game.action import Action
from game.card import Card, Rank, Suit
from game.game_engine import GameEngine


ALL_CARDS = [Card(suit, rank) for suit in Suit for rank in Rank]

_RANKS = {
    "A": Rank.ACE, "2": Rank.TWO, "3": Rank.THREE, "4": Rank.FOUR,
    "5": Rank.FIVE, "6": Rank.SIX, "7": Rank.SEVEN,
    "Q": Rank.QUEEN, "J": Rank.JACK, "K": Rank.KING,
}
_SUITS = {"H": Suit.HEARTS, "D": Suit.DIAMONDS, "C": Suit.CLUBS, "S": Suit.SPADES}


def C(code: str) -> Card:
    """C("7D") -> seven of diamonds; C("KS") -> king of spades."""
    return Card(_SUITS[code[-1]], _RANKS[code[:-1]])


def cards(*codes: str) -> list[Card]:
    return [C(code) for code in codes]


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------

def oracle_legal_actions(hand, table) -> set[tuple[Card, frozenset]]:
    """All legal (card, captured set) pairs, by brute-force subset enumeration."""
    result = set()
    for card in hand:
        direct = [t for t in table if t.value == card.value]
        if direct:
            options = [frozenset([t]) for t in direct]
        else:
            options = []
            for mask in range(1, 1 << len(table)):
                subset = [table[i] for i in range(len(table)) if mask >> i & 1]
                if len(subset) >= 2 and sum(c.value for c in subset) == card.value:
                    options.append(frozenset(subset))
        if options:
            result.update((card, option) for option in options)
        else:
            result.add((card, frozenset()))
    return result


def as_oracle_set(actions) -> set[tuple[Card, frozenset]]:
    return {(a.card, frozenset(a.captured)) for a in actions}


def reference_round_points(players) -> dict[int, dict[str, int]]:
    """Round points per team, computed from first principles."""
    pile = {0: [], 1: []}
    chk = {0: 0, 1: 0}
    for p in players:
        pile[p.player_id % 2].extend(p.captured)
        chk[p.player_id % 2] += p.chkobbas

    def leader(count):
        a, b = count(pile[0]), count(pile[1])
        return {0: int(a > b), 1: int(b > a)}

    karta = leader(len)
    dinari = leader(lambda cs: sum(c.suit == Suit.DIAMONDS for c in cs))
    sevens = leader(lambda cs: sum(c.rank == Rank.SEVEN for c in cs))
    if sevens[0] == sevens[1] == 0:
        bermila = leader(lambda cs: sum(c.rank == Rank.SIX for c in cs))
    else:
        bermila = sevens

    out = {}
    for t in (0, 1):
        haya = int(C("7D") in pile[t])
        out[t] = {
            "karta": karta[t], "dinari": dinari[t], "bermila": bermila[t],
            "haya": haya, "chkobba": chk[t],
            "total": karta[t] + dinari[t] + bermila[t] + haya + chk[t],
        }
    return out


# ---------------------------------------------------------------------------
# State inspection
# ---------------------------------------------------------------------------

def snapshot(engine: GameEngine):
    """Complete, comparable picture of the engine state (incl. RNG)."""
    return (
        tuple(engine.deck.cards),
        engine.deck.rng.getstate(),
        tuple(engine.table),
        tuple(tuple(p.hand) for p in engine.players),
        tuple(tuple(p.captured) for p in engine.players),
        tuple(p.chkobbas for p in engine.players),
        tuple(sorted(engine.match_scores.items())),
        tuple(sorted((t, s.total) for t, s in engine.round_scores.items())),
        engine.round_number, engine.deal_number, engine.move_number,
        engine.current_player_id, engine.starting_player_id,
        engine.last_capture_player_id,
        engine.round_over, engine.match_over, engine.winner,
        tuple(engine.history),
    )


def all_engine_cards(engine: GameEngine) -> list[Card]:
    return (
        list(engine.deck.cards)
        + list(engine.table)
        + [c for p in engine.players for c in p.hand]
        + [c for p in engine.players for c in p.captured]
    )


def assert_conservation(engine: GameEngine) -> None:
    every = all_engine_cards(engine)
    assert len(every) == 40, f"{len(every)} cards in play"
    assert set(every) == set(ALL_CARDS), "a card was lost or duplicated"


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------

def final_position(
    engine: GameEngine,
    team0_cards,
    last_card: Card,
    table=(),
    last_capturer: int = 0,
    mover: int = 3,
    chkobbas=(0, 0, 0, 0),
):
    """Put the engine right before the last move of a round.

    Every card not in `team0_cards`, not on `table` and not `last_card` is in
    player 1's captured pile; `team0_cards` (minus the others) are in
    player 0's pile. `mover` holds `last_card` as the only card in play.
    """
    team0 = set(team0_cards) - {last_card} - set(table)
    for p in engine.players:
        p.reset()
    engine.deck.cards.clear()
    engine.table = list(table)
    engine.players[0].capture_cards([c for c in ALL_CARDS if c in team0])
    engine.players[1].capture_cards([
        c for c in ALL_CARDS
        if c not in team0 and c != last_card and c not in table
    ])
    for p, n in zip(engine.players, chkobbas):
        p.chkobbas = n
    engine.players[mover].receive_cards([last_card])
    engine.current_player_id = mover
    engine.last_capture_player_id = last_capturer
    engine.move_number = 35
    engine.deal_number = 3
    engine.round_over = False
    engine.match_over = False
    assert_conservation(engine)


def hide_and_shuffle_unknown_cards(engine: GameEngine, viewer: int, seed: int) -> GameEngine:
    """Copy of `engine` where every card `viewer` cannot see (other hands and
    the deck) is randomly redistributed, keeping all hand and deck sizes."""
    clone = copy.deepcopy(engine)
    others = [p for p in clone.players if p.player_id != viewer]
    hidden = [c for p in others for c in p.hand] + list(clone.deck.cards)
    random.Random(seed).shuffle(hidden)
    i = 0
    for p in others:
        n = len(p.hand)
        p.hand = hidden[i:i + n]
        i += n
    clone.deck.cards = hidden[i:]
    return clone


def play_full_match(engine: GameEngine, rng: random.Random, on_step=None, on_round_end=None):
    """Play random legal moves until the match ends. Returns number of moves."""
    moves = 0
    while not engine.match_over:
        while not engine.round_over:
            actions = engine.get_legal_actions()
            action = rng.choice(actions)
            before = snapshot(engine) if on_step else None
            engine.step(action)
            moves += 1
            if on_step:
                on_step(engine, action, before)
        if on_round_end:
            on_round_end(engine)
        if not engine.match_over:
            engine.start_round()
    return moves


def legal_index(actions, action: Action) -> int:
    return actions.index(action)
