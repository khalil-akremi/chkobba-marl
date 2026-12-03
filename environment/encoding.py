"""Tensor encodings of the Chkobba engine state.

Everything here is read-only with respect to the engine: it never mutates
game state and never changes which moves are legal. The engine (`game/`)
stays free of NumPy; this module is the only place that turns engine
objects into arrays.

Observations are *seat-relative*: the observing player is seat 0, the next
player (left opponent) seat 1, the partner seat 2, the right opponent
seat 3. The same layout therefore means the same thing for every player
and both teams.
"""

from __future__ import annotations

import numpy as np

from game.action import Action
from game.card import Card
from game.game_engine import GameEngine

if False:  # typing only; avoids importing agents at module load
    from agents.observation import Observation  # noqa: F401


OBS_VERSION = 1

NUM_CARDS = 40
NUM_PLAYERS = 4

# Largest number of legal actions the action space can index.
# 19 is the largest seen in 2,000 random matches; see docs/ALGORITHM_DESIGN.md.
MAX_ACTIONS = 64

# Per-candidate features: played card one-hot (40) + captured cards mask (40).
CANDIDATE_DIM = 2 * NUM_CARDS

# Normalisers (all chosen so every feature stays inside [0, 1]).
_MAX_HAND = 3
_MAX_DECK_AFTER_DEAL = 24
_MOVES_PER_ROUND = 36
_DEALS_PER_ROUND = 3
_CHKOBBA_CAP = 10

OBS_LAYOUT: tuple[tuple[str, int], ...] = (
    ("hand", NUM_CARDS),
    ("table", NUM_CARDS),
    ("team_captured", NUM_CARDS),
    ("opponent_captured", NUM_CARDS),
    ("unseen", NUM_CARDS),
    ("hand_sizes", NUM_PLAYERS),          # relative seats
    ("progress", 3),                      # deck left, move in round, deal index
    ("is_my_turn", 1),
    ("chkobbas", 2),                      # own team, opponent team (this round)
    ("match_scores", 2),                  # own team, opponent team
    ("last_capturer", NUM_PLAYERS + 1),   # relative seat one-hot, last = nobody
    ("candidates", MAX_ACTIONS * CANDIDATE_DIM),
)


def _slices(layout):
    out, start = {}, 0
    for name, size in layout:
        out[name] = slice(start, start + size)
        start += size
    return out, start


OBS_SLICES, OBS_DIM = _slices(OBS_LAYOUT)

STATE_LAYOUT: tuple[tuple[str, int], ...] = (
    ("hands", NUM_PLAYERS * NUM_CARDS),      # absolute seats
    ("table", NUM_CARDS),
    ("captured", NUM_PLAYERS * NUM_CARDS),   # absolute seats
    ("deck", NUM_CARDS),
    ("current_player", NUM_PLAYERS),
    ("starting_player", NUM_PLAYERS),
    ("last_capturer", NUM_PLAYERS + 1),
    ("progress", 3),
    ("chkobbas", NUM_PLAYERS),
    ("match_scores", 2),
)

STATE_SLICES, STATE_DIM = _slices(STATE_LAYOUT)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def canonical_key(action: Action) -> tuple[int, tuple[int, ...]]:
    """Order-independent identity of an action, used for sorting."""
    return (
        action.card.id,
        tuple(sorted(card.id for card in action.captured))
    )


def canonical_legal_actions(engine: GameEngine) -> list[Action]:
    """The engine's legal actions in a fixed, reproducible order.

    Action index `k` in the environment means element `k` of this list.
    """
    actions = sorted(engine.get_legal_actions(), key=canonical_key)

    if len(actions) > MAX_ACTIONS:
        # Never observed; failing loudly is better than silently hiding
        # legal moves from the agent.
        raise RuntimeError(
            f"{len(actions)} legal actions exceed MAX_ACTIONS={MAX_ACTIONS}"
        )

    return actions


def action_mask(engine: GameEngine, player_id: int) -> np.ndarray:
    mask = np.zeros(MAX_ACTIONS, dtype=np.int8)

    if _is_acting(engine, player_id):
        mask[: len(canonical_legal_actions(engine))] = 1

    return mask


# ---------------------------------------------------------------------------
# Observation (only information the player is allowed to know)
# ---------------------------------------------------------------------------

def _set_cards(vec: np.ndarray, cards) -> None:
    for card in cards:
        vec[card.id] = 1.0


def _is_acting(engine: GameEngine, player_id: int) -> bool:
    return (
        not engine.round_over
        and not engine.match_over
        and engine.current_player_id == player_id
    )


def relative_seat(seat: int, player_id: int) -> int:
    return (seat - player_id) % NUM_PLAYERS


def encode_observation(engine: GameEngine, player_id: int) -> np.ndarray:
    """Observation vector for `player_id`.

    Uses only: the player's own hand, the table, captured piles (every
    capture is played face up, so these are public), hand sizes, public
    counters and scores, and the player's own legal actions. Other hands
    and the deck order are never read.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    s = OBS_SLICES
    team = player_id % 2

    player = engine.players[player_id]

    _set_cards(obs[s["hand"]], player.hand)
    _set_cards(obs[s["table"]], engine.table)

    seen: set[Card] = set(player.hand) | set(engine.table)

    for p in engine.players:
        block = "team_captured" if p.team_id == team else "opponent_captured"
        _set_cards(obs[s[block]], p.captured)
        seen.update(p.captured)

    unseen = obs[s["unseen"]]
    unseen[:] = 1.0
    for card in seen:
        unseen[card.id] = 0.0

    sizes = obs[s["hand_sizes"]]
    for p in engine.players:
        sizes[relative_seat(p.player_id, player_id)] = len(p.hand) / _MAX_HAND

    obs[s["progress"]] = (
        len(engine.deck) / _MAX_DECK_AFTER_DEAL,
        engine.move_number / _MOVES_PER_ROUND,
        engine.deal_number / _DEALS_PER_ROUND,
    )

    obs[s["is_my_turn"]] = float(_is_acting(engine, player_id))

    chk = [0, 0]
    for p in engine.players:
        chk[0 if p.team_id == team else 1] += p.chkobbas
    obs[s["chkobbas"]] = [min(c / _CHKOBBA_CAP, 1.0) for c in chk]

    target = engine.target_score
    obs[s["match_scores"]] = (
        min(engine.match_scores[team] / target, 1.0),
        min(engine.match_scores[1 - team] / target, 1.0),
    )

    last = obs[s["last_capturer"]]
    if engine.last_capture_player_id is None:
        last[NUM_PLAYERS] = 1.0
    else:
        last[relative_seat(engine.last_capture_player_id, player_id)] = 1.0

    if _is_acting(engine, player_id):
        cand = obs[s["candidates"]].reshape(MAX_ACTIONS, CANDIDATE_DIM)
        for k, action in enumerate(canonical_legal_actions(engine)):
            cand[k, action.card.id] = 1.0
            for card in action.captured:
                cand[k, NUM_CARDS + card.id] = 1.0

    return obs


# ---------------------------------------------------------------------------
# Global state (centralised critic only — contains hidden information)
# ---------------------------------------------------------------------------

def encode_state(engine: GameEngine) -> np.ndarray:
    state = np.zeros(STATE_DIM, dtype=np.float32)
    s = STATE_SLICES

    hands = state[s["hands"]].reshape(NUM_PLAYERS, NUM_CARDS)
    captured = state[s["captured"]].reshape(NUM_PLAYERS, NUM_CARDS)

    for p in engine.players:
        _set_cards(hands[p.player_id], p.hand)
        _set_cards(captured[p.player_id], p.captured)

    _set_cards(state[s["table"]], engine.table)
    _set_cards(state[s["deck"]], engine.deck.cards)

    if not engine.round_over and not engine.match_over:
        state[s["current_player"]][engine.current_player_id] = 1.0

    state[s["starting_player"]][engine.starting_player_id] = 1.0

    last = state[s["last_capturer"]]
    if engine.last_capture_player_id is None:
        last[NUM_PLAYERS] = 1.0
    else:
        last[engine.last_capture_player_id] = 1.0

    state[s["progress"]] = (
        len(engine.deck) / _MAX_DECK_AFTER_DEAL,
        engine.move_number / _MOVES_PER_ROUND,
        engine.deal_number / _DEALS_PER_ROUND,
    )

    state[s["chkobbas"]] = [
        min(p.chkobbas / _CHKOBBA_CAP, 1.0) for p in engine.players
    ]

    state[s["match_scores"]] = [
        min(engine.match_scores[t] / engine.target_score, 1.0)
        for t in range(2)
    ]

    return state


# ---------------------------------------------------------------------------
# Same observation, built from the structured `Observation` dataclass
# ---------------------------------------------------------------------------

def encode_from_observation(
    obs: "Observation",
    target_score: int = 21,
    zero_match_scores: bool = False,
) -> np.ndarray:
    """Encode an acting player's `agents.observation.Observation`.

    Produces exactly `encode_observation(engine, obs.player_id)` at a
    decision point (tested in tests/test_marl_preprocessing.py), but needs
    only what the player may know. This lets a trained policy act through
    `BaseAgent.select_action(Observation)` in the Simulator and benchmark
    with the same inputs it was trained on.

    `zero_match_scores` blanks the match-score features: a policy trained
    on single-round episodes never saw non-zero match scores, so they are
    zeroed when it plays full matches.
    """
    out = np.zeros(OBS_DIM, dtype=np.float32)
    s = OBS_SLICES
    me, team = obs.player_id, obs.team_id

    _set_cards(out[s["hand"]], obs.hand)
    _set_cards(out[s["table"]], obs.table)

    piles = {0: [], 1: []}
    last_capturer = None
    for player_id, action in obs.history:
        if action.is_capture:
            piles[player_id % 2].extend([action.card, *action.captured])
            last_capturer = player_id

    _set_cards(out[s["team_captured"]], piles[team])
    _set_cards(out[s["opponent_captured"]], piles[1 - team])

    unseen = out[s["unseen"]]
    unseen[:] = 1.0
    for card in (*obs.hand, *obs.table, *piles[0], *piles[1]):
        unseen[card.id] = 0.0

    sizes = out[s["hand_sizes"]]
    for seat, size in enumerate(obs.hand_sizes):
        sizes[relative_seat(seat, me)] = size / _MAX_HAND

    out[s["progress"]] = (
        obs.remaining_deck / _MAX_DECK_AFTER_DEAL,
        obs.move_number / _MOVES_PER_ROUND,
        obs.deal_number / _DEALS_PER_ROUND,
    )
    out[s["is_my_turn"]] = 1.0

    chk = [0, 0]
    for seat, n in enumerate(obs.chkobba_counts):
        chk[0 if seat % 2 == team else 1] += n
    out[s["chkobbas"]] = [min(c / _CHKOBBA_CAP, 1.0) for c in chk]

    if not zero_match_scores:
        out[s["match_scores"]] = (
            min(obs.match_scores[team] / target_score, 1.0),
            min(obs.match_scores[1 - team] / target_score, 1.0),
        )

    last = out[s["last_capturer"]]
    if last_capturer is None:
        last[NUM_PLAYERS] = 1.0
    else:
        last[relative_seat(last_capturer, me)] = 1.0

    legal = sorted(obs.legal_actions, key=canonical_key)
    if len(legal) > MAX_ACTIONS:
        raise RuntimeError(f"{len(legal)} legal actions exceed MAX_ACTIONS={MAX_ACTIONS}")
    cand = out[s["candidates"]].reshape(MAX_ACTIONS, CANDIDATE_DIM)
    for k, action in enumerate(legal):
        cand[k, action.card.id] = 1.0
        for card in action.captured:
            cand[k, NUM_CARDS + card.id] = 1.0

    return out


def legal_mask_from_observation(obs: "Observation") -> np.ndarray:
    mask = np.zeros(MAX_ACTIONS, dtype=np.int8)
    mask[: len(obs.legal_actions)] = 1
    return mask


# ---------------------------------------------------------------------------
# Seat-relative global state (centralised critics only — hidden information)
# ---------------------------------------------------------------------------

REL_STATE_LAYOUT: tuple[tuple[str, int], ...] = (
    ("hands", NUM_PLAYERS * NUM_CARDS),      # relative seats: 0 = perspective, 2 = partner
    ("table", NUM_CARDS),
    ("captured", NUM_PLAYERS * NUM_CARDS),   # relative seats
    ("deck", NUM_CARDS),
    ("current_player", NUM_PLAYERS),         # relative
    ("starting_player", NUM_PLAYERS),        # relative
    ("last_capturer", NUM_PLAYERS + 1),      # relative, last = nobody
    ("progress", 3),
    ("chkobbas", NUM_PLAYERS),               # relative
    ("match_scores", 2),                     # own team, opponent team
)

REL_STATE_SLICES, REL_STATE_DIM = _slices(REL_STATE_LAYOUT)


def encode_state_relative(engine: GameEngine, perspective: int) -> np.ndarray:
    """Global state seen from seat `perspective` (MAPPO "agent-specific"
    global state): the same layout as `encode_state` but with seats rotated
    so the evaluated agent is seat 0 and its partner seat 2. One critic can
    then evaluate every seat. `encode_state_relative(engine, 0)` equals
    `encode_state(engine)` (tested).

    Contains every hand and the deck: only ever give it to a critic.
    """
    state = np.zeros(REL_STATE_DIM, dtype=np.float32)
    s = REL_STATE_SLICES
    rel = lambda seat: relative_seat(seat, perspective)
    team = perspective % 2

    hands = state[s["hands"]].reshape(NUM_PLAYERS, NUM_CARDS)
    captured = state[s["captured"]].reshape(NUM_PLAYERS, NUM_CARDS)
    for p in engine.players:
        _set_cards(hands[rel(p.player_id)], p.hand)
        _set_cards(captured[rel(p.player_id)], p.captured)

    _set_cards(state[s["table"]], engine.table)
    _set_cards(state[s["deck"]], engine.deck.cards)

    if not engine.round_over and not engine.match_over:
        state[s["current_player"]][rel(engine.current_player_id)] = 1.0
    state[s["starting_player"]][rel(engine.starting_player_id)] = 1.0

    last = state[s["last_capturer"]]
    if engine.last_capture_player_id is None:
        last[NUM_PLAYERS] = 1.0
    else:
        last[rel(engine.last_capture_player_id)] = 1.0

    state[s["progress"]] = (
        len(engine.deck) / _MAX_DECK_AFTER_DEAL,
        engine.move_number / _MOVES_PER_ROUND,
        engine.deal_number / _DEALS_PER_ROUND,
    )
    chk = state[s["chkobbas"]]
    for p in engine.players:
        chk[rel(p.player_id)] = min(p.chkobbas / _CHKOBBA_CAP, 1.0)

    state[s["match_scores"]] = (
        min(engine.match_scores[team] / engine.target_score, 1.0),
        min(engine.match_scores[1 - team] / engine.target_score, 1.0),
    )
    return state
