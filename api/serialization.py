"""JSON forms of domain objects (cards, actions, decisions). No game logic."""

from __future__ import annotations

from agents.decision import DecisionInfo
from environment.encoding import canonical_key
from game.action import Action
from game.card import Card


def card_json(card: Card) -> dict:
    return {
        "id": card.id,
        "suit": card.suit.name,
        "symbol": card.suit.value,
        "rank": card.rank.name,
        "value": card.value,
        "label": str(card),
    }


def cards_json(cards) -> list[dict]:
    return [card_json(c) for c in cards]


def action_json(action: Action, index: int | None = None) -> dict:
    out = {
        "card": card_json(action.card),
        "captured": cards_json(sorted(action.captured, key=lambda c: c.id)),
        "is_capture": action.is_capture,
        "label": str(action),
    }
    if index is not None:
        out["index"] = index
    return out


def canonical_actions_json(actions) -> list[dict]:
    """Legal actions in the env's canonical order; `index` = env action id."""
    return [action_json(a, i) for i, a in enumerate(sorted(actions, key=canonical_key))]


def decision_json(info: DecisionInfo | None, legal_actions, chosen: Action | None,
                  agent: str, extra: dict | None = None) -> dict:
    """Decision record of one move. `kind` is "none" for agents without values."""
    ordered = sorted(legal_actions, key=canonical_key)
    chosen_index = ordered.index(chosen) if chosen is not None else None
    actions = []
    for i, a in enumerate(ordered):
        entry = action_json(a, i)
        entry["value"] = info.value_of(a) if info is not None else None
        actions.append(entry)
    return {
        "agent": agent,
        "kind": info.kind if info is not None else "none",
        "details": {**(extra or {}), **(info.details if info is not None else {})},
        "chosen_index": chosen_index,
        "actions": actions,
    }
