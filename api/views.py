"""Full state snapshots and the per-viewer projections of them.

`full_snapshot(engine)` reads everything a visualisation could show,
**except the deck order**, which is never captured. `project(snapshot, view)`
then removes what the viewer may not see:

    "omniscient"   everything in the snapshot (all hands, captured piles,
                   the current player's legal moves). Observer/debug view —
                   never a player-facing interface; can be disabled per game.
    "spectator"    public information only: table, hand sizes, captured
                   counts, chkobbas, scores, deck size, whose turn it is.
    "player_<k>"   spectator + seat k's own hand, and its legal moves when
                   it is k's turn. Nothing about other hands or the deck.

Captured piles are shown as counts to players (as in `Observation`).
"""

from __future__ import annotations

from game.game_engine import GameEngine

from api.serialization import canonical_actions_json, cards_json

VIEWS = ("omniscient", "spectator", "player_0", "player_1", "player_2", "player_3")


def parse_view(view: str) -> str:
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    return view


def view_seat(view: str) -> int | None:
    return int(view.removeprefix("player_")) if view.startswith("player_") else None


def can_see_seat_private(view: str, seat: int) -> bool:
    """May `view` see seat `seat`'s private data (hand, decisions)?"""
    return view == "omniscient" or view_seat(view) == seat


def score_json(score) -> dict:
    return {
        "karta": score.karta, "dinari": score.dinari, "bermila": score.bermila,
        "haya": score.haya, "chkobba": score.chkobba, "total": score.total,
    }


def full_snapshot(engine: GameEngine, turn: int) -> dict:
    active = not engine.round_over and not engine.match_over
    current = engine.current_player_id if active else None
    return {
        "turn": turn,
        "round": engine.round_number,
        "deal": engine.deal_number,
        "move": engine.move_number,
        "current_player": current,
        "current_team": current % 2 if current is not None else None,
        "starting_player": engine.starting_player_id,
        "table": cards_json(engine.table),
        "deck_remaining": len(engine.deck),
        "hand_sizes": [len(p.hand) for p in engine.players],
        "captured_counts": [len(p.captured) for p in engine.players],
        "chkobbas": [p.chkobbas for p in engine.players],
        "last_capture_player": engine.last_capture_player_id,
        "match_scores": [engine.match_scores[0], engine.match_scores[1]],
        "target_score": engine.target_score,
        "round_scores": ({str(t): score_json(s) for t, s in engine.round_scores.items()}
                         if engine.round_scores else None),
        "round_over": engine.round_over,
        "match_over": engine.match_over,
        "winner": engine.winner,
        # ---- private (filtered by `project`) ----
        "hands": [cards_json(p.hand) for p in engine.players],
        "captured": [cards_json(p.captured) for p in engine.players],
        "legal_actions": canonical_actions_json(engine.get_legal_actions()) if active else [],
    }


_PRIVATE = ("hands", "captured", "legal_actions")


def project(snapshot: dict, view: str) -> dict:
    view = parse_view(view)
    out = dict(snapshot)
    out["view"] = view
    if view == "omniscient":
        return out
    for key in _PRIVATE:
        out.pop(key)
    seat = view_seat(view)
    if seat is not None:
        out["seat"] = seat
        out["team"] = seat % 2
        out["hand"] = snapshot["hands"][seat]
        out["legal_actions"] = snapshot["legal_actions"] if snapshot["current_player"] == seat else []
    return out


def project_event(event: dict, view: str) -> dict:
    """Event as seen by `view`: private decision data only for the actor's
    own view (and omniscient); embedded state projected the same way."""
    view = parse_view(view)
    out = {k: v for k, v in event.items() if k not in ("state", "decision")}
    if "decision" in event:
        actor = event.get("player_id")
        out["decision"] = event["decision"] if actor is not None and can_see_seat_private(view, actor) else None
    if "state" in event:
        out["state"] = project(event["state"], view)
    return out
