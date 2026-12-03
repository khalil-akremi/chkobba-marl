"""One game being played/visualised: engine + four agents + event log.

Framework-free (no FastAPI here) and rule-free: every move goes through
`GameEngine.step`, agents only see `Observation.from_engine`, and scores,
captures and legality all come from the engine. This module only records
what happened as structured events.

Event types: "game_started", "round_started", "move", "game_over",
"error", "status" (pause/resume/agent change). Every event has `seq` (0, 1, ...),
`type` and `turn` (number of moves played in the match so far); events that
change the board carry `state` (a full snapshot, projected per viewer by
`api.views.project_event`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agents import BaseAgent
from agents.observation import Observation
from environment.encoding import canonical_key
from game.game_engine import GameEngine

from api.serialization import action_json, card_json, cards_json, decision_json
from api.views import full_snapshot, score_json

STATUSES = ("paused", "running", "finished", "error")


class SessionError(RuntimeError):
    """Operation not allowed in the session's current status."""


@dataclass
class GameSession:

    game_id: str
    seed: int
    agents: list[BaseAgent]
    agent_info: list[dict]
    target_score: int = 21
    starting_player: int = 0
    allow_omniscient: bool = True

    status: str = "paused"
    error: str | None = None
    turn: int = 0
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if sorted(a.agent_id for a in self.agents) != [0, 1, 2, 3]:
            raise ValueError("Exactly one agent per seat 0-3 is required")
        self.agents = sorted(self.agents, key=lambda a: a.agent_id)
        self.engine = GameEngine(seed=self.seed, target_score=self.target_score)
        self.engine.start_match(starting_player_id=self.starting_player)
        self._emit("game_started", seed=self.seed, target_score=self.target_score,
                   starting_player=self.starting_player, agents=self.agent_info,
                   state=self.snapshot())

    # ------------------------------------------------------------- queries

    def snapshot(self) -> dict:
        return full_snapshot(self.engine, self.turn)

    @property
    def finished(self) -> bool:
        return self.status in ("finished", "error")

    def summary(self) -> dict:
        return {
            "game_id": self.game_id, "status": self.status, "error": self.error,
            "seed": self.seed, "target_score": self.target_score,
            "starting_player": self.starting_player, "allow_omniscient": self.allow_omniscient,
            "turn": self.turn, "round": self.engine.round_number,
            "match_scores": [self.engine.match_scores[0], self.engine.match_scores[1]],
            "winner": self.engine.winner, "agents": self.agent_info,
            "events": len(self.events),
        }

    def current_decision(self) -> dict | None:
        """What the agent to move would decide now (no state change, no RNG)."""
        if self.finished or self.engine.round_over:
            return None
        obs = Observation.from_engine(self.engine)
        agent = self.agents[obs.player_id]
        info = agent.decision_info(obs)
        return {"player_id": obs.player_id, "team_id": obs.team_id, "turn": self.turn,
                **decision_json(info, obs.legal_actions, None, self.agent_info[obs.player_id]["label"], self._decision_extra(obs.player_id))}

    def decisions(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "move"]

    # ------------------------------------------------------------ control

    def set_status(self, status: str) -> dict:
        if status not in ("paused", "running"):
            raise ValueError(status)
        if self.finished:
            raise SessionError(f"Game is {self.status}")
        self.status = status
        return self._emit("status", status=status)

    def replace_agent(self, seat: int, agent: BaseAgent, info: dict) -> dict:
        if self.finished:
            raise SessionError(f"Game is {self.status}")
        if self.status == "running":
            raise SessionError("Pause the game before changing agents")
        if agent.agent_id != seat:
            raise ValueError("Agent seat mismatch")
        self.agents[seat] = agent
        self.agent_info[seat] = info
        return self._emit("status", status=self.status, agent_changed=info)

    def step(self) -> list[dict]:
        """Advance by one unit: start the next round if the last one ended,
        otherwise let the agent to move play one move. Returns new events."""
        if self.finished:
            raise SessionError(f"Game is {self.status}")
        start = len(self.events)
        if self.engine.round_over:
            self.engine.start_round()
            self._emit("round_started", round=self.engine.round_number,
                       starting_player=self.engine.starting_player_id, state=self.snapshot())
        else:
            self._play_one_move()
        return self.events[start:]

    # ---------------------------------------------------------- internals

    def _decision_extra(self, seat: int) -> dict:
        info = self.agent_info[seat]
        return {k: info[k] for k in ("type", "algo", "checkpoint") if info.get(k) is not None}

    def _play_one_move(self) -> None:
        engine = self.engine
        obs = Observation.from_engine(engine)
        seat = obs.player_id
        agent = self.agents[seat]

        try:
            info = agent.decision_info(obs)
            action = agent.select_action(obs)
        except Exception as e:         # a broken agent ends the game, not the server
            self._fail(f"Agent {agent.name!r} (seat {seat}) raised {type(e).__name__}: {e}")
            return
        if action not in obs.legal_actions:
            self._fail(f"Agent {agent.name!r} (seat {seat}) chose an illegal action: {action}")
            return

        before_captured = [list(p.captured) for p in engine.players]
        before_scores = [engine.match_scores[0], engine.match_scores[1]]
        before_chkobbas = [p.chkobbas for p in engine.players]
        position = {"round": engine.round_number, "deal": engine.deal_number,
                    "move": engine.move_number + 1}
        try:
            result = engine.step(action)
        except RuntimeError as e:      # e.g. open bug B5: a round with no capture
            self._fail(f"Engine error: {e}")
            return

        self.turn += 1
        captured = list(result["captured_cards"])
        # Cards that reached a captured pile other than through this move:
        # the end-of-round sweep of the table to the last capturer.
        sweep = []
        for p in engine.players:
            gained = p.captured[len(before_captured[p.player_id]):]
            if p.player_id == seat:
                gained = gained[len(captured):]
            if gained:
                sweep.append({"player_id": p.player_id, "cards": cards_json(gained)})
        team_chkobba = [sum(p.chkobbas - before_chkobbas[p.player_id]
                            for p in engine.players if p.team_id == t) for t in (0, 1)]
        scores = [engine.match_scores[0], engine.match_scores[1]]

        self._emit(
            "move",
            player_id=seat,
            team_id=seat % 2,
            agent=self.agent_info[seat]["label"],
            **position,
            action=action_json(action, sorted(obs.legal_actions, key=canonical_key).index(action)),
            cards_played=[card_json(action.card)],
            cards_captured=cards_json(captured),
            is_chkobba=result["is_chkobba"],
            table_sweep=sweep,
            score_changes={
                "chkobbas": team_chkobba,
                "match_points": [scores[0] - before_scores[0], scores[1] - before_scores[1]],
                "round_scores": ({str(t): score_json(s) for t, s in engine.round_scores.items()}
                                 if result["round_over"] else None),
            },
            new_deal=result["new_deal"],
            round_over=result["round_over"],
            match_over=result["match_over"],
            winner=result["winner"],
            decision=decision_json(info, obs.legal_actions, action, self.agent_info[seat]["label"],
                                   self._decision_extra(seat)),
            state=self.snapshot(),
        )
        if result["match_over"]:
            self.status = "finished"
            self._emit("game_over", winner=result["winner"], match_scores=scores,
                       rounds=engine.round_number, state=self.snapshot())

    def _fail(self, message: str) -> None:
        self.status = "error"
        self.error = message
        self._emit("error", message=message)

    def _emit(self, type_: str, **payload) -> dict:
        event = {"seq": len(self.events), "type": type_, "game_id": self.game_id,
                 "turn": self.turn, **payload}
        self.events.append(event)
        return event
