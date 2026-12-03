"""Async orchestration of game sessions: creation, stepping, autoplay
(pause/resume) and fan-out of events to WebSocket subscribers.

All mutation of a session happens on the event loop under the session's
lock, so a manual step, an autoplay tick and an agent change never
interleave. Agent moves are fast (≤ a few ms), so they run inline.
"""

from __future__ import annotations

import asyncio
import random
import uuid
from dataclasses import dataclass, field

from api.agent_factory import CheckpointStore, build_agent
from api.session import GameSession, SessionError


class GameNotFound(KeyError):
    pass


class TooManyGames(RuntimeError):
    pass


@dataclass
class ManagedGame:
    session: GameSession
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    task: asyncio.Task | None = None
    delay: float = 0.5
    subscribers: set[asyncio.Queue] = field(default_factory=set)


class GameManager:

    def __init__(self, store: CheckpointStore, max_games: int = 64):
        self.store = store
        self.max_games = max_games
        self.games: dict[str, ManagedGame] = {}

    # ------------------------------------------------------------ lifecycle

    def create(self, request) -> GameSession:
        if len(self.games) >= self.max_games:
            raise TooManyGames(f"At most {self.max_games} games; delete one first")
        seed = request.seed if request.seed is not None else random.SystemRandom().randrange(2**31)
        agents, infos = [], []
        for seat, spec in enumerate(request.agents):
            agent_seed = spec.seed if spec.seed is not None else seed * 10 + seat
            agent, info = build_agent(spec, seat, agent_seed, self.store)
            agents.append(agent)
            infos.append(info)
        game_id = uuid.uuid4().hex[:12]
        session = GameSession(game_id, seed, agents, infos, target_score=request.target_score,
                              starting_player=request.starting_player,
                              allow_omniscient=request.allow_omniscient)
        self.games[game_id] = ManagedGame(session)
        return session

    def get(self, game_id: str) -> ManagedGame:
        try:
            return self.games[game_id]
        except KeyError:
            raise GameNotFound(game_id) from None

    async def delete(self, game_id: str) -> None:
        game = self.get(game_id)
        self._cancel(game)
        del self.games[game_id]
        for q in list(game.subscribers):
            q.put_nowait(None)          # tell WebSocket senders to close

    async def shutdown(self) -> None:
        for game in self.games.values():
            self._cancel(game)

    # -------------------------------------------------------------- control

    async def step(self, game_id: str) -> list[dict]:
        game = self.get(game_id)
        async with game.lock:
            if game.session.status == "running":
                raise SessionError("Game is running; pause it before stepping manually")
            events = game.session.step()
        self._publish(game, events)
        return events

    async def pause(self, game_id: str) -> dict:
        game = self.get(game_id)
        async with game.lock:
            self._cancel(game)
            event = game.session.set_status("paused")
        self._publish(game, [event])
        return event

    async def resume(self, game_id: str, delay: float) -> dict:
        game = self.get(game_id)
        async with game.lock:
            event = game.session.set_status("running")
            game.delay = delay
            self._cancel(game)
            game.task = asyncio.create_task(self._autoplay(game))
        self._publish(game, [event])
        return event

    async def replace_agent(self, game_id: str, seat: int, spec) -> dict:
        game = self.get(game_id)
        async with game.lock:
            seed = spec.seed if spec.seed is not None else game.session.seed * 10 + seat
            agent, info = build_agent(spec, seat, seed, self.store)
            event = game.session.replace_agent(seat, agent, info)
        self._publish(game, [event])
        return event

    # ------------------------------------------------------- subscriptions

    def subscribe(self, game_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.get(game_id).subscribers.add(q)
        return q

    def unsubscribe(self, game_id: str, q: asyncio.Queue) -> None:
        game = self.games.get(game_id)
        if game is not None:
            game.subscribers.discard(q)

    # ------------------------------------------------------------ internals

    async def _autoplay(self, game: ManagedGame) -> None:
        while True:
            async with game.lock:
                if game.session.status != "running":
                    return
                events = game.session.step()
            self._publish(game, events)
            if game.session.finished:
                return
            await asyncio.sleep(game.delay)

    @staticmethod
    def _cancel(game: ManagedGame) -> None:
        if game.task is not None and not game.task.done() and game.task is not asyncio.current_task():
            game.task.cancel()
        game.task = None

    @staticmethod
    def _publish(game: ManagedGame, events: list[dict]) -> None:
        for q in game.subscribers:
            for e in events:
                q.put_nowait(e)
