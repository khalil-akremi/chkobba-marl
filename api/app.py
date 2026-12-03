"""FastAPI application: HTTP + WebSocket routing only.

No game rules and no RL logic live here: games are `api.session.GameSession`
objects driven through `api.manager.GameManager`; agents come from
`api.agent_factory`; every response that contains game state goes through
`api.views.project` / `project_event` for the requested viewer.

Run:  python -m api            (or: uvicorn api.app:app)
Docs: docs/API.md, plus the generated OpenAPI page at /docs.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.agent_factory import AgentSpecError, CheckpointStore, available_agent_types
from api.manager import GameManager, GameNotFound, TooManyGames
from api.results import ResultNotFound, ResultsStore
from api.schemas import AgentSpec, CreateGameRequest, ResumeRequest
from api.session import SessionError
from api.views import VIEWS, project, project_event

API_VERSION = "1"


@dataclass
class Settings:
    runs_dir: Path = field(default_factory=lambda: Path(os.environ.get("CHKOBBA_RUNS_DIR", "runs")))
    results_dir: Path = field(default_factory=lambda: Path(os.environ.get("CHKOBBA_RESULTS_DIR", "results")))
    max_games: int = int(os.environ.get("CHKOBBA_MAX_GAMES", "64"))
    cors_origins: list[str] = field(
        default_factory=lambda: os.environ.get("CHKOBBA_CORS_ORIGINS", "*").split(","))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = CheckpointStore(settings.runs_dir)
    manager = GameManager(store, settings.max_games)
    results = ResultsStore(settings.results_dir, settings.runs_dir)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await manager.shutdown()

    app = FastAPI(title="Chkobba-MARL visualisation API", version=API_VERSION, lifespan=lifespan)
    app.state.manager = manager
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["*"], allow_headers=["*"])

    # ----------------------------------------------------------- errors

    def _err(status: int, msg: str):
        return JSONResponse(status_code=status, content={"detail": msg})

    app.add_exception_handler(GameNotFound, lambda r, e: _err(404, f"Unknown game {e.args[0]!r}"))
    app.add_exception_handler(ResultNotFound, lambda r, e: _err(404, f"Unknown result {e.args[0]!r}"))
    app.add_exception_handler(AgentSpecError, lambda r, e: _err(422, str(e)))
    app.add_exception_handler(SessionError, lambda r, e: _err(409, str(e)))
    app.add_exception_handler(TooManyGames, lambda r, e: _err(429, str(e)))

    def check_view(session, view: str) -> str:
        if view not in VIEWS:
            raise HTTPException(422, f"view must be one of {list(VIEWS)}")
        if view == "omniscient" and not session.allow_omniscient:
            raise HTTPException(403, "The omniscient view is disabled for this game")
        return view

    ViewQ = Query("spectator", description=f"One of {', '.join(VIEWS)}")

    # ------------------------------------------------------- catalogue

    @app.get("/health")
    def health():
        return {"status": "ok", "api_version": API_VERSION, "games": len(manager.games)}

    @app.get("/agents")
    def agents():
        return {"agents": available_agent_types()}

    @app.get("/checkpoints")
    def checkpoints():
        return {"checkpoints": store.discover()}

    @app.get("/results")
    def list_results():
        return {"results": results.list_results()}

    @app.get("/results/{result_id:path}")
    def get_result(result_id: str):
        return results.load_result(result_id)

    @app.get("/runs")
    def list_runs():
        return {"runs": results.list_runs()}

    @app.get("/runs/{run_id:path}/evaluations")
    def run_evaluations(run_id: str):
        return {"run": run_id, "evaluations": results.run_evaluations(run_id)}

    # ----------------------------------------------------------- games

    @app.post("/games", status_code=201)
    def create_game(req: CreateGameRequest, view: str = ViewQ):
        session = manager.create(req)
        return {**session.summary(), "state": project(session.snapshot(), check_view(session, view))}

    @app.get("/games")
    def list_games():
        return {"games": [g.session.summary() for g in manager.games.values()]}

    @app.get("/games/{game_id}")
    def get_game(game_id: str):
        return manager.get(game_id).session.summary()

    @app.delete("/games/{game_id}", status_code=204)
    async def delete_game(game_id: str):
        await manager.delete(game_id)

    @app.put("/games/{game_id}/agents/{seat}")
    async def set_agent(game_id: str, seat: int, spec: AgentSpec):
        if seat not in range(4):
            raise HTTPException(422, "seat must be 0-3")
        await manager.replace_agent(game_id, seat, spec)
        return manager.get(game_id).session.summary()

    @app.post("/games/{game_id}/step")
    async def step(game_id: str, view: str = ViewQ):
        session = manager.get(game_id).session
        check_view(session, view)
        events = await manager.step(game_id)
        return {"status": session.status, "events": [project_event(e, view) for e in events]}

    @app.post("/games/{game_id}/pause")
    async def pause(game_id: str):
        await manager.pause(game_id)
        return manager.get(game_id).session.summary()

    @app.post("/games/{game_id}/resume")
    async def resume(game_id: str, req: ResumeRequest | None = None):
        req = req or ResumeRequest()
        await manager.resume(game_id, req.delay_ms / 1000)
        return manager.get(game_id).session.summary()

    @app.get("/games/{game_id}/state")
    def state(game_id: str, view: str = ViewQ):
        session = manager.get(game_id).session
        return {"status": session.status, "state": project(session.snapshot(), check_view(session, view))}

    @app.get("/games/{game_id}/history")
    def history(game_id: str, view: str = ViewQ, since: int = Query(0, ge=0),
                limit: int = Query(1000, ge=1, le=10_000), include_state: bool = False):
        session = manager.get(game_id).session
        check_view(session, view)
        out = []
        for e in session.events[since:since + limit]:
            p = project_event(e, view)
            if not include_state:
                p.pop("state", None)
            out.append(p)
        return {"status": session.status, "total": len(session.events), "events": out}

    @app.get("/games/{game_id}/decisions")
    def decisions(game_id: str, view: str = ViewQ):
        session = manager.get(game_id).session
        check_view(session, view)
        out = []
        for e in session.decisions():
            p = project_event(e, view)
            out.append({k: p[k] for k in ("seq", "turn", "round", "deal", "move", "player_id",
                                          "team_id", "agent", "action", "decision")})
        return {"decisions": out}

    @app.get("/games/{game_id}/decisions/current")
    async def current_decision(game_id: str, view: str = ViewQ):
        game = manager.get(game_id)
        check_view(game.session, view)
        async with game.lock:
            d = game.session.current_decision()
        if d is None:
            return {"decision": None, "reason": "no player to move"}
        if view != "omniscient" and view != f"player_{d['player_id']}":
            raise HTTPException(403, f"Only player_{d['player_id']} (or omniscient) may see this decision")
        return {"decision": d}

    # ------------------------------------------------------- websocket

    @app.websocket("/games/{game_id}/ws")
    async def game_socket(ws: WebSocket, game_id: str, view: str = "spectator", since: int | None = None):
        game = manager.games.get(game_id)
        if game is None:
            await ws.close(code=4404, reason="unknown game")
            return
        if view not in VIEWS or (view == "omniscient" and not game.session.allow_omniscient):
            await ws.close(code=4403, reason="view not allowed")
            return
        await ws.accept()
        queue = manager.subscribe(game_id)
        session = game.session
        try:
            await ws.send_json({"type": "hello", "view": view, "game": session.summary(),
                                "state": project(session.snapshot(), view)})
            if since is not None:
                for e in session.events[since:]:
                    await ws.send_json(project_event(e, view))

            async def sender():
                while True:
                    event = await queue.get()
                    if event is None:
                        await ws.close(code=4410, reason="game deleted")
                        return
                    await ws.send_json(project_event(event, view))

            async def receiver():
                while True:
                    msg = await ws.receive_json()
                    cmd = msg.get("command") if isinstance(msg, dict) else None
                    try:
                        if cmd == "step":
                            await manager.step(game_id)
                        elif cmd == "pause":
                            await manager.pause(game_id)
                        elif cmd == "resume":
                            await manager.resume(game_id, max(0, int(msg.get("delay_ms", 500))) / 1000)
                        elif cmd == "state":
                            await ws.send_json({"type": "state", "status": session.status,
                                                "state": project(session.snapshot(), view)})
                        else:
                            raise ValueError(f"unknown command {cmd!r}")
                    except (SessionError, ValueError, GameNotFound) as e:
                        await ws.send_json({"type": "command_error", "command": cmd, "message": str(e)})

            tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    raise t.exception()
        except WebSocketDisconnect:
            pass
        finally:
            manager.unsubscribe(game_id, queue)

    return app


app = create_app()
