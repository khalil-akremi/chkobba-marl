"""Phase 7A visualisation backend (api/).

Checks that the API (1) plays exactly the engine's game (same result as the
Simulator, consistent events), (2) never shows a viewer what it may not see
(hidden-card reshuffle leak tests, decision filtering), (3) exposes
probabilities / Q-values of trained agents, (4) controls games correctly
(step / pause / resume / agent change / errors) over HTTP and WebSocket and
(5) serves benchmark results without escaping its directories.
"""

from __future__ import annotations

import json
import time
import warnings

import pytest
import torch

warnings.filterwarnings("ignore", message=".*httpx.*")
from fastapi.testclient import TestClient  # noqa: E402

from agents import make_agent  # noqa: E402
from agents.observation import Observation  # noqa: E402
from api.app import Settings, create_app  # noqa: E402
from api.views import VIEWS, full_snapshot, project  # noqa: E402
from evaluation.simulator import Simulator  # noqa: E402
from game.game_engine import GameEngine  # noqa: E402
from marl.algorithms import make_algorithm  # noqa: E402
from marl.core.checkpoint import compatibility, save_atomic  # noqa: E402
from marl.core.config import TrainConfig, from_dict, to_dict  # noqa: E402
from marl.evaluation.policy_agent import PolicyAgent  # noqa: E402
from tests.engine_helpers import hide_and_shuffle_unknown_cards, snapshot  # noqa: E402

BASELINES = [{"type": "heuristic"}, {"type": "greedy"}, {"type": "random"}, {"type": "greedy"}]
TINY_MODEL = {"hidden": 32, "layers": 1, "candidate_hidden": 16}


# ---------------------------------------------------------------- fixtures

def _save_untrained(root, algo: str, sharing: str, seed: int = 0) -> str:
    cfg = from_dict(TrainConfig, {"algo": algo, "seed": seed, "model": TINY_MODEL,
                                  "seats": {"sharing": sharing}}).validate()
    torch.manual_seed(seed)
    algorithm = make_algorithm(cfg)
    rel = f"{algo}/run_s{seed}/checkpoints/last.pt"
    save_atomic({"compat": compatibility(), "update": 1, "config": to_dict(cfg),
                 "algo": algorithm.state_dict()}, root / rel)
    (root / algo / f"run_s{seed}" / "config.yaml").write_text(
        f"algo: {algo}\nseed: {seed}\ntotal_decisions: 1000\nseats:\n  sharing: {sharing}\n", encoding="utf-8")
    (root / algo / f"run_s{seed}" / "run.json").write_text(json.dumps({"started": "x"}), encoding="utf-8")
    return rel


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("api")
    runs, results = base / "runs", base / "results"
    ckpts = {
        "ippo": _save_untrained(runs, "ippo", "independent"),
        "dqn": _save_untrained(runs, "dqn", "shared"),
        "qmix": _save_untrained(runs, "qmix", "team"),
    }
    (runs / "ippo" / "run_s0" / "eval.jsonl").write_text(
        json.dumps({"update": 1, "opponents": {"random": {"win_rate": 0.5}}}) + "\n" + '{"update": 2, "opp',
        encoding="utf-8")
    bench = results / "baselines"
    bench.mkdir(parents=True)
    (bench / "summary.json").write_text(json.dumps(
        {"run": {"script": "evaluation/benchmark.py", "started_utc": "t"},
         "pairings": [{"agent_a": "greedy", "agent_b": "random", "a_win_rate": 0.98}]}), encoding="utf-8")
    (base / "secret").mkdir()
    (base / "secret" / "summary.json").write_text("{}", encoding="utf-8")
    (base / "evil.pt").write_bytes(b"not a checkpoint")
    return {"runs": runs, "results": results, "ckpts": ckpts, "base": base}


@pytest.fixture()
def client(dirs):
    app = create_app(Settings(runs_dir=dirs["runs"], results_dir=dirs["results"], max_games=8))
    with TestClient(app) as c:
        yield c


def new_game(client, agents=BASELINES, seed=11, **extra) -> str:
    r = client.post("/games", json={"agents": agents, "seed": seed, **extra})
    assert r.status_code == 201, r.text
    return r.json()["game_id"]


def play_out(client, gid, view="omniscient", max_steps=5000) -> list[dict]:
    events = []
    for _ in range(max_steps):
        r = client.post(f"/games/{gid}/step", params={"view": view})
        if r.status_code == 409:
            break
        assert r.status_code == 200, r.text
        events += r.json()["events"]
    return events


def card_ids(cards) -> set[int]:
    return {c["id"] for c in cards}


# --------------------------------------------------------------- catalogue

class TestCatalogue:

    def test_health_and_agents(self, client):
        assert client.get("/health").json()["status"] == "ok"
        types = {a["type"] for a in client.get("/agents").json()["agents"]}
        assert types == {"random", "greedy", "heuristic", "checkpoint"}

    def test_checkpoints_are_discovered(self, client, dirs):
        found = {c["id"]: c for c in client.get("/checkpoints").json()["checkpoints"]}
        assert set(found) == set(dirs["ckpts"].values())
        assert found[dirs["ckpts"]["dqn"]]["algo"] == "dqn"
        assert found[dirs["ckpts"]["ippo"]]["run"] == "ippo/run_s0"

    @pytest.mark.parametrize("bad", ["../evil.pt", "..\\evil.pt", "ippo/run_s0/config.yaml",
                                     "ippo/missing.pt", "C:/Windows/evil.pt"])
    def test_checkpoint_outside_runs_dir_is_refused(self, client, bad):
        r = client.post("/games", json={"agents": [{"type": "checkpoint", "checkpoint": bad}] + BASELINES[1:]})
        assert r.status_code == 422
        assert "Unknown checkpoint" in r.json()["detail"]

    def test_runs_listing(self, client):
        runs = {r["id"]: r for r in client.get("/runs").json()["runs"]}
        assert runs["ippo/run_s0"]["has_eval"] and runs["ippo/run_s0"]["checkpoints"] == ["last.pt"]
        assert runs["qmix/run_s0"]["algo"] == "qmix" and runs["qmix/run_s0"]["sharing"] == "team"
        assert runs["dqn/run_s0"]["total_decisions"] == 1000 and runs["dqn/run_s0"]["seed"] == 0


# ---------------------------------------------------------- game creation

class TestCreate:

    @pytest.mark.parametrize("body", [
        {"agents": BASELINES[:3]},
        {"agents": BASELINES + [{"type": "random"}]},
        {"agents": [{"type": "alphago"}] + BASELINES[1:]},
        {"agents": [{"type": "checkpoint"}] + BASELINES[1:]},
        {"agents": [{"type": "random", "checkpoint": "x.pt"}] + BASELINES[1:]},
        {"agents": BASELINES, "starting_player": 4},
        {"agents": BASELINES, "target_score": 0},
    ])
    def test_invalid_requests(self, client, body):
        assert client.post("/games", json=body).status_code == 422

    def test_seed_is_reported_when_random(self, client):
        g = client.post("/games", json={"agents": BASELINES}).json()
        assert isinstance(g["seed"], int)
        assert g["status"] == "paused" and g["turn"] == 0
        assert [a["seed"] for a in g["agents"]] == [g["seed"] * 10 + s for s in range(4)]

    def test_unknown_game(self, client):
        for path in ("/games/nope", "/games/nope/state", "/games/nope/history"):
            assert client.get(path).status_code == 404
        assert client.post("/games/nope/step").status_code == 404

    def test_game_limit(self, client):
        for _ in range(8):
            new_game(client)
        assert client.post("/games", json={"agents": BASELINES}).status_code == 429

    def test_delete(self, client):
        gid = new_game(client)
        assert client.delete(f"/games/{gid}").status_code == 204
        assert client.get(f"/games/{gid}").status_code == 404


# ------------------------------------------- the API plays the engine's game

class TestGameplay:

    def test_same_result_as_simulator(self, client):
        """API game == Simulator match with identically seeded agents."""
        names = ["heuristic", "greedy", "random", "greedy"]
        for seed in (3, 4):
            gid = new_game(client, [{"type": n} for n in names], seed=seed)
            play_out(client, gid)
            g = client.get(f"/games/{gid}").json()
            agents = [make_agent(n, s, seed=seed * 10 + s) for s, n in enumerate(names)]
            ref = Simulator().play_match(agents, seed=seed)
            assert g["status"] == "finished"
            assert g["winner"] == ref.winner
            assert g["match_scores"] == [ref.team0_score, ref.team1_score]
            assert g["turn"] == ref.total_moves and g["round"] == ref.rounds

    def test_events_replay_on_a_fresh_engine(self, client):
        """Every move event, replayed on an independent engine, gives the
        recorded state, captures and score changes."""
        gid = new_game(client, seed=5, starting_player=2)
        events = play_out(client, gid)
        engine = GameEngine(seed=5)
        engine.start_match(starting_player_id=2)
        turn = 0
        totals = [0, 0]
        for e in events:
            if e["type"] == "round_started":
                engine.start_round()
                assert e["state"] == {**full_snapshot(engine, turn), "view": "omniscient"}
            elif e["type"] == "move":
                obs = Observation.from_engine(engine)
                assert e["player_id"] == obs.player_id and e["team_id"] == obs.player_id % 2
                action = next(a for a in obs.legal_actions
                              if a.card.id == e["action"]["card"]["id"]
                              and card_ids(e["action"]["captured"]) == {c.id for c in a.captured})
                info = engine.step(action)
                turn += 1
                assert e["turn"] == turn
                assert e["cards_played"][0]["id"] == action.card.id
                assert card_ids(e["cards_captured"]) == {c.id for c in info["captured_cards"]}
                assert e["is_chkobba"] == info["is_chkobba"]
                assert e["state"] == {**full_snapshot(engine, turn), "view": "omniscient"}
                for t in (0, 1):
                    totals[t] += e["score_changes"]["match_points"][t]
                if e["round_over"]:
                    rs = e["score_changes"]["round_scores"]
                    assert [rs["0"]["total"], rs["1"]["total"]] == e["score_changes"]["match_points"]
        assert engine.match_over
        assert totals == [engine.match_scores[0], engine.match_scores[1]]
        assert events[-1]["type"] == "game_over" and events[-1]["winner"] == engine.winner

    def test_table_sweep_goes_to_last_capturer(self, client):
        gid = new_game(client, seed=6)
        for e in play_out(client, gid):
            if e["type"] != "move":
                continue
            if not e["round_over"]:
                assert e["table_sweep"] == []
            elif e["table_sweep"]:
                (sweep,) = e["table_sweep"]
                assert sweep["player_id"] == e["state"]["last_capture_player"]

    def test_chkobba_score_change_matches_counts(self, client):
        gid = new_game(client, seed=8)
        for e in play_out(client, gid):
            if e["type"] == "move":
                assert sum(e["score_changes"]["chkobbas"]) == int(e["is_chkobba"])
                if e["is_chkobba"]:
                    assert e["score_changes"]["chkobbas"][e["team_id"]] == 1

    def test_same_seed_same_history(self, client):
        a, b = new_game(client, seed=9), new_game(client, seed=9)
        ea = [{k: v for k, v in e.items() if k != "game_id"} for e in play_out(client, a)]
        eb = [{k: v for k, v in e.items() if k != "game_id"} for e in play_out(client, b)]
        assert ea == eb

    def test_round_end_waits_for_next_step(self, client):
        gid = new_game(client, seed=10)
        for _ in range(36):
            client.post(f"/games/{gid}/step")
        st = client.get(f"/games/{gid}/state").json()["state"]
        assert st["round_over"] and st["current_player"] is None and st["round_scores"] is not None
        (e,) = client.post(f"/games/{gid}/step").json()["events"]
        assert e["type"] == "round_started" and e["round"] == 2 and e["starting_player"] == 1

    def test_finished_game_rejects_steps(self, client):
        gid = new_game(client, seed=12)
        play_out(client, gid)
        assert client.post(f"/games/{gid}/step").status_code == 409
        assert client.post(f"/games/{gid}/resume").status_code == 409

    def test_history_paging(self, client):
        gid = new_game(client, seed=13)
        for _ in range(10):
            client.post(f"/games/{gid}/step")
        h = client.get(f"/games/{gid}/history", params={"since": 3, "limit": 4}).json()
        assert h["total"] == 11 and [e["seq"] for e in h["events"]] == [3, 4, 5, 6]
        assert "state" not in h["events"][0]
        h = client.get(f"/games/{gid}/history", params={"include_state": True}).json()
        assert all("state" in e for e in h["events"] if e["type"] == "move")


# ------------------------------------------------------ partial observability

def _hidden_card_ids(state_full: dict, seat: int | None) -> set[int]:
    return {c["id"] for s, hand in enumerate(state_full["hands"]) if s != seat for c in hand}


class TestPartialObservability:

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_views_do_not_depend_on_hidden_cards(self, seed):
        import random
        rng = random.Random(seed)
        engine = GameEngine(seed=seed)
        engine.start_match()
        for _ in range(rng.randrange(1, 30)):
            engine.step(rng.choice(engine.get_legal_actions()))
            if engine.round_over:
                break
        if engine.round_over:
            pytest.skip("round ended")
        for viewer in range(4):
            clone = hide_and_shuffle_unknown_cards(engine, viewer, seed=seed + 100)
            for view in (f"player_{viewer}", "spectator"):
                assert project(full_snapshot(engine, 0), view) == project(full_snapshot(clone, 0), view)

    def test_states_contain_no_foreign_cards(self, client):
        gid = new_game(client, seed=14)
        for _ in range(60):
            client.post(f"/games/{gid}/step")
            full = client.get(f"/games/{gid}/state", params={"view": "omniscient"}).json()["state"]
            for view in VIEWS[1:]:
                st = client.get(f"/games/{gid}/state", params={"view": view}).json()["state"]
                seat = int(view[-1]) if view.startswith("player_") else None
                text = json.dumps(st)
                assert "hands" not in st and "captured" not in st
                ids = _ids_in(st)
                assert not (ids & _hidden_card_ids(full, seat)), (view, text)
                if seat is None:
                    assert "hand" not in st and "legal_actions" not in st
                else:
                    assert card_ids(st["hand"]) == card_ids(full["hands"][seat])
                    if st["current_player"] != seat:
                        assert st["legal_actions"] == []
                    else:
                        assert st["legal_actions"] == full["legal_actions"]

    def test_event_streams_hide_other_players_decisions(self, client, dirs):
        agents = [{"type": "checkpoint", "checkpoint": dirs["ckpts"]["ippo"]}] * 4
        gid = new_game(client, agents, seed=15)
        for _ in range(12):
            client.post(f"/games/{gid}/step")
        for view in VIEWS:
            hist = client.get(f"/games/{gid}/history", params={"view": view, "include_state": True}).json()
            seat = int(view[-1]) if view.startswith("player_") else None
            for e in hist["events"]:
                if e["type"] != "move":
                    continue
                visible = view == "omniscient" or e["player_id"] == seat
                assert (e["decision"] is not None) == visible
                if view != "omniscient":
                    assert "hands" not in e["state"]
            decs = client.get(f"/games/{gid}/decisions", params={"view": view}).json()["decisions"]
            assert len(decs) == 12
            assert all((d["decision"] is not None) == (view == "omniscient" or d["player_id"] == seat)
                       for d in decs)

    def test_current_decision_only_for_the_player_to_move(self, client, dirs):
        agents = [{"type": "checkpoint", "checkpoint": dirs["ckpts"]["ippo"]}] * 4
        gid = new_game(client, agents, seed=16)
        mover = client.get(f"/games/{gid}/state").json()["state"]["current_player"]
        for view in VIEWS:
            r = client.get(f"/games/{gid}/decisions/current", params={"view": view})
            ok = view in ("omniscient", f"player_{mover}")
            assert r.status_code == (200 if ok else 403), view
        before = client.get(f"/games/{gid}/state", params={"view": "omniscient"}).json()
        client.get(f"/games/{gid}/decisions/current", params={"view": "omniscient"})
        assert client.get(f"/games/{gid}/state", params={"view": "omniscient"}).json() == before

    def test_omniscient_can_be_disabled(self, client):
        gid = new_game(client, allow_omniscient=False)
        assert client.get(f"/games/{gid}/state", params={"view": "omniscient"}).status_code == 403
        assert client.post(f"/games/{gid}/step", params={"view": "omniscient"}).status_code == 403
        assert client.get(f"/games/{gid}/state", params={"view": "player_0"}).status_code == 200
        assert client.get(f"/games/{gid}/state", params={"view": "player_9"}).status_code == 422


def _ids_in(obj) -> set[int]:
    """Every card id appearing anywhere in a JSON structure."""
    out = set()
    if isinstance(obj, dict):
        if {"id", "suit", "rank"} <= obj.keys():
            out.add(obj["id"])
        for v in obj.values():
            out |= _ids_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _ids_in(v)
    return out


# --------------------------------------------------------- decision info

class TestDecisionInfo:

    @pytest.mark.parametrize("algo, kind", [("ippo", "probabilities"), ("dqn", "q_values"),
                                            ("qmix", "q_values")])
    def test_trained_agents_expose_values(self, client, dirs, algo, kind):
        agents = [{"type": "checkpoint", "checkpoint": dirs["ckpts"][algo]}, BASELINES[1],
                  {"type": "checkpoint", "checkpoint": dirs["ckpts"][algo]}, BASELINES[3]]
        gid = new_game(client, agents, seed=17)
        events = [e for e in play_out(client, gid, max_steps=80) if e["type"] == "move"]
        for e in events:
            d = e["decision"]
            if e["player_id"] % 2 == 1:
                assert d["kind"] == "none" and all(a["value"] is None for a in d["actions"])
                continue
            assert d["kind"] == kind and d["details"]["algo"] == algo
            values = [a["value"] for a in d["actions"]]
            assert [a["index"] for a in d["actions"]] == list(range(len(values)))
            assert d["actions"][d["chosen_index"]]["label"] == e["action"]["label"]
            assert e["action"]["index"] == d["chosen_index"]
            # deterministic policies play the argmax
            assert values[d["chosen_index"]] == pytest.approx(max(values))
            if kind == "probabilities":
                assert sum(values) == pytest.approx(1.0, abs=1e-5)
                assert all(0.0 <= v <= 1.0 for v in values)

    def test_decision_info_does_not_change_play(self, dirs):
        """Stochastic policy: calling decision_info before every move gives
        the same moves as not calling it (no RNG consumed)."""
        from api.agent_factory import CheckpointStore
        ck = CheckpointStore(dirs["runs"]).load(dirs["ckpts"]["ippo"])

        def run(with_info: bool):
            engine = GameEngine(seed=21)
            engine.start_match()
            agents = [PolicyAgent(s, ck.policies[f"seat_{s}"], deterministic=False, seed=s) for s in range(4)]
            moves = []
            while not engine.round_over:
                obs = Observation.from_engine(engine)
                agent = agents[obs.player_id]
                if with_info:
                    agent.decision_info(obs)
                a = agent.select_action(obs)
                moves.append(a)
                engine.step(a)
            return moves

        assert run(True) == run(False)

    def test_baseline_agents_have_no_values(self):
        engine = GameEngine(seed=1)
        engine.start_match()
        obs = Observation.from_engine(engine)
        for name in ("random", "greedy", "heuristic"):
            assert make_agent(name, obs.player_id, seed=0).decision_info(obs) is None


# ------------------------------------------------------------- control

class TestControl:

    def test_resume_runs_to_the_end_and_pause_stops(self, client):
        gid = new_game(client, seed=18)
        assert client.post(f"/games/{gid}/resume", json={"delay_ms": 5}).json()["status"] == "running"
        assert client.post(f"/games/{gid}/step").status_code == 409       # no manual step while running
        time.sleep(0.2)
        paused = client.post(f"/games/{gid}/pause").json()
        assert paused["status"] == "paused" and paused["turn"] > 0
        time.sleep(0.1)
        assert client.get(f"/games/{gid}").json()["turn"] == paused["turn"]
        client.post(f"/games/{gid}/resume", json={"delay_ms": 0})
        deadline = time.time() + 60
        while client.get(f"/games/{gid}").json()["status"] == "running" and time.time() < deadline:
            time.sleep(0.05)
        g = client.get(f"/games/{gid}").json()
        assert g["status"] == "finished" and g["winner"] in (0, 1)
        types = [e["type"] for e in client.get(f"/games/{gid}/history").json()["events"]]
        assert types.count("status") == 3 and types[-1] == "game_over"

    def test_autoplay_matches_manual_stepping(self, client):
        a, b = new_game(client, seed=19), new_game(client, seed=19)
        manual = play_out(client, a)
        client.post(f"/games/{b}/resume", json={"delay_ms": 0})
        while client.get(f"/games/{b}").json()["status"] == "running":
            time.sleep(0.05)
        auto = client.get(f"/games/{b}/history", params={"view": "omniscient", "include_state": True}).json()
        auto_moves = [{k: v for k, v in e.items() if k not in ("game_id", "seq")}
                      for e in auto["events"] if e["type"] == "move"]
        man_moves = [{k: v for k, v in e.items() if k not in ("game_id", "seq")}
                     for e in manual if e["type"] == "move"]
        assert auto_moves == man_moves

    def test_replace_agent(self, client, dirs):
        gid = new_game(client, seed=20)
        r = client.put(f"/games/{gid}/agents/1", json={"type": "checkpoint", "checkpoint": dirs["ckpts"]["dqn"],
                                                       "label": "dqn-test"})
        assert r.status_code == 200 and r.json()["agents"][1]["algo"] == "dqn"
        moves = [e for e in play_out(client, gid, max_steps=4) if e["type"] == "move"]
        assert moves[1]["agent"] == "dqn-test" and moves[1]["decision"]["kind"] == "q_values"
        assert client.put(f"/games/{gid}/agents/7", json={"type": "random"}).status_code == 422
        client.post(f"/games/{gid}/resume", json={"delay_ms": 1000})
        assert client.put(f"/games/{gid}/agents/1", json={"type": "random"}).status_code == 409
        client.post(f"/games/{gid}/pause")

    def test_rejected_step_leaves_engine_unchanged(self, client):
        gid = new_game(client, seed=22)
        game = client.app.state.manager.get(gid)
        client.post(f"/games/{gid}/resume", json={"delay_ms": 60_000})
        time.sleep(0.05)
        before = snapshot(game.session.engine)
        assert client.post(f"/games/{gid}/step").status_code == 409
        assert snapshot(game.session.engine) == before
        client.post(f"/games/{gid}/pause")

    def test_engine_error_ends_game_cleanly(self, client):
        """E.g. open bug B5 (round without capture raises RuntimeError)."""
        gid = new_game(client, seed=23)
        session = client.app.state.manager.get(gid).session

        def boom(action):
            raise RuntimeError("No player has captured cards")
        session.engine.step = boom
        (e,) = client.post(f"/games/{gid}/step").json()["events"]
        assert e["type"] == "error" and "No player has captured" in e["message"]
        g = client.get(f"/games/{gid}").json()
        assert g["status"] == "error" and g["error"]
        assert client.post(f"/games/{gid}/step").status_code == 409

    def test_agent_exception_ends_game_cleanly(self, client):
        gid = new_game(client, seed=24)
        session = client.app.state.manager.get(gid).session

        def broken(obs):
            raise ValueError("bad network")
        session.agents[session.engine.current_player_id].select_action = broken
        (e,) = client.post(f"/games/{gid}/step").json()["events"]
        assert e["type"] == "error" and "bad network" in e["message"]


# ------------------------------------------------------------ websocket

class TestWebSocket:

    def test_stream_and_commands(self, client, dirs):
        agents = [{"type": "checkpoint", "checkpoint": dirs["ckpts"]["ippo"]}] * 4
        gid = new_game(client, agents, seed=25)
        with client.websocket_connect(f"/games/{gid}/ws?view=player_2") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and hello["state"]["seat"] == 2
            assert "hands" not in hello["state"]
            seen = []
            for _ in range(6):
                ws.send_json({"command": "step"})
                e = ws.receive_json()
                assert e["type"] == "move"
                assert (e["decision"] is not None) == (e["player_id"] == 2)
                assert "hands" not in e["state"]
                seen.append(e["player_id"])
            assert 2 in seen
            ws.send_json({"command": "fly"})
            assert ws.receive_json()["type"] == "command_error"
            ws.send_json({"command": "state"})
            assert ws.receive_json()["type"] == "state"

    def test_spectator_receives_http_steps_and_replay(self, client):
        gid = new_game(client, seed=26)
        client.post(f"/games/{gid}/step")
        with client.websocket_connect(f"/games/{gid}/ws?view=spectator&since=0") as ws:
            assert ws.receive_json()["type"] == "hello"
            assert [ws.receive_json()["type"] for _ in range(2)] == ["game_started", "move"]
            client.post(f"/games/{gid}/step")
            e = ws.receive_json()
            assert e["type"] == "move" and e["decision"] is None and "hand" not in e["state"]

    def test_autoplay_is_streamed(self, client):
        gid = new_game(client, seed=27)
        with client.websocket_connect(f"/games/{gid}/ws?view=omniscient") as ws:
            ws.receive_json()
            ws.send_json({"command": "resume", "delay_ms": 0})
            types = []
            while not types or types[-1] != "game_over":
                types.append(ws.receive_json()["type"])
            assert types[0] == "status" and "round_started" in types

    def test_refused_connections(self, client):
        from starlette.websockets import WebSocketDisconnect
        gid = new_game(client, allow_omniscient=False)
        for url in ("/games/nope/ws", f"/games/{gid}/ws?view=omniscient", f"/games/{gid}/ws?view=god"):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(url) as ws:
                    ws.receive_json()

    def test_delete_closes_socket(self, client):
        from starlette.websockets import WebSocketDisconnect
        gid = new_game(client, seed=28)
        with client.websocket_connect(f"/games/{gid}/ws") as ws:
            ws.receive_json()
            client.delete(f"/games/{gid}")
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


# -------------------------------------------------------------- results

class TestResults:

    def test_list_and_load(self, client):
        listed = {r["id"]: r for r in client.get("/results").json()["results"]}
        assert listed["results/baselines"]["kind"] == "benchmark"
        r = client.get("/results/results/baselines").json()
        assert r["pairings"][0]["a_win_rate"] == 0.98

    @pytest.mark.parametrize("rid", ["results/../secret", "secret", "runs/../../secret", "results/nothing"])
    def test_unknown_or_escaping_ids(self, client, rid):
        assert client.get(f"/results/{rid}").status_code == 404

    def test_run_evaluations_skip_partial_line(self, client):
        r = client.get("/runs/ippo/run_s0/evaluations").json()
        assert [e["update"] for e in r["evaluations"]] == [1]
        assert client.get("/runs/dqn/run_s0/evaluations").status_code == 404
        assert client.get("/runs/../evaluations").status_code == 404


# ---------------------------------------------------- real server (uvicorn)

class TestRealServer:
    """TestClient bypasses uvicorn, so it cannot notice a missing WebSocket
    library (regression: /ws answered 404 under `python -m api`)."""

    def test_websocket_library_installed(self):
        from api.__main__ import websocket_library
        assert websocket_library() is not None

    def test_websocket_over_uvicorn(self, dirs):
        import asyncio
        import socket
        import threading

        import uvicorn
        import websockets

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app = create_app(Settings(runs_dir=dirs["runs"], results_dir=dirs["results"]))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = time.time() + 20
            while not server.started and time.time() < deadline:
                time.sleep(0.05)
            assert server.started
            from api.schemas import CreateGameRequest
            gid = app.state.manager.create(CreateGameRequest(agents=BASELINES, seed=31)).game_id

            async def talk():
                async with websockets.connect(f"ws://127.0.0.1:{port}/games/{gid}/ws?view=player_0") as ws:
                    hello = json.loads(await ws.recv())
                    await ws.send(json.dumps({"command": "step"}))
                    event = json.loads(await asyncio.wait_for(ws.recv(), 10))
                    return hello, event

            hello, event = asyncio.run(talk())
            assert hello["type"] == "hello" and hello["state"]["seat"] == 0
            assert event["type"] == "move"
        finally:
            server.should_exit = True
            thread.join(10)
