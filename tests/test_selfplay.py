"""Self-play framework tests: ratings, sampling strategies, versioned pool,
matchmaking/seat assignment, tracking, trainer integration, tournament."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marl.cli import tournament
from marl.cli.common import load_policies_from_checkpoint
from marl.core.config import TrainConfig, from_dict
from marl.envs.seats import SeatSampler
from marl.evaluation.policy_agent import PolicyAgent
from marl.selfplay.pool import OpponentPool
from marl.selfplay.ratings import bradley_terry, elo_update, expected_score
from marl.selfplay.strategies import sampling_weights
from marl.training.trainer import Trainer


def tiny(**over) -> TrainConfig:
    data = {
        "algo": "mappo", "seed": 0, "total_decisions": 1536, "decisions_per_update": 256,
        "torch_threads": 1, "env": {"num_envs": 3},
        "model": {"hidden": 32, "layers": 1, "candidate_hidden": 16},
        "ppo": {"update_epochs": 1, "minibatch_size": 128, "value_norm": True},
        "seats": {"sharing": "shared", "opponent_mix": {"pool": 1.0}},
        "selfplay": {"strategy": "uniform", "snapshot_every": 2, "eval_history": 2},
        "eval": {"every_updates": 3, "deals": 1, "opponents": ["random"], "best_metric": "random"},
        "checkpoint": {"every_updates": 3, "keep_last": 1},
    }
    for k, v in over.items():
        node = data
        *parents, last = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = v
    return from_dict(TrainConfig, data).validate()


def entry(version, kind="snapshot", p=0.5):
    return SimpleNamespace(version=version, kind=kind, p_win=p)


# =========================================================================
# Ratings
# =========================================================================

class TestRatings:

    def test_elo(self):
        assert expected_score(1500, 1500) == 0.5
        assert np.isclose(expected_score(1600, 1400) + expected_score(1400, 1600), 1.0)
        a, b = elo_update(1500, 1500, 1.0, k=16)
        assert a == 1508 and b == 1492

    def test_bradley_terry_orders_players(self):
        # A beats B 80%, B beats C 80%, A beats C 95%
        w = np.array([[0, 80, 95], [20, 0, 80], [5, 20, 0]], float)
        r = bradley_terry(w)
        assert r[0] > r[1] > r[2] and np.isclose(r.mean(), 1500)
        assert 200 < r[0] - r[1] < 300            # 80% ≈ +241 Elo

    def test_bradley_terry_finite_for_undefeated(self):
        r = bradley_terry(np.array([[0, 10], [0, 0]], float))
        assert np.all(np.isfinite(r)) and r[0] > r[1]


# =========================================================================
# Sampling strategies
# =========================================================================

class TestStrategies:

    def test_uniform_and_latest(self):
        es = [entry(0), entry(1), entry(-1, "baseline"), entry(2)]
        np.testing.assert_allclose(sampling_weights("uniform", es), 0.25)
        np.testing.assert_array_equal(sampling_weights("latest", es), [0, 0, 0, 1])

    def test_recency_decays_with_age(self):
        w = sampling_weights("recency", [entry(0), entry(1), entry(2)], recency_decay=0.5)
        np.testing.assert_allclose(w, np.array([0.25, 0.5, 1.0]) / 1.75)

    def test_pfsp(self):
        es = [entry(0, p=0.9), entry(1, p=0.5), entry(2, p=0.1)]
        hard = sampling_weights("pfsp_hard", es)
        var = sampling_weights("pfsp_var", es)
        assert hard[2] > hard[1] > hard[0]                     # focus on opponents we lose to
        assert var[1] > var[0] and np.isclose(var[0], var[2])  # focus on even matches
        assert np.all(hard > 0)                                # nobody starved

    def test_errors(self):
        with pytest.raises(ValueError):
            sampling_weights("uniform", [])
        with pytest.raises(ValueError):
            sampling_weights("best", [entry(0)])


# =========================================================================
# Opponent pool
# =========================================================================

def fake_snapshot(pool, update):
    from marl.algorithms import make_algorithm
    from marl.core.config import to_dict
    cfg = tiny()
    algo = make_algorithm(cfg)
    return pool.add_snapshot(algo.state_dict(), to_dict(cfg), algo.name, update, update * 100)


class TestPool:

    def test_versioned_immutable_snapshots(self, tmp_path):
        pool = OpponentPool(tmp_path)
        e0, e1 = fake_snapshot(pool, 0), fake_snapshot(pool, 10)
        assert (e0.id, e1.id) == ("v000", "v001")
        assert e1.path.endswith("v001_u00010.pt") and e1.created_update == 10
        policies, cfg = load_policies_from_checkpoint(e1.path)
        assert list(policies) == ["main"] and cfg.algo == "mappo"
        pool.next_version = 1                                   # simulate a clash
        with pytest.raises(FileExistsError):
            fake_snapshot(pool, 10)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert [e["id"] for e in manifest["entries"]] == ["v000", "v001"]

    def test_retirement_keeps_first_and_files(self, tmp_path):
        pool = OpponentPool(tmp_path, max_snapshots=2, keep_first=True)
        for u in range(5):
            fake_snapshot(pool, u)
        active = [e.id for e in pool.active()]
        assert active == ["v000", "v004"]                     # window of 2, first kept
        assert [e.id for e in pool.entries if e.retired] == ["v001", "v002", "v003"]
        assert all((tmp_path / f"{e.id}_u{e.created_update:05d}.pt").exists() for e in pool.entries)

    def test_record_and_results_log(self, tmp_path):
        pool = OpponentPool(tmp_path)
        pool.add_baseline("random")
        for r in (0.4, -0.2, 0.0, 0.6):
            pool.record("random", r, update=3)
        e = pool.get("random")
        assert (e.games, e.learner_wins, e.ties, e.learner_losses) == (4, 2, 1, 1)
        assert np.isclose(e.point_diff_sum, 0.8) and e.p_win != 0.5
        assert pool.learner_elo > 1500 > e.elo
        pool.flush_results(update=3, decisions=999)
        row = json.loads((tmp_path / "results.jsonl").read_text().splitlines()[0])
        assert row["learner_update"] == 3 and row["opponent"] == "random" and row["games"] == 4

    def test_state_round_trip(self, tmp_path):
        pool = OpponentPool(tmp_path)
        pool.add_baseline("greedy")
        fake_snapshot(pool, 0)
        pool.record("v000", 1.0, 1)
        other = OpponentPool(tmp_path / "x")
        other.load_state_dict(pool.state_dict())
        assert other.state_dict() == pool.state_dict()

    def test_duplicate_entry(self, tmp_path):
        pool = OpponentPool(tmp_path)
        pool.add_baseline("random")
        with pytest.raises(ValueError):
            pool.add_baseline("random")


# =========================================================================
# Matchmaking and seat assignment
# =========================================================================

class TestMatchmaking:

    def test_pool_lineups(self, tmp_path):
        pool = OpponentPool(tmp_path, strategy="uniform")
        pool.add_baseline("greedy")
        fake_snapshot(pool, 0)
        sampler = SeatSampler("shared", {"pool": 1.0}, seed=0, pool=pool)
        teams, opponents = set(), set()
        for _ in range(40):
            lu = sampler.sample()
            assert lu.from_pool and len(lu.learner_seats) == 2           # learner controls ONE team
            assert lu.learner_seats in ((0, 2), (1, 3))
            assert set(lu.baselines) == {0, 1, 2, 3} - set(lu.learner_seats)
            teams.add(lu.learner_seats)
            opponents.add(lu.opponent)
            if lu.opponent == "v000":
                assert all(isinstance(a, PolicyAgent) for a in lu.baselines.values())
        assert teams == {(0, 2), (1, 3)} and opponents == {"greedy", "v000"}

    def test_pool_required(self):
        with pytest.raises(ValueError):
            SeatSampler("shared", {"pool": 1.0}, seed=0)


# =========================================================================
# Trainer integration: controlled self-play
# =========================================================================

class TestTrainerIntegration:

    def test_snapshots_tracking_and_historical_eval(self, tmp_path):
        t = Trainer(tiny(), run_dir=tmp_path, echo=False)
        t.train()
        pool_dir = tmp_path / "pool"
        ids = [e.id for e in t.pool.entries]
        assert ids[0] == "v000" and len(ids) == 1 + t.update // 2
        rows = [json.loads(l) for l in (pool_dir / "results.jsonl").read_text().splitlines()]
        assert {r["learner_update"] for r in rows} == set(range(1, t.update + 1))
        for r in rows:                         # opponent always an older, identified version
            opp = t.pool.get(r["opponent"])
            assert opp.created_update < r["learner_update"]
        evals = [json.loads(l) for l in (tmp_path / "eval.jsonl").read_text().splitlines()]
        assert any(k.startswith("v0") for k in evals[-1]["opponents"])

    def test_frozen_opponents_never_change(self, tmp_path):
        t = Trainer(tiny(), run_dir=tmp_path, echo=False)
        t.train()
        v0 = t.pool.get("v000")
        payload = torch.load(v0.path, weights_only=False)
        learner = t.algo.policies()["main"].state_dict()
        snap = payload["algo"]["policies"]["main"]
        assert not all(torch.equal(learner[k], snap[k]) for k in snap if k.startswith("actor"))
        # the file still holds the initial policy: reload equals itself bit for bit
        again, _ = load_policies_from_checkpoint(v0.path)
        assert all(torch.equal(again["main"].state_dict()[k], snap[k]) for k in snap)

    def test_resume_restores_pool(self, tmp_path):
        a = Trainer(tiny(), run_dir=tmp_path, echo=False)
        a.train(stop_after_updates=3)
        b = Trainer(tiny(), run_dir=tmp_path, echo=False)
        b.load(tmp_path / "checkpoints" / "last.pt")
        assert [e.id for e in b.pool.entries] == [e.id for e in a.pool.entries]
        assert b.pool.next_version == a.pool.next_version

    @pytest.mark.parametrize("mix", [{"random": 1.0}, {"heuristic": 1.0}, {"self": 1.0}])
    def test_other_training_regimes_have_no_pool(self, tmp_path, mix):
        t = Trainer(tiny(**{"seats.opponent_mix": mix, "total_decisions": 300}), run_dir=tmp_path, echo=False)
        assert t.pool is None
        t.train()

    def test_cross_algorithm_checkpoint_in_pool(self, tmp_path):
        Trainer(tiny(algo="ippo", **{"seats.sharing": "independent", "seats.opponent_mix": {"self": 1.0},
                                      "ppo.value_norm": False, "total_decisions": 300}),
                run_dir=tmp_path / "ippo", echo=False).train()
        ck = str(tmp_path / "ippo" / "checkpoints" / "last.pt")
        t = Trainer(tiny(**{"selfplay.checkpoints": {"ippo": ck}, "total_decisions": 600}),
                    run_dir=tmp_path / "mappo", echo=False)
        t.train()
        assert t.pool.get("ippo").games > 0


# =========================================================================
# Tournament (cross-play)
# =========================================================================

class TestTournament:

    def test_round_robin(self, tmp_path):
        t = Trainer(tiny(total_decisions=600), run_dir=tmp_path / "run", echo=False)
        t.train()
        specs = ["random", "greedy"] + tournament.pool_entries(tmp_path / "run", every=1)
        res = tournament.run_tournament(specs, deals=2, seed_start=1_000_000, workers=1)
        n = len(specs)
        m = np.array([[np.nan if x is None else x for x in row] for row in res["win_rate_matrix"]])
        assert m.shape == (n, n) and res["illegal_actions"] == 0
        off = ~np.eye(n, dtype=bool)
        np.testing.assert_allclose(m[off] + m.T[off], 1.0)                # zero-sum matrix
        assert res["matches"] == n * (n - 1) // 2 * 4
        assert set(res["ratings"]) == set(res["labels"])
