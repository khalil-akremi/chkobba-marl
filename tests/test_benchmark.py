"""Tests for the baseline benchmark, statistics helpers and Simulator additions."""

import csv
import json
from math import isclose

import pytest

from agents import GreedyAgent, HeuristicAgent, RandomAgent
from agents.base_agent import BaseAgent
from evaluation import benchmark
from evaluation.simulator import Simulator
from evaluation.stats import mean_interval, wilson_interval
from game.action import Action
from game.card import Card, Rank, Suit


class IllegalAgent(BaseAgent):
    """Always plays a card it does not hold (to test illegal-action handling)."""

    def select_action(self, observation):
        hand = set(observation.hand)
        return Action(next(Card(s, r) for s in Suit for r in Rank if Card(s, r) not in hand))


def lineup(team0_cls, team1_cls):
    return [(team0_cls if i % 2 == 0 else team1_cls)(i, seed=i) for i in range(4)]


class TestSimulatorAdditions:

    def test_raise_policy_is_default(self):
        with pytest.raises(ValueError):
            Simulator().play_match(lineup(IllegalAgent, RandomAgent), seed=0)

    def test_fallback_policy_counts_illegal_actions(self):
        r = Simulator(illegal_action_policy="fallback").play_match(lineup(IllegalAgent, RandomAgent), seed=0)
        assert r.team0_illegal_actions == r.total_moves // 2
        assert r.team1_illegal_actions == 0

    def test_invalid_policy(self):
        with pytest.raises(ValueError):
            Simulator(illegal_action_policy="ignore")

    def test_category_points_add_up(self):
        r = Simulator().play_match(lineup(GreedyAgent, RandomAgent), seed=2)
        assert sum(r.team0_category_points) == r.team0_score
        assert sum(r.team1_category_points) == r.team1_score
        assert r.team0_category_points[4] == r.team0_chkobbas
        assert len(r.round_point_diffs) == r.rounds
        assert sum(r.round_point_diffs) == r.team0_score - r.team1_score


class TestStats:

    def test_wilson(self):
        lo, hi = wilson_interval(50, 100)
        assert isclose(lo + hi, 1.0) and 0.39 < lo < 0.41
        assert wilson_interval(0, 10)[0] == 0.0
        assert wilson_interval(10, 10)[1] == 1.0
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_mean_interval(self):
        m, lo, hi = mean_interval([1.0, 2.0, 3.0])
        assert m == 2.0 and lo < 2.0 < hi
        assert mean_interval([4.0]) == (4.0, 4.0, 4.0)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    summaries = benchmark.main([
        "--agents", "random", "greedy", "--deals", "3", "--workers", "1",
        "--out", str(out),
    ])
    return out, summaries


class TestBenchmark:

    def test_output_files(self, run):
        out, summaries = run
        for name in ("matches.csv", "summary.json", "summary.csv", "summary.md"):
            assert (out / name).exists()
        with open(out / "matches.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3 * 3 * 2          # 3 pairings × 3 deals × 2 seatings
        data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert data["run"]["args"]["deals"] == 3
        assert [(p["agent_a"], p["agent_b"]) for p in data["pairings"]] == [
            ("random", "random"), ("random", "greedy"), ("greedy", "greedy")]

    def test_summary_consistency(self, run):
        _, summaries = run
        for s in summaries:
            assert s["matches"] == 6 and s["deals"] == 3
            assert isclose(s["a_win_rate"] + s["b_win_rate"] + s["draw_rate"], 1.0)
            assert s["illegal_actions_a"] == s["illegal_actions_b"] == 0
            assert isclose(s["avg_final_score_a"] - s["avg_final_score_b"], s["avg_score_diff"])
            assert s["avg_moves_per_match"] == 36 * s["avg_rounds_per_match"]
            lo, hi = s["a_win_rate_ci95"]
            assert lo <= s["a_win_rate"] <= hi
            assert isclose(s["a_round_win_rate"] + s["b_round_win_rate"] + s["round_tie_rate"], 1.0)
            assert s["mirror"] == (s["agent_a"] == s["agent_b"])
            assert s["unique_matches"] == (3 if s["mirror"] else 6)
            if s["mirror"]:
                assert s["a_win_rate"] == s["b_win_rate"] and s["avg_score_diff"] == 0

    def test_duplicate_format_swaps_teams_on_same_deal(self):
        rows = [benchmark.play_one(("greedy", "random", 5, team, 21, 200)) for team in (0, 1)]
        assert [r["a_team"] for r in rows] == [0, 1]
        assert rows[0]["deal_seed"] == rows[1]["deal_seed"]

    def test_play_one_is_deterministic(self):
        task = ("heuristic", "greedy", 9, 1, 21, 200)
        assert benchmark.play_one(task) == benchmark.play_one(task)

    def test_symmetric_pairing_rows_are_mirror_images(self):
        # Same agent type on both teams: the two seatings are the same game
        # with labels swapped.
        a, b = (benchmark.play_one(("greedy", "greedy", 4, t, 21, 200)) for t in (0, 1))
        assert a["winner_team"] == b["winner_team"]
        assert a["score_diff"] == -b["score_diff"]


class TestStrengthRegression:
    """Deterministic (seeded) strength checks so a broken heuristic is noticed.

    Not statistical claims — see results/baselines for the full benchmark.
    """

    def _win_rate(self, a, b, deals):
        wins = 0
        for deal in range(deals):
            for a_team in (0, 1):
                row = benchmark.play_one((a, b, 2_000_000 + deal, a_team, 21, 200))
                wins += row["winner"] == "A"
        return wins / (2 * deals)

    def test_greedy_beats_random(self):
        assert self._win_rate("greedy", "random", 25) >= 0.75

    def test_heuristic_beats_random(self):
        assert self._win_rate("heuristic", "random", 25) >= 0.75

    def test_heuristic_beats_greedy(self):
        assert self._win_rate("heuristic", "greedy", 40) > 0.5
