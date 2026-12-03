"""evaluation/visualize.py: figures are built only from recorded files."""

import json

import pytest
import yaml

from evaluation import visualize as viz


def _run(root, algo, name, seed, sharing, evals, metrics, budget=1000):
    d = root / algo / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(
        {"algo": algo, "seed": seed, "total_decisions": budget, "seats": {"sharing": sharing}}), encoding="utf-8")
    if evals is not None:
        (d / "eval.jsonl").write_text("\n".join(json.dumps(e) for e in evals) + "\n", encoding="utf-8")
    if metrics is not None:
        (d / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in metrics) + "\n", encoding="utf-8")
    return d


def _eval(decisions, greedy):
    return {"update": decisions // 100, "decisions": decisions,
            "opponents": {"greedy": {"win_rate": greedy, "ci95": [0, 1], "matches": 100}}}


def _metric(decisions, entropy):
    return {"update": decisions // 100, "decisions": decisions, "time_s": decisions / 10,
            "train_main/entropy": entropy, "train_main/approx_kl": 1e-3,
            "train_main/explained_var": 0.4, "train_main/clip_frac": 0.05}


SUMMARY = {"run": {"args": {"deals": 10, "seed_start": 1_000_000}}, "pairings": [
    {"agent_a": "greedy", "agent_b": "greedy", "matches": 20, "a_win_rate": 0.5, "a_win_rate_ci95": [0.3, 0.7]},
    {"agent_a": "greedy", "agent_b": "heuristic", "matches": 20, "a_win_rate": 0.35, "a_win_rate_ci95": [0.2, 0.55]},
    {"agent_a": "random", "agent_b": "greedy", "matches": 20, "a_win_rate": 0.05, "a_win_rate_ci95": [0.01, 0.2]},
]}


def test_variant_separates_mappo_with_independent_actors():
    assert viz.variant_of("mappo", "shared") == "mappo"
    assert viz.variant_of("mappo", "independent") == "mappo-indep"
    assert viz.variant_of("ippo", "independent") == "ippo"


def test_read_jsonl_skips_partial_last_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": ', encoding="utf-8")
    assert viz.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert viz.read_jsonl(tmp_path / "missing.jsonl") == []


def test_baseline_win_rates_read_both_orientations_and_skip_mirrors():
    refs = viz.baseline_win_rates(SUMMARY, "greedy")
    assert set(refs) == {"heuristic", "random"}
    assert refs["heuristic"][0] == pytest.approx(0.65)
    assert refs["heuristic"][1] == pytest.approx((0.45, 0.8))
    assert refs["random"][0] == pytest.approx(0.05)


def test_make_figures_uses_only_recorded_data(tmp_path):
    runs, results, out = tmp_path / "runs", tmp_path / "results", tmp_path / "fig"
    _run(runs, "mappo", "main_s0", 0, "shared", [_eval(500, 0.4), _eval(1000, 0.5)],
         [_metric(500, 0.6), _metric(1000, 0.5)])
    _run(runs, "mappo", "indep_s0", 0, "independent", [_eval(500, 0.3)], [_metric(500, 0.6)])
    _run(runs, "dqn", "main_s0", 0, "independent", None, [{"update": 1, "decisions": 50, "time_s": 1.0}])
    (results / "baselines").mkdir(parents=True)
    (results / "baselines" / "summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")

    m = viz.make_figures(runs, results, out)

    for name in ("baselines.png", "learning_curves_vs_greedy.png", "ppo_diagnostics.png", "figures.json"):
        assert (out / name).stat().st_size > 0
    curves = m["figures"]["learning_curves_vs_greedy.png"]
    assert set(curves["panels"]) == {"mappo", "mappo-indep"}
    assert curves["panels"]["mappo"][0]["points"] == 2
    assert curves["missing"] == ["dqn"]                         # a run without evaluations is not drawn
    assert "learning_curves_vs_random.png" not in m["figures"]  # no data against random
    progress = {r["run"]: r for r in m["run_progress"]}
    assert progress["dqn/main_s0"]["decisions"] == 50
    assert progress["dqn/main_s0"]["evaluations"] == 0


def test_make_figures_with_no_runs(tmp_path):
    m = viz.make_figures(tmp_path / "none", tmp_path / "none", tmp_path / "fig")
    assert m["figures"] == {}
    assert m["run_progress"] == []
