"""Evaluation of trained policies against baselines and other trained policies.

Kept separate from training: fresh Simulator matches on the held-out deal
seeds (EXPERIMENT_PROTOCOL.md), deterministic (argmax) policies, no
gradients, nothing written to buffers. Matches are full games to the
target score, in the same duplicate format as `evaluation/benchmark.py`
(each deal twice, teams swapped), summarised by the same code.

Opponent specs:
    "random" | "greedy" | "heuristic"       a baseline agent
    "<label>=<path/to/checkpoint.pt>"       a trained policy (e.g. IPPO)

Policies trained on single-round episodes never saw match scores, so those
features are zeroed (`zero_match_scores`) when they play full matches.
"""

from __future__ import annotations

from multiprocessing import Pool

import torch

from agents import AGENT_REGISTRY, make_agent
from evaluation.benchmark import play_match_row, summarise
from marl.core.config import TrainConfig
from marl.evaluation.policy_agent import policy_agent_factory


def parse_opponent(spec: str) -> tuple[str, str | None]:
    """→ (label, checkpoint path or None for a baseline)."""
    if spec in AGENT_REGISTRY:
        return spec, None
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    raise ValueError(f"Opponent must be a baseline name or label=checkpoint.pt, got {spec!r}")


def checkpoint_factory(path: str, name: str, cache: dict | None = None, deterministic: bool = True):
    from marl.cli.common import load_policies_from_checkpoint
    if cache is not None and path in cache:
        policies, cfg = cache[path]
    else:
        policies, cfg = load_policies_from_checkpoint(path)
        if cache is not None:
            cache[path] = (policies, cfg)
    return policy_agent_factory(policies, cfg.seats.sharing, name, cfg.env.target_score,
                                cfg.env.episode_mode == "round", deterministic=deterministic)


def opponent_factory(spec: str, cache: dict | None = None):
    label, path = parse_opponent(spec)
    if path is None:
        return label, (lambda seat: make_agent(label, seat))
    return label, checkpoint_factory(path, label, cache)


def evaluate(policies, cfg: TrainConfig, opponents: list[str], deals: int,
             seed_start: int | None = None, name: str = "learner") -> dict:
    """In-process evaluation; returns {opponent label: benchmark summary}."""
    seed_start = cfg.eval.seed_start if seed_start is None else seed_start
    make_learner = policy_agent_factory(policies, cfg.seats.sharing, name,
                                        cfg.env.target_score, cfg.env.episode_mode == "round")
    for p in policies.values():
        p.eval()
    results = {}
    for spec in opponents:
        label, make_opp = opponent_factory(spec)
        rows = [
            play_match_row(make_learner, make_opp, name, label, deal, a_team,
                           cfg.env.target_score, cfg.env.max_rounds)
            for deal in range(seed_start, seed_start + deals)
            for a_team in (0, 1)
        ]
        results[label] = summarise(rows)
    return results


def compact_result(summaries: dict) -> dict:
    return {
        opp: {
            "win_rate": s["a_win_rate"],
            "ci95": s["a_win_rate_ci95"],
            "avg_score_diff": s["avg_score_diff"],
            "avg_score_diff_ci95": s["avg_score_diff_ci95"],
            "draw_rate": s["draw_rate"],
            "illegal_actions": s["illegal_actions_a"],
            "matches": s["matches"],
        }
        for opp, s in summaries.items()
    }


# ---------------------------------------------------------------------------
# Multiprocess evaluation of a saved checkpoint
# ---------------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(checkpoint_path: str, name: str):
    torch.set_num_threads(1)
    _WORKER["cache"] = {}
    _WORKER["learner"] = checkpoint_factory(checkpoint_path, name, _WORKER["cache"])
    _WORKER["opponents"] = {}


def _play(task):
    spec, deal, a_team, name, target, max_rounds = task
    if spec not in _WORKER["opponents"]:
        _WORKER["opponents"][spec] = opponent_factory(spec, _WORKER["cache"])
    label, make_opp = _WORKER["opponents"][spec]
    return play_match_row(_WORKER["learner"], make_opp, name, label, deal, a_team, target, max_rounds)


def evaluate_checkpoint(checkpoint_path: str, opponents: list[str], deals: int,
                        seed_start: int, workers: int, name: str = "learner",
                        target_score: int = 21, max_rounds: int = 200) -> tuple[dict, list[dict]]:
    tasks = [(spec, deal, a_team, name, target_score, max_rounds) for spec in opponents
             for deal in range(seed_start, seed_start + deals) for a_team in (0, 1)]
    with Pool(workers, initializer=_init_worker, initargs=(str(checkpoint_path), name)) as pool:
        rows = pool.map(_play, tasks, chunksize=max(1, len(tasks) // (workers * 8)))
    labels = [parse_opponent(s)[0] for s in opponents]
    summaries = {label: summarise([r for r in rows if r["agent_b"] == label]) for label in labels}
    return summaries, rows
