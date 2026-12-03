"""Compare groups of trained runs (multiple seeds) against baselines and each other.

    python -m marl.cli.compare \
        --group ippo="runs/ippo/main_s*" --group mappo="runs/mappo/main_s*" \
        --opponents random greedy heuristic --cross mappo:ippo \
        --deals 500 --cross-deals 300 --out results/phase4

* Every run is evaluated from its FINAL checkpoint (`checkpoints/last.pt`).
  `best.pt` is not used: it was selected on evaluation games, which would
  bias the reported numbers upward.
* Matches: full games to 21, duplicate format (each deal twice, teams
  swapped), held-out deal seeds, deterministic (argmax) policies.
* `--cross A:B` plays every run of group A against every run of group B.
* Aggregation across seeds: mean and standard deviation of the per-seed win
  rates (each seed is one independent training run), plus the pooled win
  rate with a Wilson interval over all matches.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time
from pathlib import Path

from evaluation.benchmark import DEFAULT_SEED_START
from evaluation.stats import wilson_interval
from marl.evaluation.evaluator import evaluate_checkpoint


def resolve_groups(specs: list[str]) -> dict[str, list[Path]]:
    groups = {}
    for spec in specs:
        name, pattern = spec.split("=", 1)
        runs = sorted(Path(p) for p in glob.glob(pattern))
        ckpts = [r / "checkpoints" / "last.pt" for r in runs if (r / "checkpoints" / "last.pt").exists()]
        if not ckpts:
            raise SystemExit(f"No checkpoints for group {name!r} ({pattern})")
        groups[name] = ckpts
    return groups


def aggregate(per_run: list[dict]) -> dict:
    rates = [r["a_win_rate"] for r in per_run]
    wins = sum(round(r["a_win_rate"] * r["matches"]) for r in per_run)
    matches = sum(r["matches"] for r in per_run)
    lo, hi = wilson_interval(wins, matches)
    diffs = [r["avg_score_diff"] for r in per_run]
    return {
        "seeds_or_pairs": len(per_run),
        "win_rate_mean": statistics.mean(rates),
        "win_rate_std": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        "win_rate_min": min(rates),
        "win_rate_max": max(rates),
        "pooled_win_rate": wins / matches,
        "pooled_ci95": [lo, hi],
        "score_diff_mean": statistics.mean(diffs),
        "score_diff_std": statistics.stdev(diffs) if len(diffs) > 1 else 0.0,
        "draw_rate": statistics.mean(r["draw_rate"] for r in per_run),
        "illegal_actions": sum(r["illegal_actions_a"] for r in per_run),
        "matches": matches,
        "per_run_win_rates": rates,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", action="append", required=True, metavar="NAME=GLOB")
    p.add_argument("--opponents", nargs="+", default=["random", "greedy", "heuristic"])
    p.add_argument("--cross", action="append", default=[], metavar="A:B")
    p.add_argument("--deals", type=int, default=500)
    p.add_argument("--cross-deals", type=int, default=300)
    p.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=Path("results/phase4"))
    a = p.parse_args(argv)

    t0 = time.time()
    groups = resolve_groups(a.group)
    a.out.mkdir(parents=True, exist_ok=True)
    per_run: dict = {}

    for name, ckpts in groups.items():
        for ckpt in ckpts:
            run = ckpt.parent.parent.name
            print(f"[{time.time() - t0:6.0f}s] {name}/{run} vs {a.opponents}", flush=True)
            summ, _ = evaluate_checkpoint(str(ckpt), a.opponents, a.deals, a.seed_start, a.workers, name=name)
            per_run.setdefault(name, {})[run] = {opp: s for opp, s in summ.items()}

    cross_results: dict = {}
    for spec in a.cross:
        ga, gb = spec.split(":")
        for ckpt in groups[ga]:
            run = ckpt.parent.parent.name
            opps = [f"{gb}_{c.parent.parent.name}={c}" for c in groups[gb]]
            print(f"[{time.time() - t0:6.0f}s] {ga}/{run} vs {gb} ({len(opps)} runs)", flush=True)
            summ, _ = evaluate_checkpoint(str(ckpt), opps, a.cross_deals, a.seed_start, a.workers, name=ga)
            cross_results.setdefault(spec, {})[run] = summ

    agg = {}
    for name, runs in per_run.items():
        for opp in a.opponents:
            agg.setdefault(name, {})[opp] = aggregate([runs[r][opp] for r in sorted(runs)])
    for spec, runs in cross_results.items():
        ga, gb = spec.split(":")
        pairs = [s for r in sorted(runs) for s in runs[r].values()]
        agg.setdefault(ga, {})[gb] = aggregate(pairs)

    report = {
        "settings": {"deals": a.deals, "cross_deals": a.cross_deals, "seed_start": a.seed_start,
                     "checkpoint": "last.pt (final)", "policy": "deterministic argmax",
                     "format": "duplicate, full matches to 21",
                     "groups": {k: [str(c) for c in v] for k, v in groups.items()},
                     "wall_seconds": round(time.time() - t0, 1)},
        "aggregate": agg,
        "per_run": per_run,
        "cross": cross_results,
    }
    with open(a.out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = ["| algorithm | opponent | seeds/pairs | win rate mean ± sd (min–max) | pooled win rate (95% CI) | "
             "score diff mean ± sd | illegal |", "|---|---|---:|---|---|---|---:|"]
    for name, opps in agg.items():
        for opp, s in opps.items():
            lines.append(
                f"| {name} | {opp} | {s['seeds_or_pairs']} | "
                f"{100 * s['win_rate_mean']:.1f} ± {100 * s['win_rate_std']:.1f} "
                f"({100 * s['win_rate_min']:.1f}-{100 * s['win_rate_max']:.1f}) | "
                f"{100 * s['pooled_win_rate']:.1f} ({100 * s['pooled_ci95'][0]:.1f}-{100 * s['pooled_ci95'][1]:.1f}) | "
                f"{s['score_diff_mean']:+.2f} ± {s['score_diff_std']:.2f} | {s['illegal_actions']} |")
    table = "\n".join(lines) + "\n"
    with open(a.out / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Phase 4 comparison\n\nFinal checkpoints, {a.deals} deals x 2 seatings vs baselines, "
                f"{a.cross_deals} deals x 2 per cross-play pair, held-out seeds {a.seed_start}+, "
                f"deterministic policies.\n\n{table}")
    print(table)
    print(f"Wrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
