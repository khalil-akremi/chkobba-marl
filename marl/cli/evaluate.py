"""Evaluate a saved checkpoint against baseline agents (multiprocess).

    python -m marl.cli.evaluate --checkpoint runs/ippo/<run>/checkpoints/last.pt \
        --opponents random greedy heuristic --deals 1000 --workers 11

Duplicate format on held-out deal seeds; deterministic (argmax) policy.
Writes summary.json / summary.md (+ matches.csv) to --out
(default: <run>/final_eval/).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

from evaluation.benchmark import DEFAULT_SEED_START, markdown_table
from marl.evaluation.evaluator import evaluate_checkpoint


def run_evaluation(checkpoint: str, opponents: list[str], deals: int, workers: int,
                   seed_start: int = DEFAULT_SEED_START, out: Path | None = None,
                   name: str = "learner") -> dict:
    checkpoint = Path(checkpoint)
    out = Path(out) if out else checkpoint.parent.parent / "final_eval"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summaries, rows = evaluate_checkpoint(str(checkpoint), opponents, deals, seed_start, workers, name)
    meta = {"checkpoint": str(checkpoint), "opponents": opponents, "deals": deals,
            "seed_start": seed_start, "workers": workers, "wall_seconds": round(time.time() - t0, 1),
            "policy": "deterministic (argmax)", "format": "duplicate, teams swapped per deal"}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"run": meta, "pairings": list(summaries.values())}, f, indent=2)
    with open(out / "matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = markdown_table(list(summaries.values()))
    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Evaluation of `{checkpoint}`\n\n{deals} deals x 2 seatings per opponent, "
                f"seeds {seed_start}+, deterministic policy, {meta['wall_seconds']} s.\n\n{table}")
    print(table)
    print(f"Wrote {out}")
    return summaries


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--opponents", nargs="+", default=["random", "greedy", "heuristic"])
    p.add_argument("--deals", type=int, default=1000)
    p.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--name", default="learner")
    a = p.parse_args(argv)
    return run_evaluation(a.checkpoint, a.opponents, a.deals, a.workers, a.seed_start, a.out, a.name)


if __name__ == "__main__":
    main()
