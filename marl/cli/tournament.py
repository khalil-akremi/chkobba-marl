"""Round-robin tournament between policies of any kind (cross-play).

    python -m marl.cli.tournament \
        --entry random --entry greedy --entry heuristic \
        --entry ippo_s0=runs/ippo/main_s0/checkpoints/last.pt \
        --entry mappo_s0=runs/mappo/main_s0/checkpoints/last.pt \
        --pool runs/selfplay/pool_s0 --pool-every 5 \
        --deals 100 --out results/tournament

Every pair plays `deals` deals × 2 seatings (duplicate format, full matches
to 21, held-out seeds, deterministic policies). Reports the pairwise
win-rate matrix and Bradley–Terry ratings on the Elo scale
(marl/selfplay/ratings.py). `--pool RUN_DIR` adds that run's snapshots
(every `--pool-every`-th version plus the last) as entries, so historical
versions of a learner can be compared with each other and with other
algorithms.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from evaluation.benchmark import DEFAULT_SEED_START, play_match_row
from marl.evaluation.evaluator import opponent_factory, parse_opponent
from marl.selfplay.ratings import bradley_terry

_W: dict = {}


def _init():
    torch.set_num_threads(1)
    _W["cache"], _W["factories"] = {}, {}


def _factory(spec):
    if spec not in _W["factories"]:
        _W["factories"][spec] = opponent_factory(spec, _W["cache"])
    return _W["factories"][spec]


def _play(task):
    a, b, deal, a_team = task
    la, fa = _factory(a)
    lb, fb = _factory(b)
    return play_match_row(fa, fb, la, lb, deal, a_team)


def pool_entries(run_dir: Path, every: int) -> list[str]:
    manifest = json.loads((Path(run_dir) / "pool" / "manifest.json").read_text(encoding="utf-8"))
    snaps = [e for e in manifest["entries"] if e["kind"] == "snapshot"]
    chosen = [s for s in snaps if s["version"] % every == 0]
    if snaps and snaps[-1] not in chosen:
        chosen.append(snaps[-1])
    prefix = Path(run_dir).name
    return [f"{prefix}:{s['id']}={s['path']}" for s in chosen]


def run_tournament(specs: list[str], deals: int, seed_start: int, workers: int) -> dict:
    labels = [parse_opponent(s)[0] for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate entry labels: {labels}")
    tasks = [(a, b, d, t) for a, b in combinations(specs, 2)
             for d in range(seed_start, seed_start + deals) for t in (0, 1)]
    if workers > 1:
        with Pool(workers, initializer=_init) as pool:
            rows = pool.map(_play, tasks, chunksize=max(1, len(tasks) // (workers * 8)))
    else:
        _init()
        rows = [_play(t) for t in tasks]

    n = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    wins = np.zeros((n, n))
    games = np.zeros((n, n))
    illegal = 0
    for r in rows:
        i, j = idx[r["agent_a"]], idx[r["agent_b"]]
        score = 1.0 if r["winner"] == "A" else 0.0 if r["winner"] == "B" else 0.5
        wins[i, j] += score
        wins[j, i] += 1 - score
        games[i, j] += 1
        games[j, i] += 1
        illegal += r["a_illegal"] + r["b_illegal"]
    rates = np.divide(wins, games, out=np.full_like(wins, np.nan), where=games > 0)
    ratings = bradley_terry(wins)
    order = np.argsort(-ratings)
    return {
        "labels": labels, "specs": specs, "deals_per_pair": deals, "matches": len(rows),
        "illegal_actions": int(illegal),
        "win_rate_matrix": [[None if np.isnan(x) else float(x) for x in row] for row in rates],
        "ratings": {labels[i]: float(ratings[i]) for i in order},
        "mean_win_rate": {labels[i]: float(np.nanmean(rates[i])) for i in order},
    }


def to_markdown(res: dict) -> str:
    labels = res["labels"]
    order = list(res["ratings"])
    lines = ["| rank | entry | BT rating | mean win rate |", "|---:|---|---:|---:|"]
    for k, l in enumerate(order, 1):
        lines.append(f"| {k} | {l} | {res['ratings'][l]:.0f} | {100 * res['mean_win_rate'][l]:.1f}% |")
    lines += ["", "Win rate of row vs column:", "",
              "| | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    m = res["win_rate_matrix"]
    for a in order:
        i = labels.index(a)
        cells = ["-" if a == b else f"{100 * m[i][labels.index(b)]:.0f}" for b in order]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", action="append", default=[], help="baseline name or label=checkpoint.pt")
    p.add_argument("--pool", action="append", default=[], help="run dir whose pool snapshots to include")
    p.add_argument("--pool-every", type=int, default=5)
    p.add_argument("--deals", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=Path("results/tournament"))
    a = p.parse_args(argv)
    specs = list(a.entry)
    for run in a.pool:
        specs += pool_entries(Path(run), a.pool_every)
    if len(specs) < 2:
        raise SystemExit("need at least two entries")
    t0 = time.time()
    res = run_tournament(specs, a.deals, a.seed_start, a.workers)
    res["wall_seconds"] = round(time.time() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tournament.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (a.out / "tournament.md").write_text(
        f"# Tournament\n\n{len(specs)} entries, {a.deals} deals x 2 seatings per pair, "
        f"{res['matches']} matches, {res['illegal_actions']} illegal actions, {res['wall_seconds']} s.\n\n{md}",
        encoding="utf-8")
    print(md)
    return res


if __name__ == "__main__":
    main()
