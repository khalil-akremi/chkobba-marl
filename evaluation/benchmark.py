"""Baseline benchmark: every pairing of baseline agents, duplicate format.

For each pairing (A, B) and each deal seed, two matches are played on the
*same* deal sequence with the teams swapped: A on team 0 then A on team 1.
This cancels deal luck and the seat effect (player 0 opens round 1) — see
docs/EXPERIMENT_PROTOCOL.md §3.1.

Usage (from the repository root):

    python -m evaluation.benchmark                       # defaults below
    python -m evaluation.benchmark --deals 200 --workers 4 --out results/quick

Outputs in --out:
    matches.csv    one row per match (raw data)
    summary.json   run metadata + one summary per pairing
    summary.csv    the same summaries, flat
    summary.md     human-readable table
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import combinations_with_replacement
from multiprocessing import Pool
from pathlib import Path
from statistics import mean

from agents import AGENT_REGISTRY, make_agent
from evaluation.simulator import CATEGORIES, Simulator
from evaluation.stats import mean_interval, wilson_interval

DEFAULT_AGENTS = ["random", "greedy", "heuristic"]
# Held-out evaluation seed range (never used for training).
DEFAULT_SEED_START = 1_000_000


# ---------------------------------------------------------------------------
# One match
# ---------------------------------------------------------------------------

def agent_seed(deal_seed: int, seat: int) -> int:
    """Per-match, per-seat agent seed: reproducible and order-independent."""
    return deal_seed * 10 + seat


def play_one(task: tuple) -> dict:
    """Registry agents by name (picklable task for multiprocessing)."""
    agent_a, agent_b, deal_seed, a_team, target_score, max_rounds = task
    return play_match_row(
        lambda seat: make_agent(agent_a, seat),
        lambda seat: make_agent(agent_b, seat),
        agent_a, agent_b, deal_seed, a_team, target_score, max_rounds,
    )


def play_match_row(make_a, make_b, agent_a: str, agent_b: str, deal_seed: int,
                   a_team: int, target_score: int = 21, max_rounds: int = 200) -> dict:
    """One duplicate-format match; `make_a(seat)` / `make_b(seat)` build agents.

    Works with any `BaseAgent` factory (baselines, trained policies)."""
    factories = {a_team: make_a, 1 - a_team: make_b}
    lineup = []
    for seat in range(4):
        agent = factories[seat % 2](seat)
        agent.reset(seed=agent_seed(deal_seed, seat))
        lineup.append(agent)

    sim = Simulator(
        target_score=target_score,
        max_rounds=max_rounds,
        illegal_action_policy="fallback",
    )
    r = sim.play_match(lineup, seed=deal_seed)

    b_team = 1 - a_team
    score = {0: r.team0_score, 1: r.team1_score}
    illegal = {0: r.team0_illegal_actions, 1: r.team1_illegal_actions}
    cats = {0: r.team0_category_points, 1: r.team1_category_points}
    sign = 1 if a_team == 0 else -1
    a_round_diffs = [sign * d for d in r.round_point_diffs]

    if r.winner is None:
        winner = "draw"
    else:
        winner = "A" if r.winner == a_team else "B"

    row = {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "deal_seed": deal_seed,
        "a_team": a_team,
        "winner_team": "" if r.winner is None else r.winner,
        "winner": winner,
        "truncated": r.truncated,
        "a_score": score[a_team],
        "b_score": score[b_team],
        "score_diff": score[a_team] - score[b_team],
        "rounds": r.rounds,
        "moves": r.total_moves,
        "a_illegal": illegal[a_team],
        "b_illegal": illegal[b_team],
        "a_round_wins": sum(d > 0 for d in a_round_diffs),
        "b_round_wins": sum(d < 0 for d in a_round_diffs),
        "round_ties": sum(d == 0 for d in a_round_diffs),
        "a_round_point_diff_sum": sum(a_round_diffs),
    }
    for i, cat in enumerate(CATEGORIES):
        row[f"a_{cat}"] = cats[a_team][i]
        row[f"b_{cat}"] = cats[b_team][i]
    return row


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    a_wins = sum(r["winner"] == "A" for r in rows)
    b_wins = sum(r["winner"] == "B" for r in rows)
    draws = sum(r["winner"] == "draw" for r in rows)
    team0_wins = sum(r["winner_team"] == 0 for r in rows)

    # Paired by deal: average the two seat-swapped matches of each deal.
    by_deal: dict[int, list[int]] = {}
    for r in rows:
        by_deal.setdefault(r["deal_seed"], []).append(r["score_diff"])
    paired_diff = [mean(v) for v in by_deal.values()]
    diff_mean, diff_lo, diff_hi = mean_interval(paired_diff)

    total_rounds = sum(r["rounds"] for r in rows)
    win_lo, win_hi = wilson_interval(a_wins, n)

    # Mirror pairing (same agent type on both teams): with per-seat agent
    # seeds, the seat-swapped match is the *same game* with labels swapped,
    # so A's win rate is exactly 50 % by construction and only one match per
    # deal is informative. The useful statistic is then the seat (team 0)
    # win rate over unique games.
    mirror = rows[0]["agent_a"] == rows[0]["agent_b"]
    unique = len(by_deal) if mirror else n
    team0_unique = team0_wins // 2 if mirror else team0_wins
    t0_lo, t0_hi = wilson_interval(team0_unique, unique)

    summary = {
        "agent_a": rows[0]["agent_a"],
        "agent_b": rows[0]["agent_b"],
        "mirror": mirror,
        "matches": n,
        "unique_matches": unique,
        "deals": len(by_deal),
        "a_win_rate": a_wins / n,
        "a_win_rate_ci95": [win_lo, win_hi],
        "b_win_rate": b_wins / n,
        "draw_rate": draws / n,
        "team0_win_rate": team0_unique / unique,
        "team0_win_rate_ci95": [t0_lo, t0_hi],
        "avg_final_score_a": mean(r["a_score"] for r in rows),
        "avg_final_score_b": mean(r["b_score"] for r in rows),
        "avg_score_diff": diff_mean,
        "avg_score_diff_ci95": [diff_lo, diff_hi],
        "illegal_actions_a": sum(r["a_illegal"] for r in rows),
        "illegal_actions_b": sum(r["b_illegal"] for r in rows),
        "avg_rounds_per_match": total_rounds / n,
        "avg_moves_per_match": mean(r["moves"] for r in rows),
        "rounds_played": total_rounds,
        "a_round_win_rate": sum(r["a_round_wins"] for r in rows) / total_rounds,
        "b_round_win_rate": sum(r["b_round_wins"] for r in rows) / total_rounds,
        "round_tie_rate": sum(r["round_ties"] for r in rows) / total_rounds,
        "avg_round_point_diff": sum(r["a_round_point_diff_sum"] for r in rows) / total_rounds,
    }
    for cat in CATEGORIES:
        summary[f"a_{cat}_per_round"] = sum(r[f"a_{cat}"] for r in rows) / total_rounds
        summary[f"b_{cat}_per_round"] = sum(r[f"b_{cat}"] for r in rows) / total_rounds
    return summary


def markdown_table(summaries: list[dict]) -> str:
    header = (
        "| A | B | matches (unique) | A win % (95% CI) | B win % | draw % | "
        "team-0 win % (95% CI) | avg final score A / B | avg diff A-B (95% CI) | "
        "illegal A/B | rounds | moves | round diff/round |\n"
        "|---|---|---:|---|---:|---:|---|---|---|---|---:|---:|---:|\n"
    )
    lines = []
    for s in summaries:
        lo, hi = s["a_win_rate_ci95"]
        dlo, dhi = s["avg_score_diff_ci95"]
        tlo, thi = s["team0_win_rate_ci95"]
        a_win = (
            "50.0 (mirror)" if s["mirror"]
            else f"{100 * s['a_win_rate']:.1f} ({100 * lo:.1f}-{100 * hi:.1f})"
        )
        diff = (
            "0 (mirror)" if s["mirror"]
            else f"{s['avg_score_diff']:+.2f} ({dlo:+.2f}, {dhi:+.2f})"
        )
        lines.append(
            f"| {s['agent_a']} | {s['agent_b']} | {s['matches']} ({s['unique_matches']}) | "
            f"{a_win} | {100 * s['b_win_rate']:.1f} | {100 * s['draw_rate']:.1f} | "
            f"{100 * s['team0_win_rate']:.1f} ({100 * tlo:.1f}-{100 * thi:.1f}) | "
            f"{s['avg_final_score_a']:.2f} / {s['avg_final_score_b']:.2f} | {diff} | "
            f"{s['illegal_actions_a']}/{s['illegal_actions_b']} | "
            f"{s['avg_rounds_per_match']:.2f} | {s['avg_moves_per_match']:.1f} | "
            f"{s['avg_round_point_diff']:+.3f} |"
        )
    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

def _git(*args) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(args, started: float, finished: float) -> dict:
    status = _git("status", "--porcelain")
    return {
        "script": "evaluation/benchmark.py",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "wall_seconds": round(finished - started, 2),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "args": vars(args),
        "format": "duplicate: each deal seed played twice, teams swapped",
        "agent_seed_rule": "agent seed = deal_seed * 10 + seat, reset per match",
        "illegal_action_policy": "fallback (counted, first legal action played)",
        "draw_definition": (
            "a match with no winner after max_rounds (truncated). The rules "
            "have no drawn matches: a tie at or above the target continues."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_tasks(args) -> list[tuple]:
    tasks = []
    for a, b in combinations_with_replacement(args.agents, 2):
        for deal in range(args.seed_start, args.seed_start + args.deals):
            for a_team in (0, 1):
                tasks.append((a, b, deal, a_team, args.target_score, args.max_rounds))
    return tasks


def run(args) -> list[dict]:
    tasks = build_tasks(args)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            rows = pool.map(play_one, tasks, chunksize=max(1, len(tasks) // (args.workers * 8)))
    else:
        rows = [play_one(t) for t in tasks]
    return rows


def write_outputs(out: Path, rows: list[dict], summaries: list[dict], meta: dict):
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "matches.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"run": meta, "pairings": summaries}, f, indent=2)

    flat = [
        {k: (f"{v[0]:.6f};{v[1]:.6f}" if isinstance(v, list) else v) for k, v in s.items()}
        for s in summaries
    ]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Baseline benchmark ({meta['started_utc'][:10]})\n\n")
        f.write(
            f"Duplicate format, {summaries[0]['deals']} deals × 2 seat assignments "
            f"per pairing; target score {meta['args']['target_score']}, "
            f"max rounds {meta['args']['max_rounds']}; commit "
            f"`{(meta['git_commit'] or 'unknown')[:7]}`"
            f"{' (dirty)' if meta['git_dirty'] else ''}; "
            f"{meta['wall_seconds']} s on {meta['cpu_count']} CPUs.\n\n"
        )
        f.write(
            "Perspective: agent A. The score-difference CI is paired by deal. "
            "Mirror rows (same agent on both teams) replay each deal as the "
            "same game with labels swapped, so A vs B is 50 % by construction; "
            "their informative statistic is the team-0 (seat) win rate over "
            "unique games. Draw = truncated at max rounds (the rules have no "
            "drawn matches).\n\n"
        )
        f.write(markdown_table(summaries))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", nargs="+", default=DEFAULT_AGENTS, choices=sorted(AGENT_REGISTRY))
    p.add_argument("--deals", type=int, default=1000, help="deal seeds per pairing (2 matches each)")
    p.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    p.add_argument("--target-score", type=int, default=21)
    p.add_argument("--max-rounds", type=int, default=200)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=Path("results/baselines"))
    args = p.parse_args(argv)
    if args.deals <= 0:
        p.error("--deals must be positive")
    return args


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    started = time.time()
    rows = run(args)
    finished = time.time()

    pairs = list(combinations_with_replacement(args.agents, 2))
    summaries = [
        summarise([r for r in rows if (r["agent_a"], r["agent_b"]) == pair])
        for pair in pairs
    ]

    args_for_meta = argparse.Namespace(**{**vars(args), "out": str(args.out)})
    meta = run_metadata(args_for_meta, started, finished)
    write_outputs(args.out, rows, summaries, meta)

    print(markdown_table(summaries))
    print(f"Wrote {len(rows)} matches to {args.out} in {meta['wall_seconds']} s")
    return summaries


if __name__ == "__main__":
    main()
