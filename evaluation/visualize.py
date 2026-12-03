"""Figures from recorded experiment data (no simulation, no estimates).

Reads only files the training and benchmark code wrote:

* ``runs/<algo>/<run>/eval.jsonl``  training-time evaluations
* ``runs/<algo>/<run>/metrics.jsonl``  per-update training diagnostics
* ``runs/<algo>/<run>/config.yaml``  algorithm, seed, sharing, budget
* ``results/<name>/summary.json``  duplicate-format benchmark summaries

and writes PNG figures plus a ``figures.json`` manifest that records, for
every figure, exactly which runs and how many evaluation points it used.

    python -m evaluation.visualize --runs runs --results results --out docs/figures

Algorithms or runs without data are listed in the manifest as missing; the
figures never interpolate or extrapolate.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Algorithm colours, shared with the web dashboard (web/src/lib/agents.ts).
VARIANTS: dict[str, tuple[str, str]] = {
    "ippo": ("IPPO", "#4c9bef"),
    "mappo": ("MAPPO (shared)", "#e76624"),
    "mappo-indep": ("MAPPO (independent actors)", "#00a888"),
    "dqn": ("DQN", "#d28e05"),
    "qmix": ("QMIX", "#e24d8b"),
}
BASELINE_COLOR = "#6b7c8f"


@dataclass
class Run:
    """One training run directory and what it recorded."""

    path: Path
    algo: str
    variant: str
    seed: int | None
    budget: int | None
    evals: list[dict] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.path.parent.name}/{self.path.name}"

    @property
    def decisions_done(self) -> int:
        return self.metrics[-1]["decisions"] if self.metrics else 0


def variant_of(algo: str, sharing: str | None) -> str:
    """MAPPO with independent actors is reported as its own variant (an ablation)."""
    if algo == "mappo" and sharing == "independent":
        return "mappo-indep"
    return algo


def read_jsonl(path: Path) -> list[dict]:
    """Parse a JSONL file, skipping a partially written last line."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_runs(runs_dir: Path) -> list[Run]:
    """Every directory below ``runs_dir`` that has a ``config.yaml``."""
    runs = []
    for cfg_path in sorted(runs_dir.glob("**/config.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        algo = cfg.get("algo")
        if not algo:
            continue
        sharing = (cfg.get("seats") or {}).get("sharing")
        d = cfg_path.parent
        runs.append(Run(path=d, algo=algo, variant=variant_of(algo, sharing), seed=cfg.get("seed"),
                        budget=cfg.get("total_decisions"),
                        evals=read_jsonl(d / "eval.jsonl"), metrics=read_jsonl(d / "metrics.jsonl")))
    return runs


def baseline_win_rates(summary: dict, opponent: str) -> dict[str, tuple[float, tuple[float, float]]]:
    """Win rate (and CI) of every other baseline against ``opponent``, read in either orientation."""
    out = {}
    for p in summary.get("pairings", []):
        a, b = p["agent_a"], p["agent_b"]
        if a == b:
            continue
        lo, hi = p["a_win_rate_ci95"]
        if b == opponent:
            out[a] = (p["a_win_rate"], (lo, hi))
        elif a == opponent:
            out[b] = (1 - p["a_win_rate"], (1 - hi, 1 - lo))
    return out


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d9dee4", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#3b4754", labelsize=8)


def _millions(x, _pos=None) -> str:  # matplotlib FuncFormatter signature
    return f"{x / 1e6:g}M" if x else "0"


def plot_learning_curves(runs: list[Run], opponent: str, refs: dict, out: Path) -> dict:
    """Small multiples: one panel per variant, one line per seed, shared axes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    variants = [v for v in VARIANTS if any(r.variant == v for r in runs)]
    with_data = [v for v in variants
                 if any(any(opponent in e["opponents"] for e in r.evals) for r in runs if r.variant == v)]
    used: dict = {"opponent": opponent, "panels": {}, "missing": [v for v in variants if v not in with_data]}
    if not with_data:
        return used
    max_x = max([r.budget or 0 for r in runs] + [e["decisions"] for r in runs for e in r.evals])
    fig, axes = plt.subplots(1, len(with_data), figsize=(3.6 * len(with_data), 3.1), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], with_data):
        name, color = VARIANTS[v]
        panel = []
        for r in sorted((r for r in runs if r.variant == v), key=lambda r: r.seed or 0):
            pts = [(e["decisions"], e["opponents"][opponent]) for e in r.evals if opponent in e["opponents"]]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1]["win_rate"] for p in pts]
            ax.plot(xs, ys, color=color, linewidth=1.6, alpha=0.9)
            ax.plot(xs[-1], ys[-1], "o", color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.8)
            ax.annotate(f"s{r.seed}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7.5, color="#3b4754", va="center")
            panel.append({"run": r.label, "points": len(pts), "matches_per_point": pts[-1][1]["matches"],
                          "last_decisions": xs[-1], "budget": r.budget})
        for agent, (wr, _ci) in refs.items():
            ax.axhline(wr, color=BASELINE_COLOR, linestyle=(0, (4, 3)), linewidth=1)
            ax.annotate(agent, (0, wr), xytext=(2, 3), textcoords="offset points", fontsize=7, color=BASELINE_COLOR)
        ax.axhline(0.5, color="#9aa6b2", linewidth=0.8)
        ax.set_title(name, fontsize=9.5, loc="left", color="#1d2a36")
        ax.set_xlim(0, max_x * 1.08)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(FuncFormatter(_millions))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("learner decisions", fontsize=8, color="#3b4754")
        _style(ax)
        used["panels"][v] = panel
    axes[0][0].set_ylabel(f"win rate vs {opponent}", fontsize=8.5, color="#3b4754")
    fig.suptitle(f"Training-time evaluation against {opponent}: full matches to 21, duplicate format, "
                 f"100 matches per point (95% CI about ±10 points)", fontsize=8.5, x=0.01, ha="left", color="#3b4754")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return used


def plot_baselines(summary: dict, out: Path) -> dict:
    """Win rate of agent A against agent B for every non-mirror baseline pairing, with Wilson CIs."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = []
    for p in summary.get("pairings", []):
        if p["agent_a"] == p["agent_b"]:
            continue
        wr, (lo, hi) = p["a_win_rate"], p["a_win_rate_ci95"]
        if wr < 0.5:  # show every pairing from the stronger side
            rows.append((p["agent_b"], p["agent_a"], 1 - wr, 1 - hi, 1 - lo, p["matches"]))
        else:
            rows.append((p["agent_a"], p["agent_b"], wr, lo, hi, p["matches"]))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(rows) + 1.0))
    for i, (a, b, wr, lo, hi, n) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color="#3b4754", linewidth=1.4)
        ax.plot(wr, i, "o", color="#1d5a9e", markersize=7)
        # Values in a column to the right of the plot, so they never collide with the marks.
        ax.text(1.03, i, f"{wr:.1%}  [{lo:.1%}, {hi:.1%}]  n={n}", transform=ax.get_yaxis_transform(),
                fontsize=7.5, va="center", color="#3b4754")
    ax.set_yticks(range(len(rows)), [f"{a} vs {b}" for a, b, *_ in rows], fontsize=8.5)
    ax.axvline(0.5, color="#9aa6b2", linewidth=0.8)
    ax.set_xlim(0.4, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("match win rate of the first-named agent (95% Wilson CI)", fontsize=8, color="#3b4754")
    _style(ax)
    ax.grid(axis="x", color="#d9dee4", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    args = summary.get("run", {}).get("args", {})
    ax.set_title(f"Baseline benchmark: {args.get('deals', '?')} deals x 2 seatings, deal seeds "
                 f"{args.get('seed_start', '?')}+", fontsize=9, loc="left", color="#1d2a36")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return {"pairings": len(rows), "source": summary.get("run", {}).get("args", {}).get("out")}


DIAGNOSTICS = [("entropy", "policy entropy (nats)"), ("approx_kl", "approx. KL per update"),
               ("explained_var", "critic explained variance"), ("clip_frac", "clip fraction")]


def _metric(row: dict, name: str) -> float | None:
    """Mean of ``train*/<name>`` over every policy logged in this row."""
    vals = [v for k, v in row.items() if k.startswith("train_") and k.endswith("/" + name) and v is not None]
    if not vals and f"train/{name}" in row:
        vals = [row[f"train/{name}"]]
    return sum(vals) / len(vals) if vals else None


def plot_ppo_diagnostics(runs: list[Run], out: Path) -> dict:
    """PPO optimisation diagnostics per variant (seed 1 of each, or the first seed present)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ppo = [v for v in ("ippo", "mappo", "mappo-indep") if any(r.variant == v and r.metrics for r in runs)]
    used: dict = {}
    if not ppo:
        return used
    fig, axes = plt.subplots(1, len(DIAGNOSTICS), figsize=(3.2 * len(DIAGNOSTICS), 2.9), squeeze=False)
    for v in ppo:
        name, color = VARIANTS[v]
        cands = sorted((r for r in runs if r.variant == v and r.metrics), key=lambda r: (r.seed != 1, r.seed or 0))
        r = cands[0]
        used[v] = {"run": r.label, "updates": len(r.metrics)}
        xs = [m["decisions"] for m in r.metrics]
        for ax, (key, title) in zip(axes[0], DIAGNOSTICS):
            ys = [_metric(m, key) for m in r.metrics]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.1,
                        label=f"{name}, s{r.seed}")
    for ax, (key, title) in zip(axes[0], DIAGNOSTICS):
        ax.set_title(title, fontsize=9, loc="left", color="#1d2a36")
        ax.xaxis.set_major_formatter(FuncFormatter(_millions))
        ax.set_xlabel("learner decisions", fontsize=8, color="#3b4754")
        if key == "approx_kl":
            ax.set_yscale("log")
        _style(ax)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return used


def progress_table(runs: list[Run]) -> list[dict]:
    """How far each run got (from metrics.jsonl), for the docs."""
    out = []
    for r in sorted(runs, key=lambda r: (list(VARIANTS).index(r.variant) if r.variant in VARIANTS else 99, r.seed or 0)):
        last = r.metrics[-1] if r.metrics else {}
        out.append({"run": r.label, "variant": r.variant, "seed": r.seed, "budget": r.budget,
                    "decisions": last.get("decisions", 0), "hours": round(last.get("time_s", 0) / 3600, 2),
                    "evaluations": len(r.evals)})
    return out


def make_figures(runs_dir: Path, results_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")

    runs = load_runs(runs_dir) if runs_dir.exists() else []
    manifest: dict = {"runs_dir": str(runs_dir), "results_dir": str(results_dir), "figures": {},
                      "run_progress": progress_table(runs)}
    summary_path = results_dir / "baselines" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    if summary:
        manifest["figures"]["baselines.png"] = plot_baselines(summary, out_dir / "baselines.png")
    for opp in ("greedy", "random"):
        refs = {k: v for k, v in (baseline_win_rates(summary, opp) if summary else {}).items() if k != "random"}
        name = f"learning_curves_vs_{opp}.png"
        used = plot_learning_curves(runs, opp, refs, out_dir / name)
        if used.get("panels"):
            manifest["figures"][name] = used
    diag = plot_ppo_diagnostics(runs, out_dir / "ppo_diagnostics.png")
    if diag:
        manifest["figures"]["ppo_diagnostics.png"] = diag
    (out_dir / "figures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args(argv)
    manifest = make_figures(Path(a.runs), Path(a.results), Path(a.out))
    for name, info in manifest["figures"].items():
        print(f"{a.out}/{name}: {json.dumps(info)[:160]}")
    return manifest


if __name__ == "__main__":
    main()
