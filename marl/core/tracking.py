"""Run directories, metadata and metric logging.

Layout: runs/<algo>/<YYYYmmdd-HHMMSS>_<run_name>_s<seed>/
    config.yaml     resolved config
    run.json        git commit + dirty flag, versions, platform, config hash
    metrics.jsonl   one JSON object per log call ({"update": .., "decisions": .., ...})
    metrics.csv     the same, written on close (union of keys)
    eval.jsonl      periodic evaluation results
    checkpoints/    see marl/core/checkpoint.py
(`runs/` is git-ignored.)
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from marl.core.config import TrainConfig, config_hash, save_config


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(cfg: TrainConfig) -> dict:
    import numpy
    import torch
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "platform": platform.platform(),
        "config_hash": config_hash(cfg),
        "started": datetime.now().isoformat(timespec="seconds"),
    }


class RunTracker:

    def __init__(self, cfg: TrainConfig, run_dir: Path | None = None, echo: bool = True):
        if run_dir is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = Path(cfg.out_dir) / cfg.algo / f"{stamp}_{cfg.run_name}_s{cfg.seed}"
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._rows: list[dict] = []
        self._t0 = time.time()

        save_config(cfg, self.dir / "config.yaml")
        with open(self.dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(run_metadata(cfg), f, indent=2)

        self._metrics = open(self.dir / "metrics.jsonl", "a", encoding="utf-8")
        self._eval = open(self.dir / "eval.jsonl", "a", encoding="utf-8")

    def log(self, metrics: dict) -> None:
        row = {"time_s": round(time.time() - self._t0, 2), **metrics}
        self._rows.append(row)
        self._metrics.write(json.dumps(row) + "\n")
        self._metrics.flush()
        if self.echo:
            keys = ("update", "decisions", "rollout/sps", "train/policy_loss", "train/value_loss",
                    "train/entropy", "train/approx_kl", "train/clip_frac", "train/explained_var",
                    "train/epsilon", "train/loss", "train/q_mean", "train/td_abs")
            print("  ".join(f"{k.split('/')[-1]}={_fmt(row[k])}" for k in keys if k in row), flush=True)

    def log_eval(self, result: dict) -> None:
        self._eval.write(json.dumps(result) + "\n")
        self._eval.flush()
        if self.echo:
            parts = [f"{opp}: win {r['win_rate']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] "
                     f"diff {r['avg_score_diff']:+.2f}" for opp, r in result["opponents"].items()]
            print(f"  EVAL @ update {result['update']}: " + " | ".join(parts), flush=True)

    def close(self) -> None:
        self._metrics.close()
        self._eval.close()
        if self._rows:
            keys = sorted({k for r in self._rows for k in r}, key=lambda k: (k not in ("update", "decisions"), k))
            with open(self.dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self._rows)


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)
