"""Train an algorithm from a YAML config.

    python -m marl.cli.train --config configs/ippo.yaml
    python -m marl.cli.train --config configs/ippo.yaml --set seed=3 --set ppo.learning_rate=1e-4
    python -m marl.cli.train --config configs/ippo_smoke.yaml          # ~1 minute smoke run
    python -m marl.cli.train --config configs/ippo.yaml --resume runs/ippo/<run>/checkpoints/last.pt

After training, optionally evaluates the final checkpoint against the
baselines (--final-eval-deals > 0).
"""

from __future__ import annotations

import argparse
import os

from marl.core.config import load_config
from marl.training.trainer import Trainer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--final-eval-deals", type=int, default=0)
    p.add_argument("--final-eval-opponents", nargs="+", default=["random", "greedy", "heuristic"])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args(argv)

    cfg = load_config(a.config, a.set)
    trainer = Trainer(cfg, run_dir=a.run_dir)
    if a.resume:
        trainer.load(a.resume)
    print(f"Run directory: {trainer.tracker.dir}")
    result = trainer.train()

    if a.final_eval_deals > 0:
        from marl.cli.evaluate import run_evaluation
        run_evaluation(str(trainer.checkpoints.dir / "last.pt"), a.final_eval_opponents,
                       a.final_eval_deals, a.workers)
    return result


if __name__ == "__main__":
    main()
