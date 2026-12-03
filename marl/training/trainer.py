"""Generic training loop (on- and off-policy): collect → prepare → update → log → evaluate → checkpoint.

Algorithm-agnostic: it talks to an `Algorithm` (policies + update) and a
`RolloutRunner`. Evaluation runs on separate Simulator games with held-out
seeds (marl/evaluation/evaluator.py) and never feeds back into training,
except for choosing which checkpoint is saved as `best.pt`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from marl.algorithms import make_algorithm
from marl.core.checkpoint import CheckpointManager, load_checkpoint
from marl.core.config import TrainConfig, to_dict
from marl.core.seeding import capture_rng_state, derive_seed, restore_rng_state, set_global_seeds
from marl.core.tracking import RunTracker
from marl.envs.runner import RolloutRunner
from marl.envs.seats import SeatSampler
from marl.evaluation.evaluator import compact_result, evaluate
from marl.selfplay.pool import OpponentPool


class Trainer:

    def __init__(self, cfg: TrainConfig, run_dir: str | Path | None = None, echo: bool = True):
        self.cfg = cfg
        set_global_seeds(cfg.seed)
        torch.set_num_threads(cfg.torch_threads)

        self.algo = make_algorithm(cfg)
        self.tracker = RunTracker(cfg, run_dir, echo=echo)
        self.pool = self._make_pool() if "pool" in cfg.seats.opponent_mix else None
        self.sampler = SeatSampler(cfg.seats.sharing, cfg.seats.opponent_mix,
                                   derive_seed(cfg.seed, "seats"), pool=self.pool,
                                   opponent_deterministic=cfg.selfplay.opponent_deterministic)
        self.action_generator = torch.Generator().manual_seed(derive_seed(cfg.seed, "actions"))
        self.runner = RolloutRunner(
            cfg.env, self.sampler,
            env_seeds=[derive_seed(cfg.seed, f"env/{i}") for i in range(cfg.env.num_envs)],
            device=cfg.device, generator=self.action_generator,
        )
        self.checkpoints = CheckpointManager(self.tracker.dir / "checkpoints", cfg.checkpoint.keep_last)
        self.update = 0
        self.decisions = 0
        self.num_updates = math.ceil(cfg.total_decisions / cfg.decisions_per_update)

    # ----------------------------------------------------------------- loop

    def train(self, stop_after_updates: int | None = None) -> dict:
        """Train until the decision budget is used (or, for tests and staged
        runs, until `stop_after_updates` updates exist; the LR schedule always
        follows the full budget, so a stopped run can be resumed exactly)."""
        cfg = self.cfg
        last_eval = None
        if self.pool is not None and not any(e.kind == "snapshot" for e in self.pool.entries):
            self._snapshot()                                   # v000: the initial policy
        while self.decisions < cfg.total_decisions:
            if stop_after_updates is not None and self.update >= stop_after_updates:
                break
            progress = min(1.0, self.decisions / cfg.total_decisions)
            self.algo.before_collect(progress)
            policies = self.algo.policies()
            trajectories, rollout = self.runner.collect(policies, cfg.decisions_per_update)
            batches = self.algo.prepare(trajectories)
            metrics = self.algo.update(batches, progress=progress)
            self.decisions += rollout["rollout/decisions"]
            self.update += 1
            if self.pool is not None:
                # Every pool game is attributed to (learner update, opponent version).
                for ep in self.runner.episode_stats:
                    if ep["from_pool"]:
                        self.pool.record(ep["opponent"], ep["return"], self.update)
                self.pool.flush_results(self.update, self.decisions)
                metrics["selfplay/learner_elo"] = self.pool.learner_elo
                metrics["selfplay/active_entries"] = float(len(self.pool.active()))
                if self.update % cfg.selfplay.snapshot_every == 0:
                    self._snapshot()

            if self.update % cfg.log_every_updates == 0:
                self.tracker.log({"update": self.update, "decisions": self.decisions, **rollout, **metrics})
            if cfg.eval.every_updates > 0 and self.update % cfg.eval.every_updates == 0:
                last_eval = self.evaluate()
            if cfg.checkpoint.every_updates > 0 and self.update % cfg.checkpoint.every_updates == 0:
                self.checkpoints.save(self.update, self.state())

        if last_eval is None or last_eval["update"] != self.update:
            last_eval = self.evaluate()
        self.checkpoints.save(self.update, self.state())
        self.tracker.close()
        return {"run_dir": str(self.tracker.dir), "updates": self.update,
                "decisions": self.decisions, "last_eval": last_eval}

    # ---------------------------------------------------------- self-play

    def _make_pool(self) -> OpponentPool:
        sp = self.cfg.selfplay
        pool = OpponentPool(self.tracker.dir / "pool", strategy=sp.strategy, max_snapshots=sp.max_snapshots,
                            keep_first=sp.keep_first, recency_decay=sp.recency_decay)
        for name in sp.baselines:
            pool.add_baseline(name)
        for label, path in sp.checkpoints.items():
            pool.add_checkpoint(label, path)
        return pool

    def _snapshot(self):
        return self.pool.add_snapshot(self.algo.state_dict(), to_dict(self.cfg), self.algo.name,
                                      self.update, self.decisions)

    def historical_opponents(self) -> list[str]:
        """Evenly spaced earlier snapshots (always incl. v000) for evaluation."""
        if self.pool is None or self.cfg.selfplay.eval_history <= 0:
            return []
        snaps = [e for e in self.pool.entries if e.kind == "snapshot" and e.created_update < self.update]
        if not snaps:
            return []
        k = min(self.cfg.selfplay.eval_history, len(snaps))
        idx = sorted({round(i * (len(snaps) - 1) / max(1, k - 1)) for i in range(k)})
        return [snaps[i].spec for i in idx]

    def evaluate(self) -> dict:
        opponents = list(self.cfg.eval.opponents) + self.historical_opponents()
        summaries = evaluate(self.algo.policies(), self.cfg, opponents, self.cfg.eval.deals)
        result = {"update": self.update, "decisions": self.decisions,
                  "opponents": compact_result(summaries)}
        self.tracker.log_eval(result)
        best = result["opponents"].get(self.cfg.eval.best_metric)
        if best is not None:
            self.checkpoints.save_best(self.update, best["win_rate"], self.state())
        return result

    # ----------------------------------------------------------- state I/O

    def state(self) -> dict:
        return {
            "config": to_dict(self.cfg),
            "algo_name": self.algo.name,
            "algo": self.algo.state_dict(),
            "trainer": {"update": self.update, "decisions": self.decisions},
            "pool": self.pool.state_dict() if self.pool is not None else None,
            "rng": {
                "global": capture_rng_state(),
                "actions": self.action_generator.get_state(),
                "seats": self.sampler.rng.bit_generator.state,
                "envs": [(s.started, s.env._rng.bit_generator.state) for s in self.runner.slots],
            },
        }

    def load(self, path: str | Path) -> None:
        payload = load_checkpoint(path)
        self.algo.load_state_dict(payload["algo"])
        self.update = payload["trainer"]["update"]
        self.decisions = payload["trainer"]["decisions"]
        if self.pool is not None and payload.get("pool"):
            self.pool.load_state_dict(payload["pool"])
        rng = payload["rng"]
        restore_rng_state(rng["global"])
        self.action_generator.set_state(rng["actions"])
        self.sampler.rng.bit_generator.state = rng["seats"]
        for slot, (started, env_state) in zip(self.runner.slots, rng["envs"]):
            slot.started = started
            slot.env._rng = np.random.default_rng()
            slot.env._rng.bit_generator.state = env_state
