"""IPPO integration tests: runner, PPO update, trainer, checkpoints, evaluation.

These prove the pipeline is correct and reproducible. They do NOT test that
IPPO learns a good strategy — see docs/IPPO.md for measured performance.
"""

import json

import numpy as np
import pytest
import torch

from environment import env as make_env
from environment.agent_adapter import play_env_episode
from evaluation.simulator import Simulator
from agents import GreedyAgent, RandomAgent
from marl.algorithms.ippo import IPPO
from marl.algorithms.ppo_common import ppo_update
from marl.buffers.rollout import build_batches
from marl.cli.common import load_policies_from_checkpoint
from marl.core.checkpoint import CheckpointManager, load_checkpoint, save_atomic
from marl.core.config import from_dict, TrainConfig
from marl.envs.runner import RolloutRunner
from marl.envs.seats import SeatSampler
from marl.evaluation.policy_agent import PolicyAgent
from marl.training.trainer import Trainer


def tiny_config(**over) -> TrainConfig:
    data = {
        "seed": 0, "total_decisions": 512, "decisions_per_update": 256, "torch_threads": 1,
        "env": {"num_envs": 3},
        "model": {"hidden": 32, "layers": 1, "candidate_hidden": 16},
        "ppo": {"update_epochs": 2, "minibatch_size": 64},
        "seats": {"sharing": "independent", "opponent_mix": {"self": 1.0}},
        "eval": {"every_updates": 0, "deals": 1, "opponents": ["random"], "best_metric": "random"},
        "checkpoint": {"every_updates": 1, "keep_last": 2},
    }
    for k, v in over.items():
        node = data
        *parents, last = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = v
    return from_dict(TrainConfig, data).validate()


def make_runner(cfg, seed=0):
    sampler = SeatSampler(cfg.seats.sharing, cfg.seats.opponent_mix, seed)
    return RolloutRunner(cfg.env, sampler, env_seeds=[seed * 100 + i for i in range(cfg.env.num_envs)],
                         generator=torch.Generator().manual_seed(seed))


def params_of(algo):
    return {pid: torch.cat([p.detach().flatten() for p in pol.parameters()])
            for pid, pol in algo.policies().items()}


# =========================================================================
# Rollout collection
# =========================================================================

class TestRunner:

    def test_self_play_trajectories(self):
        cfg = tiny_config()
        algo = IPPO(cfg)
        trajs, stats = make_runner(cfg).collect(algo.policies(), 200)
        assert stats["rollout/decisions"] >= 200
        assert sum(len(t) for t in trajs) == stats["rollout/decisions"]
        by_episode = {}
        for t in trajs:
            assert t.terminated and not t.truncated
            assert len(t) == 9                                  # 36 moves / 4 seats
            assert all(r == 0 for r in t.rewards[:-1])          # reward only at the end
            for o, a in zip(t.obs, t.actions):
                assert o.mask[0, a], "recorded action must be legal under its mask"
            by_episode.setdefault(id(t) // 1, t)
        # all four seats recorded in self-play, with seat policies
        assert {t.policy_id for t in trajs} == {"seat_0", "seat_1", "seat_2", "seat_3"}

    def test_rewards_are_team_shared_and_zero_sum(self):
        cfg = tiny_config(**{"env.num_envs": 1})
        trajs, _ = make_runner(cfg).collect(IPPO(cfg).policies(), 36)
        assert len(trajs) == 4                                   # exactly one episode
        final = {t.policy_id: t.rewards[-1] for t in trajs}
        assert final["seat_0"] == final["seat_2"] == -final["seat_1"] == -final["seat_3"]

    def test_only_learner_seats_recorded_against_baselines(self):
        cfg = tiny_config(**{"seats.opponent_mix": {"greedy": 1.0}})
        trajs, stats = make_runner(cfg).collect(IPPO(cfg).policies(), 100)
        seats = {t.policy_id for t in trajs}
        assert seats in ({"seat_0", "seat_2"}, {"seat_1", "seat_3"}, {"seat_0", "seat_1", "seat_2", "seat_3"})
        assert stats["rollout/decisions"] == sum(len(t) for t in trajs)
        assert stats["rollout/episodes"] * 18 == stats["rollout/decisions"]   # 2 learner seats × 9

    def test_shared_policy(self):
        cfg = tiny_config(**{"seats.sharing": "shared"})
        algo = IPPO(cfg)
        assert list(algo.policies()) == ["main"]
        trajs, _ = make_runner(cfg).collect(algo.policies(), 50)
        assert {t.policy_id for t in trajs} == {"main"}

    def test_match_mode_episodes(self):
        cfg = tiny_config(**{"env.episode_mode": "match", "env.num_envs": 1, "env.target_score": 5})
        trajs, _ = make_runner(cfg).collect(IPPO(cfg).policies(), 10)
        assert all(t.terminated for t in trajs)
        assert sorted(abs(t.rewards[-1]) for t in trajs) == [1.0] * 4

    def test_collection_is_deterministic(self):
        cfg = tiny_config()
        torch.manual_seed(0)
        algo = IPPO(cfg)
        a, _ = make_runner(cfg, seed=5).collect(algo.policies(), 150)
        b, _ = make_runner(cfg, seed=5).collect(algo.policies(), 150)
        assert [(t.policy_id, t.actions, t.rewards) for t in a] == [(t.policy_id, t.actions, t.rewards) for t in b]


# =========================================================================
# PPO update
# =========================================================================

class TestPPOUpdate:

    def test_update_changes_policy_and_reports_finite_metrics(self):
        cfg = tiny_config(**{"ppo.learning_rate": 3e-3})
        algo = IPPO(cfg)
        trajs, _ = make_runner(cfg).collect(algo.policies(), 400)
        batch = build_batches(trajs, cfg.ppo.gamma, cfg.ppo.gae_lambda)["seat_0"]
        policy = algo.policies()["seat_0"]
        before = torch.cat([p.detach().flatten().clone() for p in policy.parameters()])
        m = ppo_update(policy, algo.optimizers["seat_0"], batch, cfg.ppo, torch.Generator().manual_seed(0))
        after = torch.cat([p.detach().flatten() for p in policy.parameters()])
        assert not torch.equal(before, after)
        for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "grad_norm"):
            assert np.isfinite(m[k]), k
        assert m["approx_kl"] > 0 and m["samples"] == len(batch)

    def test_independent_policies_update_separately(self):
        cfg = tiny_config()
        algo = IPPO(cfg)
        before = params_of(algo)
        trajs, _ = make_runner(cfg).collect(algo.policies(), 100)
        batches = build_batches(trajs, cfg.ppo.gamma, cfg.ppo.gae_lambda)
        del batches["seat_3"]                      # no data for seat 3
        algo.update(batches, progress=0.0)
        after = params_of(algo)
        assert all(not torch.equal(before[p], after[p]) for p in ("seat_0", "seat_1", "seat_2"))
        assert torch.equal(before["seat_3"], after["seat_3"])


# =========================================================================
# Trainer: end to end, determinism, resume, artifacts
# =========================================================================

class TestTrainer:

    def test_smoke_run_writes_artifacts(self, tmp_path):
        cfg = tiny_config(**{"eval.every_updates": 1})
        result = Trainer(cfg, run_dir=tmp_path, echo=False).train()
        assert result["updates"] == 2 and result["decisions"] >= 512
        for name in ("config.yaml", "run.json", "metrics.jsonl", "metrics.csv", "eval.jsonl"):
            assert (tmp_path / name).exists(), name
        ckpts = tmp_path / "checkpoints"
        assert (ckpts / "last.pt").exists() and (ckpts / "best.pt").exists()
        assert len(list(ckpts.glob("ckpt_*.pt"))) == 2
        rows = [json.loads(l) for l in (tmp_path / "metrics.jsonl").read_text().splitlines()]
        assert [r["update"] for r in rows] == [1, 2]
        ev = [json.loads(l) for l in (tmp_path / "eval.jsonl").read_text().splitlines()]
        assert ev[-1]["opponents"]["random"]["illegal_actions"] == 0

    def test_same_seed_same_run(self, tmp_path):
        r1 = Trainer(tiny_config(), run_dir=tmp_path / "a", echo=False)
        r1.train()
        r2 = Trainer(tiny_config(), run_dir=tmp_path / "b", echo=False)
        r2.train()
        for pid, p in params_of(r1.algo).items():
            assert torch.equal(p, params_of(r2.algo)[pid])
        m1 = (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()
        m2 = (tmp_path / "b" / "metrics.jsonl").read_text().splitlines()
        strip = lambda rows: [{k: v for k, v in json.loads(r).items() if k not in ("time_s", "rollout/sps")} for r in rows]
        assert strip(m1) == strip(m2)

    def test_different_seed_different_run(self, tmp_path):
        a = Trainer(tiny_config(), run_dir=tmp_path / "a", echo=False)
        a.train()
        b = Trainer(tiny_config(seed=1), run_dir=tmp_path / "b", echo=False)
        b.train()
        assert not torch.equal(params_of(a.algo)["seat_0"], params_of(b.algo)["seat_0"])

    def test_resume_continues_identically(self, tmp_path):
        cfg = tiny_config(total_decisions=1024)
        full = Trainer(cfg, run_dir=tmp_path / "full", echo=False)
        full.train()
        first = Trainer(cfg, run_dir=tmp_path / "first", echo=False)
        first.train(stop_after_updates=2)          # same schedule, stopped half way
        assert first.update == 2 < full.update
        resumed = Trainer(cfg, run_dir=tmp_path / "resumed", echo=False)
        resumed.load(tmp_path / "first" / "checkpoints" / "last.pt")
        resumed.train()
        assert resumed.update == full.update
        for pid, p in params_of(full.algo).items():
            assert torch.equal(p, params_of(resumed.algo)[pid]), pid


class TestCheckpoints:

    def test_keep_last_and_best(self, tmp_path):
        m = CheckpointManager(tmp_path, keep_last=2)
        for u in range(1, 5):
            m.save(u, {"x": u})
        assert sorted(p.name for p in tmp_path.glob("ckpt_*.pt")) == ["ckpt_000003.pt", "ckpt_000004.pt"]
        assert m.save_best(1, 0.5, {}) and not m.save_best(2, 0.4, {}) and m.save_best(3, 0.6, {})
        assert load_checkpoint(tmp_path / "best.pt")["update"] == 3

    def test_incompatible_checkpoint_refused(self, tmp_path):
        save_atomic({"compat": {"obs_version": 999}}, tmp_path / "old.pt")
        with pytest.raises(ValueError):
            load_checkpoint(tmp_path / "old.pt")


# =========================================================================
# Trained-policy agent: full games, no illegal actions
# =========================================================================

@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    Trainer(tiny_config(), run_dir=d, echo=False).train()
    return d / "checkpoints" / "last.pt"


class TestPolicyAgent:

    @pytest.mark.parametrize("deterministic", [True, False])
    def test_complete_matches_without_illegal_actions(self, checkpoint, deterministic):
        policies, cfg = load_policies_from_checkpoint(checkpoint)
        sim = Simulator()                                        # "raise": illegal → exception
        for seed in range(3):
            lineup = [PolicyAgent(s, policies[f"seat_{s}"], deterministic=deterministic,
                                  zero_match_scores=True, seed=s) if s % 2 == 0
                      else (RandomAgent if seed % 2 else GreedyAgent)(s, seed=s) for s in range(4)]
            result = sim.play_match(lineup, seed=seed)
            assert result.winner in (0, 1) and not result.truncated

    def test_all_learned_lineup_and_env(self, checkpoint):
        policies, _ = load_policies_from_checkpoint(checkpoint)
        lineup = [PolicyAgent(s, policies[f"seat_{s}"]) for s in range(4)]
        assert Simulator().play_match(lineup, seed=1).winner in (0, 1)
        totals = play_env_episode(make_env(episode_mode="match"),
                                  {f"player_{s}": lineup[s] for s in range(4)}, seed=2)
        assert sorted(totals.values()) == [-1.0, -1.0, 1.0, 1.0]

    def test_deterministic_agent_is_reproducible(self, checkpoint):
        policies, _ = load_policies_from_checkpoint(checkpoint)
        run = lambda: Simulator().play_match(
            [PolicyAgent(s, policies[f"seat_{s}"]) if s % 2 == 0 else RandomAgent(s, seed=s)
             for s in range(4)], seed=4)
        assert run() == run()
