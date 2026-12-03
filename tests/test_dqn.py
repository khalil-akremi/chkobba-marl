"""DQN tests: replay buffer, Q-value masking, Bellman targets, exploration,
target updates, action representation, end-to-end runs."""

import numpy as np
import pytest
import torch
from torch import nn

from agents import GreedyAgent, RandomAgent
from evaluation.simulator import Simulator
from marl.algorithms.dqn import DQN, DQNPolicy, bellman_targets, epsilon_at
from marl.buffers.replay import ReplayBuffer, ReplaySample
from marl.buffers.rollout import Trajectory
from marl.cli.common import load_policies_from_checkpoint
from marl.core.config import TrainConfig, from_dict
from marl.envs.preprocessing import CompactObs, compact, to_tensors
from marl.envs.runner import RolloutRunner
from marl.envs.seats import SeatSampler
from marl.evaluation.evaluator import evaluate
from marl.evaluation.policy_agent import PolicyAgent
from marl.models.networks import CandidateQNetwork, masked_max
from marl.training.trainer import Trainer

from test_marl_components import random_env_observations

A = 64


def tiny(**over) -> TrainConfig:
    data = {
        "algo": "dqn", "seed": 0, "total_decisions": 2048, "decisions_per_update": 512,
        "torch_threads": 1, "env": {"num_envs": 4},
        "model": {"hidden": 32, "layers": 1, "candidate_hidden": 16},
        "dqn": {"buffer_size": 4000, "batch_size": 64, "learning_starts": 300,
                "target_update_every": 10, "replay_ratio": 2.0},
        "seats": {"sharing": "independent", "opponent_mix": {"self": 1.0}},
        "eval": {"every_updates": 0, "deals": 1, "opponents": ["random"], "best_metric": "random"},
        "checkpoint": {"every_updates": 2, "keep_last": 2},
    }
    for k, v in over.items():
        node = data
        *parents, last = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = v
    return from_dict(TrainConfig, data).validate()


def obs_rows(n=40):
    pairs = random_env_observations(2)[:n]
    return [compact(f, m) for f, m in pairs]


# =========================================================================
# Replay buffer
# =========================================================================

class TestReplayBuffer:

    def test_add_and_wraparound(self):
        rows = obs_rows(12)
        buf = ReplayBuffer(5, seed=0)
        for k in range(12):
            a = int(np.flatnonzero(rows[k].mask[0])[0])
            buf.add(rows[k], a, float(k), rows[(k + 1) % 12], done=False)
        assert len(buf) == 5 and buf.added == 12 and buf.pos == 12 % 5
        assert sorted(buf.rewards.tolist()) == [7.0, 8.0, 9.0, 10.0, 11.0]   # oldest overwritten

    def test_sampling_only_returns_stored_and_is_seeded(self):
        rows = obs_rows(6)
        def filled(seed):
            buf = ReplayBuffer(100, seed=seed)
            for k in range(6):
                buf.add(rows[k], int(np.flatnonzero(rows[k].mask[0])[0]), float(k), rows[k], done=False)
            return buf
        s1, s2 = filled(3).sample(500), filled(3).sample(500)
        assert set(s1.rewards.tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
        assert len(set(s1.rewards.tolist())) == 6                           # all rows reachable
        np.testing.assert_array_equal(s1.rewards, s2.rewards)
        assert not np.array_equal(s1.rewards, filled(4).sample(500).rewards)

    def test_sample_contents_round_trip(self):
        rows = obs_rows(3)
        buf = ReplayBuffer(10, seed=0)
        a = int(np.flatnonzero(rows[0].mask[0])[-1])
        buf.add(rows[0], a, 0.5, rows[1], done=False)
        s = buf.sample(4)
        np.testing.assert_array_equal(s.obs.cand_card[0], rows[0].cand_card[0])
        np.testing.assert_array_equal(s.obs.cand_capture[0], rows[0].cand_capture[0])
        np.testing.assert_array_equal(s.next_obs.mask[0], rows[1].mask[0])          # next mask kept
        np.testing.assert_allclose(s.obs.base[0], rows[0].base[0], atol=5e-4)       # float16 storage
        assert s.actions[0] == a and s.rewards[0] == 0.5 and s.dones[0] == 0

    def test_terminal_transition_gets_safe_dummy_next(self):
        rows = obs_rows(1)
        buf = ReplayBuffer(4, seed=0)
        buf.add(rows[0], int(np.flatnonzero(rows[0].mask[0])[0]), 1.0, None, done=True)
        s = buf.sample(1)
        assert s.dones[0] == 1 and s.next_obs.mask[0].sum() == 1

    def test_invalid_additions(self):
        rows = obs_rows(2)
        buf = ReplayBuffer(4, seed=0)
        illegal = int(np.flatnonzero(~rows[0].mask[0])[0])
        with pytest.raises(ValueError):
            buf.add(rows[0], illegal, 0.0, rows[1], done=False)
        with pytest.raises(ValueError):
            buf.add(rows[0], int(np.flatnonzero(rows[0].mask[0])[0]), 0.0, None, done=False)
        with pytest.raises(ValueError):
            ReplayBuffer(4, 0).sample(1)

    def test_add_trajectory_links_own_decisions(self):
        cfg = tiny(**{"env.num_envs": 1})
        runner = RolloutRunner(cfg.env, SeatSampler("independent", {"self": 1.0}, 0), env_seeds=[0],
                               generator=torch.Generator().manual_seed(0))
        trajs, _ = runner.collect(DQN(cfg).policies(), 36)
        traj = trajs[0]
        buf = ReplayBuffer(100, seed=0)
        assert buf.add_trajectory(traj) == 9
        for k in range(8):                       # next obs = the same agent's next decision
            np.testing.assert_array_equal(buf._next["mask"][k], traj.obs[k + 1].mask[0])
            assert buf.dones[k] == 0
        assert buf.dones[8] == 1 and buf.rewards[8] == traj.rewards[-1]

    def test_truncated_trajectory(self):
        rows = obs_rows(3)
        acts = [int(np.flatnonzero(r.mask[0])[0]) for r in rows[:2]]
        t = Trajectory("p", obs=rows[:2], actions=acts, log_probs=[0, 0], values=[0, 0], rewards=[0.0, 0.0],
                       truncated=True, final_obs=rows[2])
        buf = ReplayBuffer(10, 0)
        buf.add_trajectory(t)
        assert len(buf) == 2 and buf.dones[1] == 0
        np.testing.assert_array_equal(buf._next["mask"][1], rows[2].mask[0])

    def test_memory_footprint(self):
        assert ReplayBuffer(1000, 0).nbytes() / 1000 < 2300     # bytes per transition


# =========================================================================
# Q-value masking and exploration
# =========================================================================

class TestMasking:

    def setup_method(self):
        self.q = torch.randn(32, A, generator=torch.Generator().manual_seed(0))
        self.mask = torch.zeros(32, A, dtype=torch.bool)
        for i in range(32):
            self.mask[i, : 1 + i % 5] = True

    def test_masked_max_ignores_illegal_values(self):
        q = self.q.clone()
        q[~self.mask] = 1e6
        v, idx = masked_max(q, self.mask)
        assert bool(self.mask.gather(1, idx[:, None]).all())
        ref = torch.stack([self.q[i][self.mask[i]].max() for i in range(32)])
        torch.testing.assert_close(v, ref)

    def test_masked_max_requires_a_legal_action(self):
        with pytest.raises(ValueError):
            masked_max(self.q, torch.zeros_like(self.mask))

    @pytest.mark.parametrize("eps", [0.0, 0.3, 1.0])
    def test_epsilon_greedy_only_picks_legal(self, eps):
        policy = DQNPolicy("p", tiny().model)
        policy.epsilon = eps
        flat, mask = random_env_observations(1)[3]
        base, cand, m = to_tensors(compact(np.repeat(flat[None], 500, 0), np.repeat(mask[None], 500, 0)))
        g = torch.Generator().manual_seed(0)
        actions = policy.act(base, cand, m, generator=g).actions
        assert bool(m.gather(1, actions[:, None]).all())
        if eps == 1.0 and m[0].sum() > 1:
            assert len(set(actions.tolist())) == int(m[0].sum())     # explores every legal move
        if eps == 0.0:
            assert len(set(actions.tolist())) == 1                    # purely greedy

    def test_deterministic_ignores_epsilon(self):
        policy = DQNPolicy("p", tiny().model)
        policy.epsilon = 1.0
        flat, mask = random_env_observations(1)[3]
        base, cand, m = to_tensors(compact(flat, mask))
        greedy = masked_max(policy.q(base, cand), m)[1]
        for _ in range(20):
            assert torch.equal(policy.act(base, cand, m, deterministic=True).actions, greedy)

    def test_epsilon_schedule(self):
        assert epsilon_at(0.0, 1.0, 0.05, 0.4) == 1.0
        assert np.isclose(epsilon_at(0.2, 1.0, 0.05, 0.4), 0.525)
        assert epsilon_at(0.4, 1.0, 0.05, 0.4) == 0.05 == epsilon_at(0.9, 1.0, 0.05, 0.4)


# =========================================================================
# Action representation
# =========================================================================

class TestActionRepresentation:

    def test_slot_indices_change_meaning_between_states(self):
        """Why a per-slot Q-head is unsuitable: slot 0 is a different move in different states."""
        rows = obs_rows(20)
        slot0 = {(int(r.cand_card[0, 0]), int(r.cand_capture[0, 0])) for r in rows}
        assert len(slot0) > 5

    def test_same_move_gets_same_q_in_any_slot(self):
        torch.manual_seed(0)
        net = CandidateQNetwork(217, 32, 1, 16)
        flat, mask = random_env_observations(1)[5]
        base, cand, _ = to_tensors(compact(flat, mask))
        perm = torch.randperm(A)
        torch.testing.assert_close(net(base, cand)[:, perm], net(base, cand[:, perm]))


# =========================================================================
# Bellman targets
# =========================================================================

class TableQ(nn.Module):
    """Q(o', ·) = a fixed row per sample (ignores inputs) — for hand checks."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, base, cand):
        return self.table


def sample_with(next_masks, rewards, dones) -> ReplaySample:
    rows = obs_rows(1) * len(rewards)
    obs = CompactObs.concat(rows)
    nxt = CompactObs(obs.base.copy(), np.where(next_masks, 0, -1).astype(np.int16),
                     np.zeros_like(obs.cand_capture), np.asarray(next_masks))
    return ReplaySample(obs, np.zeros(len(rewards), np.int64), np.asarray(rewards, np.float32),
                        nxt, np.asarray(dones, np.float32))


class TestBellmanTargets:

    def setup_method(self):
        m = np.zeros((3, A), bool)
        m[0, [0, 1]] = True
        m[1, [2]] = True
        m[2, [0]] = True
        self.sample = sample_with(m, rewards=[0.5, -1.0, 2.0], dones=[0, 0, 1])
        target = torch.zeros(3, A)
        target[0, 0], target[0, 1], target[0, 5] = 1.0, 3.0, 99.0     # slot 5 illegal
        target[1, 2], target[1, 3] = -2.0, 50.0                      # slot 3 illegal
        target[2, 0] = 7.0
        online = torch.zeros(3, A)
        online[0, 0], online[0, 1] = 10.0, 0.0                       # online prefers slot 0
        online[1, 2] = 1.0
        self.target, self.online = TableQ(target), TableQ(online)

    def test_vanilla_max_over_legal_next_actions(self):
        y = bellman_targets(self.online, self.target, self.sample, gamma=0.9, double=False)
        torch.testing.assert_close(y, torch.tensor([0.5 + 0.9 * 3.0, -1.0 + 0.9 * -2.0, 2.0]))

    def test_double_dqn_uses_online_argmax_and_target_value(self):
        y = bellman_targets(self.online, self.target, self.sample, gamma=0.9, double=True)
        torch.testing.assert_close(y, torch.tensor([0.5 + 0.9 * 1.0, -1.0 + 0.9 * -2.0, 2.0]))

    def test_terminal_and_gamma(self):
        y0 = bellman_targets(self.online, self.target, self.sample, gamma=0.0, double=False)
        torch.testing.assert_close(y0, torch.tensor([0.5, -1.0, 2.0]))


# =========================================================================
# Learning updates and target network
# =========================================================================

class TestUpdates:

    def test_gradient_steps_fit_a_fixed_sample(self):
        cfg = tiny(**{"dqn.learning_rate": 3e-3})
        algo = DQN(cfg)
        rows = obs_rows(64)
        buf = ReplayBuffer(100, 0)
        for k in range(63):
            buf.add(rows[k], int(np.flatnonzero(rows[k].mask[0])[0]), float(k % 3 - 1), rows[k + 1], done=k % 9 == 8)
        sample = buf.sample(64)
        policy, opt = algo.policies()["seat_0"], algo.optimizers["seat_0"]
        first = algo._gradient_step(policy, opt, sample)["loss"]
        for _ in range(60):
            last = algo._gradient_step(policy, opt, sample)["loss"]
        assert last < first * 0.5

    def test_hard_target_update(self):
        algo = DQN(tiny())
        p = algo.policies()["seat_0"]
        with torch.no_grad():
            for w in p.q.parameters():
                w.add_(1.0)
        assert not all(torch.equal(a, b) for a, b in zip(p.q.parameters(), p.target.parameters()))
        algo._update_target(p)
        assert all(torch.equal(a, b) for a, b in zip(p.q.parameters(), p.target.parameters()))

    def test_soft_target_update(self):
        algo = DQN(tiny(**{"dqn.tau": 0.1}))
        p = algo.policies()["seat_0"]
        before = [t.clone() for t in p.target.parameters()]
        with torch.no_grad():
            for w in p.q.parameters():
                w.add_(1.0)
        algo._update_target(p)
        for b, t, q in zip(before, p.target.parameters(), p.q.parameters()):
            torch.testing.assert_close(t, 0.9 * b + 0.1 * q)

    def test_target_updated_every_n_steps_during_training(self):
        cfg = tiny(**{"dqn.target_update_every": 1000})       # never within this run
        algo = DQN(cfg)
        p = algo.policies()["seat_0"]
        init = [w.clone() for w in p.target.parameters()]
        trajs, _ = RolloutRunner(cfg.env, SeatSampler("independent", {"self": 1.0}, 0), [0, 1, 2, 3],
                                 generator=torch.Generator().manual_seed(0)).collect(algo.policies(), 2000)
        algo.update(algo.prepare(trajs), 0.5)
        assert algo.grad_steps["seat_0"] > 0
        assert all(torch.equal(a, b) for a, b in zip(init, p.target.parameters()))   # frozen
        assert not all(torch.equal(a, b) for a, b in zip(init, p.q.parameters()))    # online moved

    def test_no_learning_before_learning_starts(self):
        algo = DQN(tiny(**{"dqn.learning_starts": 10**6}))
        m = algo.update({"seat_0": 500}, 0.1)
        assert algo.grad_steps["seat_0"] == 0 and "train/loss" not in m


# =========================================================================
# End to end
# =========================================================================

class TestEndToEnd:

    def test_training_run_and_legal_full_games(self, tmp_path):
        result = Trainer(tiny(), run_dir=tmp_path, echo=False).train()
        assert result["decisions"] >= 2048
        policies, cfg = load_policies_from_checkpoint(tmp_path / "checkpoints" / "last.pt")
        assert sorted(policies) == ["seat_0", "seat_1", "seat_2", "seat_3"]
        for seed in range(3):
            lineup = [PolicyAgent(s, policies[f"seat_{s}"], zero_match_scores=True) if s % 2 == seed % 2
                      else (GreedyAgent if seed else RandomAgent)(s, seed=s) for s in range(4)]
            assert Simulator().play_match(lineup, seed=seed).winner in (0, 1)

    def test_same_seed_same_parameters(self, tmp_path):
        a = Trainer(tiny(), run_dir=tmp_path / "a", echo=False)
        a.train()
        b = Trainer(tiny(), run_dir=tmp_path / "b", echo=False)
        b.train()
        for pid in a.algo.policies():
            for x, y in zip(a.algo.policies()[pid].parameters(), b.algo.policies()[pid].parameters()):
                assert torch.equal(x, y)

    def test_evaluate_against_ppo_checkpoint(self, tmp_path):
        from test_mappo import tiny as mappo_tiny
        Trainer(mappo_tiny(), run_dir=tmp_path / "mappo", echo=False).train()
        dqn = Trainer(tiny(), run_dir=tmp_path / "dqn", echo=False)
        dqn.train()
        res = evaluate(dqn.algo.policies(), dqn.cfg,
                       [f"mappo={tmp_path / 'mappo' / 'checkpoints' / 'last.pt'}", "heuristic"], deals=1)
        assert res["mappo"]["illegal_actions_a"] == res["heuristic"]["illegal_actions_a"] == 0
