"""QMIX tests: monotonic mixing, tensor shapes, Q-value computations, team
transitions (sequential decisions), team replay, targets, target updates,
opponent setups, decentralised execution."""

import itertools

import numpy as np
import pytest
import torch
from torch import nn

from agents import RandomAgent
from environment.encoding import NUM_CARDS, REL_STATE_DIM, REL_STATE_SLICES
from evaluation.simulator import Simulator
from marl.algorithms.qmix import QMIX, QMIXPolicy, chosen_agent_qs, team_targets
from marl.buffers.rollout import Trajectory
from marl.buffers.team_replay import TeamReplayBuffer, TeamSample, group_team_episodes, team_transitions
from marl.cli.common import load_policies_from_checkpoint
from marl.core.config import TrainConfig, from_dict
from marl.envs.preprocessing import CompactObs, compact
from marl.envs.runner import RolloutRunner
from marl.envs.seats import SeatSampler
from marl.evaluation.policy_agent import PolicyAgent
from marl.models.mixers import QMixer, VDNMixer
from marl.models.networks import AgentQNetwork
from marl.training.trainer import Trainer

from test_marl_components import random_env_observations

S = REL_STATE_DIM


def tiny(**over) -> TrainConfig:
    data = {
        "algo": "qmix", "seed": 0, "total_decisions": 1536, "decisions_per_update": 512,
        "torch_threads": 1, "env": {"num_envs": 4},
        "model": {"hidden": 32, "layers": 1, "candidate_hidden": 16},
        "qmix": {"buffer_size": 3000, "batch_size": 64, "learning_starts": 200,
                 "target_update_every": 10, "replay_ratio": 2.0, "mixer_embed_dim": 8, "hypernet_hidden": 16},
        "seats": {"sharing": "shared", "opponent_mix": {"self": 1.0}},
        "eval": {"every_updates": 0, "deals": 1, "opponents": ["random"], "best_metric": "random"},
        "checkpoint": {"every_updates": 3, "keep_last": 1},
    }
    for k, v in over.items():
        node = data
        *parents, last = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = v
    return from_dict(TrainConfig, data).validate()


def collect(cfg, n, seed=0, num_envs=None):
    algo = QMIX(cfg)
    runner = RolloutRunner(cfg.env, SeatSampler(cfg.seats.sharing, cfg.seats.opponent_mix, seed),
                           env_seeds=[seed * 100 + i for i in range(num_envs or cfg.env.num_envs)],
                           generator=torch.Generator().manual_seed(seed))
    trajs, _ = runner.collect(algo.policies(), n)
    return algo, trajs


# =========================================================================
# Mixer: monotonicity, dimensions, exact computation
# =========================================================================

class TestMixer:

    def setup_method(self):
        torch.manual_seed(0)
        self.mixer = QMixer(2, S, embed_dim=8, hypernet_hidden=16)
        for p in self.mixer.parameters():         # make raw hypernetwork outputs strongly signed
            nn.init.normal_(p, std=1.0)

    def test_shapes(self):
        q = torch.randn(5, 2)
        s = torch.randn(5, S)
        assert self.mixer(q, s).shape == (5,)
        w1, w2 = self.mixer.weights(s)
        assert w1.shape == (5, 2, 8) and w2.shape == (5, 8, 1)
        with pytest.raises(ValueError):
            self.mixer(torch.randn(5, 3), s)

    def test_mixing_weights_are_non_negative(self):
        w1, w2 = self.mixer.weights(torch.randn(256, S) * 5)
        assert bool((w1 >= 0).all()) and bool((w2 >= 0).all())

    def test_gradient_wrt_agent_values_is_non_negative(self):
        q = (torch.randn(512, 2) * 10).requires_grad_(True)
        s = torch.randn(512, S) * 3
        self.mixer(q, s).sum().backward()
        assert bool((q.grad >= 0).all())

    def test_increasing_any_agent_value_never_decreases_q_tot(self):
        q = torch.randn(256, 2) * 5
        s = torch.randn(256, S)
        base = self.mixer(q, s)
        for j in (0, 1):
            for delta in (0.01, 1.0, 50.0):
                bumped = q.clone()
                bumped[:, j] += delta
                assert bool((self.mixer(bumped, s) >= base - 1e-5).all())

    def test_manual_forward(self):
        q = torch.tensor([[0.3, -1.2]])
        s = torch.randn(1, S)
        w1, w2 = self.mixer.weights(s)
        b1 = self.mixer.hyper_b1(s)
        b2 = self.mixer.hyper_b2(s)
        hidden = nn.functional.elu(q @ w1[0] + b1)
        torch.testing.assert_close(self.mixer(q, s), (hidden @ w2[0] + b2).view(-1))

    def test_individual_greedy_maximises_q_tot(self):
        """IGM: argmax of each agent's utility = argmax of Q_tot over joint actions."""
        g = torch.Generator().manual_seed(1)
        for _ in range(20):
            u0, u1 = torch.randn(5, generator=g), torch.randn(4, generator=g)
            s = torch.randn(1, S, generator=g)
            joint = torch.tensor(list(itertools.product(u0.tolist(), u1.tolist())))
            q_tot = self.mixer(joint, s.expand(len(joint), -1))
            best = joint[q_tot.argmax()]
            assert best[0] == u0.max() and best[1] == u1.max()

    def test_vdn_is_a_sum(self):
        q = torch.randn(7, 2)
        torch.testing.assert_close(VDNMixer(2)(q, None), q.sum(-1))


class TestAgentNetwork:

    def test_wait_head_and_candidate_shapes(self):
        net = AgentQNetwork(217, 32, 1, 16)
        flat, mask = random_env_observations(1)[0]
        from marl.envs.preprocessing import to_tensors
        base, cand, _ = to_tensors(compact(flat, mask))
        assert net(base, cand).shape == (1, 64) and net.wait_value(base).shape == (1,)


# =========================================================================
# Team transitions (sequential decisions)
# =========================================================================

class TestTeamTransitions:

    def test_structure_of_one_round(self):
        cfg = tiny(**{"env.num_envs": 1})
        algo, trajs = collect(cfg, 36)
        groups = group_team_episodes(trajs)
        assert len(groups) == 2                                   # two teams, one episode
        for (_, team), partners in groups.items():
            ts = team_transitions(partners)
            assert len(ts) == 18                                 # 9 + 9 team decision points
            assert [t.active for t in ts] == [ts[0].active, 1 - ts[0].active] * 9   # partners alternate
            assert all(not t.done for t in ts[:-1]) and ts[-1].done
            assert all(t.reward == 0 for t in ts[:-1])
            assert ts[-1].reward == sum(partners[0].rewards)    # team reward counted once
            for t in ts:
                assert t.obs[t.active].mask[0, t.action]         # actor: legal move
                assert not t.obs[1 - t.active].mask[0].any()     # partner: WAIT only
                # team-perspective state: relative seat 0 is the team's lower seat
                hand_bits = t.state[REL_STATE_SLICES["hands"]][:NUM_CARDS]
                np.testing.assert_array_equal(hand_bits, t.obs[0].base[0, :NUM_CARDS])
            for t, n in zip(ts[:-1], ts[1:]):                    # next = following team decision
                np.testing.assert_array_equal(t.next_state, n.state)
                assert t.next_active == n.active

    def test_rewards_follow_exact_step_timing(self):
        rows = [compact(f, m) for f, m in random_env_observations(1)[:4]]
        waiting = CompactObs(rows[0].base, np.full((1, 64), -1, np.int16), np.zeros((1, 64), np.int64),
                             np.zeros((1, 64), bool))
        def traj(seat, steps, obs):
            a = [int(np.flatnonzero(o.mask[0])[0]) for o in obs]
            return Trajectory("main", obs=obs, actions=a, log_probs=[0] * 2, values=[0] * 2,
                              rewards=[0.0, 0.7], terminated=True, seat=seat, episode=1, steps=steps,
                              partner_obs=[waiting] * 2, team_states=[np.zeros(S, np.float32)] * 2,
                              team_reward_events=[(3, 0.2), (6, 0.5)])
        ts = team_transitions([traj(0, [0, 4], rows[:2]), traj(2, [2, 6], rows[2:])])
        # team decisions at steps 0, 2, 4, 6: event@3 → decision@2, event@6 → decision@6
        assert [t.reward for t in ts] == [0.0, 0.2, 0.0, 0.5]

    def test_requires_both_partners(self):
        cfg = tiny(**{"env.num_envs": 1})
        _, trajs = collect(cfg, 36)
        with pytest.raises(ValueError):
            team_transitions(trajs[:1])
        a, b = sorted([t for t in trajs if t.seat in (0, 1)], key=lambda t: t.seat)
        with pytest.raises(ValueError):
            team_transitions([a, b])                              # not partners


# =========================================================================
# Team replay buffer
# =========================================================================

class TestTeamReplay:

    def _transitions(self):
        cfg = tiny(**{"env.num_envs": 1})
        _, trajs = collect(cfg, 36)
        return [t for g in group_team_episodes(trajs).values() for t in team_transitions(g)]

    def test_add_sample_shapes(self):
        ts = self._transitions()
        buf = TeamReplayBuffer(100, seed=0)
        for t in ts:
            buf.add(t)
        s = buf.sample(32)
        assert s.state.shape == (32, S) and s.next_state.shape == (32, S)
        assert s.obs[0].base.shape == (32, 217) and s.obs[1].mask.shape == (32, 64)
        assert s.active.shape == s.actions.shape == s.rewards.shape == s.dones.shape == (32,)
        for i in range(32):                                       # stored invariants survive
            assert s.obs[s.active[i]].mask[i, s.actions[i]]
            assert not s.obs[1 - s.active[i]].mask[i].any()
            if s.dones[i]:
                assert s.next_obs[0].mask[i].sum() == 1          # safe dummy for masked max

    def test_wraparound_and_seeded_sampling(self):
        ts = self._transitions()
        buf = TeamReplayBuffer(10, seed=3)
        for t in ts:
            buf.add(t)
        assert len(buf) == 10 and buf.added == len(ts)
        b2 = TeamReplayBuffer(10, seed=3)
        for t in ts:
            b2.add(t)
        np.testing.assert_array_equal(buf.sample(50).actions, b2.sample(50).actions)

    def test_invalid_transitions_rejected(self):
        t = self._transitions()[0]
        buf = TeamReplayBuffer(4, 0)
        illegal = int(np.flatnonzero(~t.obs[t.active].mask[0])[0])
        bad = type(t)(**{**t.__dict__, "action": illegal})
        with pytest.raises(ValueError):
            buf.add(bad)
        swapped = type(t)(**{**t.__dict__, "active": 1 - t.active})
        with pytest.raises(ValueError):
            buf.add(swapped)

    def test_memory_per_transition(self):
        assert TeamReplayBuffer(1000, 0).nbytes() / 1000 < 7000


# =========================================================================
# Q-value calculations and targets
# =========================================================================

class StubAgent(nn.Module):
    """Fixed candidate table and WAIT values (ignores inputs except batch size)."""

    def __init__(self, table, wait):
        super().__init__()
        self.table, self.wait = table, wait

    def forward(self, base, cand):
        return self.table[: len(base)]

    def wait_value(self, base):
        return self.wait[: len(base)]


def stub_sample(next_masks, next_active, rewards, dones, active, actions):
    row = compact(*random_env_observations(1)[0])
    b = len(rewards)
    def obs_with(masks):
        m = np.asarray(masks)
        return CompactObs(np.repeat(row.base, b, 0), np.where(m, 0, -1).astype(np.int16),
                          np.zeros((b, 64), np.int64), m)
    empty = np.zeros((b, 64), bool)
    act_masks = np.zeros((b, 64), bool)
    act_masks[np.arange(b), actions] = True
    obs = tuple(obs_with(np.where((np.asarray(active) == j)[:, None], act_masks, empty)) for j in (0, 1))
    nobs = tuple(obs_with(np.where((np.asarray(next_active) == j)[:, None], next_masks, empty)) for j in (0, 1))
    return TeamSample(np.zeros((b, S), np.float32), obs, np.asarray(active), np.asarray(actions),
                      np.asarray(rewards, np.float32), np.zeros((b, S), np.float32), nobs,
                      np.asarray(next_active), np.asarray(dones, np.float32))


class TestQValues:

    def test_chosen_agent_qs(self):
        table = torch.arange(2 * 64, dtype=torch.float32).view(2, 64)
        wait = torch.tensor([-1.0, -2.0])
        sample = stub_sample(np.ones((2, 64), bool), [0, 0], [0, 0], [0, 0], active=[0, 1], actions=[3, 5])
        qs = chosen_agent_qs(StubAgent(table, wait), sample)
        # row 0: agent 0 acts (slot 3), agent 1 waits; row 1: agent 0 waits, agent 1 acts (slot 5)
        torch.testing.assert_close(qs, torch.tensor([[3.0, -1.0], [-2.0, 64.0 + 5.0]]))

    def _policy_with(self, target_table, target_wait, online_table):
        p = QMIXPolicy("main", tiny(**{"qmix.mixer": "vdn"}))
        p.target_agent = StubAgent(target_table, target_wait)
        p.agent = StubAgent(online_table, target_wait)
        return p

    def setup_method(self):
        m = np.zeros((3, 64), bool)
        m[0, [0, 1]] = True
        m[1, [2]] = True
        m[2, [0]] = True
        self.sample = stub_sample(m, next_active=[0, 1, 0], rewards=[0.5, -1.0, 2.0], dones=[0, 0, 1],
                                  active=[0, 0, 0], actions=[0, 0, 0])
        target = torch.zeros(3, 64)
        target[0, 0], target[0, 1], target[0, 9] = 1.0, 3.0, 99.0      # slot 9 illegal
        target[1, 2], target[1, 3] = -2.0, 50.0                        # slot 3 illegal
        target[2, 0] = 7.0
        online = torch.zeros(3, 64)
        online[0, 0] = 10.0                                            # online prefers slot 0
        online[1, 2] = 1.0
        self.wait = torch.tensor([0.25, 0.5, 4.0])
        self.target, self.online = target, online

    def test_vanilla_team_target(self):
        p = self._policy_with(self.target, self.wait, self.online)
        y = team_targets(p, self.sample, gamma=0.9, double=False)
        # VDN: next Q_tot = best legal move of the acting agent + WAIT of the partner
        expected = torch.tensor([0.5 + 0.9 * (3.0 + 0.25), -1.0 + 0.9 * (-2.0 + 0.5), 2.0])
        torch.testing.assert_close(y, expected)

    def test_double_q_team_target(self):
        p = self._policy_with(self.target, self.wait, self.online)
        y = team_targets(p, self.sample, gamma=0.9, double=True)
        expected = torch.tensor([0.5 + 0.9 * (1.0 + 0.25), -1.0 + 0.9 * (-2.0 + 0.5), 2.0])
        torch.testing.assert_close(y, expected)


# =========================================================================
# Updates and target networks
# =========================================================================

class TestUpdates:

    def test_gradient_steps_fit_a_fixed_sample(self):
        cfg = tiny(**{"qmix.learning_rate": 3e-3})
        algo, trajs = collect(cfg, 300)
        new = algo.prepare(trajs)
        sample = algo.buffers["main"].sample(64)
        p, opt = algo.policies()["main"], algo.optimizers["main"]
        first = algo._gradient_step(p, opt, sample)["loss"]
        for _ in range(60):
            last = algo._gradient_step(p, opt, sample)["loss"]
        assert new["main"] > 0 and last < first * 0.5

    def test_hard_target_update_copies_agent_and_mixer(self):
        algo = QMIX(tiny())
        p = algo.policies()["main"]
        with torch.no_grad():
            for w in p.learnable_parameters():
                w.add_(1.0)
        algo.update_targets(p)
        for tgt, src in ((p.target_agent, p.agent), (p.target_mixer, p.mixer)):
            assert all(torch.equal(a, b) for a, b in zip(tgt.parameters(), src.parameters()))

    def test_soft_target_update(self):
        algo = QMIX(tiny(**{"qmix.tau": 0.2}))
        p = algo.policies()["main"]
        before = [t.clone() for t in p.target_mixer.parameters()]
        with torch.no_grad():
            for w in p.mixer.parameters():
                w.add_(1.0)
        algo.update_targets(p)
        for b, t, s in zip(before, p.target_mixer.parameters(), p.mixer.parameters()):
            torch.testing.assert_close(t, 0.8 * b + 0.2 * s)

    def test_targets_frozen_between_updates(self):
        cfg = tiny(**{"qmix.target_update_every": 10**6})
        algo, trajs = collect(cfg, 400)
        p = algo.policies()["main"]
        init = [w.clone() for w in p.target_mixer.parameters()]
        algo.update(algo.prepare(trajs), 0.5)
        assert algo.grad_steps["main"] > 0
        assert all(torch.equal(a, b) for a, b in zip(init, p.target_mixer.parameters()))


# =========================================================================
# Opponent setups
# =========================================================================

class TestOpponentSetups:

    def test_independent_sharing_rejected(self):
        with pytest.raises(ValueError):
            tiny(**{"seats.sharing": "independent"})

    def test_self_play_shared_learner_sees_both_teams(self):
        algo, trajs = collect(tiny(**{"env.num_envs": 1}), 36)
        assert {k[1] for k in group_team_episodes(trajs)} == {0, 1}
        assert algo.prepare(trajs)["main"] == 36

    def test_self_play_two_team_learners(self):
        algo, trajs = collect(tiny(**{"seats.sharing": "team", "env.num_envs": 1}), 36)
        assert algo.prepare(trajs) == {"team_0": 18, "team_1": 18}

    @pytest.mark.parametrize("opponent", ["random", "heuristic"])
    def test_against_fixed_baseline(self, opponent):
        algo, trajs = collect(tiny(**{"seats.opponent_mix": {opponent: 1.0}, "env.num_envs": 1}), 18)
        assert len({t.seat % 2 for t in trajs}) == 1               # only the learner team recorded
        assert algo.prepare(trajs)["main"] == 18

    def test_against_frozen_learned_opponent(self, tmp_path):
        Trainer(tiny(algo="ippo", **{"seats.sharing": "independent"}), run_dir=tmp_path / "ippo", echo=False).train()
        spec = f"ippo={tmp_path / 'ippo' / 'checkpoints' / 'last.pt'}"
        cfg = tiny(**{"seats.opponent_mix": {spec: 1.0}})
        res = Trainer(cfg, run_dir=tmp_path / "qmix", echo=False).train()
        assert res["decisions"] >= cfg.total_decisions


# =========================================================================
# End to end and decentralised execution
# =========================================================================

class TestEndToEnd:

    def test_train_and_play_without_mixer(self, tmp_path):
        Trainer(tiny(), run_dir=tmp_path, echo=False).train()
        policies, _ = load_policies_from_checkpoint(tmp_path / "checkpoints" / "last.pt")

        def forbidden(*a, **k):
            raise AssertionError("mixer used during decentralised execution")

        policies["main"].mixer.forward = forbidden
        lineup = [PolicyAgent(s, policies["main"]) if s % 2 == 0 else RandomAgent(s, seed=s) for s in range(4)]
        assert Simulator().play_match(lineup, seed=0).winner in (0, 1)

    def test_same_seed_same_parameters(self, tmp_path):
        a = Trainer(tiny(), run_dir=tmp_path / "a", echo=False)
        a.train()
        b = Trainer(tiny(), run_dir=tmp_path / "b", echo=False)
        b.train()
        for x, y in zip(a.algo.policies()["main"].parameters(), b.algo.policies()["main"].parameters()):
            assert torch.equal(x, y)
