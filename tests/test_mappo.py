"""MAPPO tests: centralised critic, CTDE information boundaries, turn-based
rollouts, value normalisation, updates, sharing modes, end-to-end runs."""

import copy
import inspect
import random

import numpy as np
import pytest
import torch

from agents import RandomAgent
from agents.observation import Observation
from environment.encoding import (
    NUM_CARDS, REL_STATE_DIM, REL_STATE_SLICES, encode_observation, encode_state,
    encode_state_relative,
)
from evaluation.simulator import Simulator
from game.game_engine import GameEngine
from marl.algorithms import make_algorithm
from marl.algorithms.mappo import MAPPO
from marl.algorithms.ppo_common import ActorCriticPolicy, ppo_update
from marl.buffers.rollout import Trajectory, build_batches, compute_gae
from marl.cli.common import load_policies_from_checkpoint
from marl.core.config import TrainConfig, from_dict
from marl.envs.preprocessing import compact, to_tensors
from marl.envs.runner import RolloutRunner
from marl.envs.seats import SeatSampler, policy_ids, seat_policy_id
from marl.evaluation.evaluator import evaluate, parse_opponent
from marl.evaluation.policy_agent import PolicyAgent
from marl.models.value_norm import ValueNorm
from marl.training.trainer import Trainer

from engine_helpers import hide_and_shuffle_unknown_cards


def tiny(**over) -> TrainConfig:
    data = {
        "algo": "mappo", "seed": 0, "total_decisions": 512, "decisions_per_update": 256,
        "torch_threads": 1, "env": {"num_envs": 3},
        "model": {"hidden": 32, "layers": 1, "candidate_hidden": 16},
        "ppo": {"update_epochs": 2, "minibatch_size": 64, "value_norm": True},
        "seats": {"sharing": "shared", "opponent_mix": {"self": 1.0}},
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


def runner_for(cfg, seed=0):
    return RolloutRunner(cfg.env, SeatSampler(cfg.seats.sharing, cfg.seats.opponent_mix, seed),
                         env_seeds=[seed * 100 + i for i in range(cfg.env.num_envs)],
                         generator=torch.Generator().manual_seed(seed))


def mid_game_engine(seed=3, moves=17):
    e = GameEngine(seed=seed)
    e.start_match()
    rng = random.Random(seed)
    for _ in range(moves):
        e.step(rng.choice(e.get_legal_actions()))
    return e


# =========================================================================
# Seat-relative global state
# =========================================================================

class TestRelativeState:

    def test_perspective_zero_equals_absolute_state(self):
        e = mid_game_engine()
        np.testing.assert_array_equal(encode_state_relative(e, 0), encode_state(e))

    @pytest.mark.parametrize("p", range(4))
    def test_rotation(self, p):
        e = mid_game_engine(moves=13)
        s = encode_state_relative(e, p)
        hands = s[REL_STATE_SLICES["hands"]].reshape(4, NUM_CARDS)
        for r in range(4):
            seat = (p + r) % 4
            assert {i for i in np.flatnonzero(hands[r])} == {c.id for c in e.players[seat].hand}
        cur = s[REL_STATE_SLICES["current_player"]]
        assert cur[(e.current_player_id - p) % 4] == 1 and cur.sum() == 1

    def test_contains_hidden_information(self):
        e = mid_game_engine()
        me = e.current_player_id
        other = hide_and_shuffle_unknown_cards(e, me, seed=1)
        assert not np.array_equal(encode_state_relative(e, me), encode_state_relative(other, me))
        # ...whereas the acting player's observation is unchanged
        np.testing.assert_array_equal(encode_observation(e, me), encode_observation(other, me))


# =========================================================================
# CTDE: no centralised information reaches the actor
# =========================================================================

class TestCTDEBoundary:

    def test_act_has_no_state_input(self):
        params = inspect.signature(ActorCriticPolicy.act).parameters
        assert "state" not in params and "critic_x" not in params
        assert set(inspect.signature(PolicyAgent.select_action).parameters) == {"self", "observation"}

    @pytest.mark.parametrize("seed", range(6))
    def test_actor_invariant_to_hidden_cards_critic_is_not(self, seed):
        torch.manual_seed(seed)
        policy = ActorCriticPolicy("main", tiny().model, critic_kind="global")
        e = mid_game_engine(seed=seed, moves=5 + seed * 3)
        me = e.current_player_id
        other = hide_and_shuffle_unknown_cards(e, me, seed)

        def actor_and_value(engine):
            obs = Observation.from_engine(engine)
            from environment.encoding import encode_from_observation, legal_mask_from_observation
            base, cand, mask = to_tensors(compact(encode_from_observation(obs), legal_mask_from_observation(obs)))
            state = torch.as_tensor(encode_state_relative(engine, me))[None]
            with torch.no_grad():
                return policy.actor(base, cand), policy.value(policy.critic_features(base, state))

        logits_a, v_a = actor_and_value(e)
        logits_b, v_b = actor_and_value(other)
        torch.testing.assert_close(logits_a, logits_b, rtol=0, atol=0)
        if not np.array_equal(encode_state_relative(e, me), encode_state_relative(other, me)):
            assert not torch.equal(v_a, v_b)

    def test_execution_never_calls_the_critic(self, tmp_path):
        Trainer(tiny(), run_dir=tmp_path, echo=False).train()
        policies, _ = load_policies_from_checkpoint(tmp_path / "checkpoints" / "last.pt")

        def forbidden(*a, **k):
            raise AssertionError("critic used during decentralised execution")

        for p in policies.values():
            p.critic.forward = forbidden
        lineup = [PolicyAgent(s, policies["main"]) if s % 2 == 0 else RandomAgent(s, seed=s) for s in range(4)]
        assert Simulator().play_match(lineup, seed=0).winner in (0, 1)

    def test_global_critic_requires_state(self):
        p = ActorCriticPolicy("main", tiny().model, critic_kind="global")
        with pytest.raises(ValueError):
            p.critic_features(torch.zeros(1, 217), None)


# =========================================================================
# Turn-based rollouts with a centralised critic
# =========================================================================

class TestTurnBasedRollouts:

    def test_states_recorded_per_own_decision(self):
        cfg = tiny()
        algo = MAPPO(cfg)
        trajs, stats = runner_for(cfg).collect(algo.policies(), 100)
        for t in trajs:
            assert len(t.states) == len(t) == 9
            states = np.stack(t.states)
            assert states.shape == (9, REL_STATE_DIM)
            # the agent is the player to move at each of its decision states
            assert np.all(states[:, REL_STATE_SLICES["current_player"]][:, 0] == 1)
            # own hand in the critic's state = own hand in the actor's observation
            for o, s in zip(t.obs, states):
                np.testing.assert_array_equal(s[REL_STATE_SLICES["hands"]][:NUM_CARDS], o.base[0, :NUM_CARDS])
            # consecutive own decisions are 4 moves apart: other agents' turns
            # (inactive periods) produce no samples
            moves = states[:, REL_STATE_SLICES["progress"]][:, 1] * 36
            np.testing.assert_allclose(np.diff(moves), 4, atol=1e-4)

    def test_gae_bootstraps_within_each_agents_stream(self):
        cfg = tiny()
        trajs, _ = runner_for(cfg).collect(MAPPO(cfg).policies(), 60)
        batch = build_batches(trajs, 0.9, 0.8)["main"]
        offset = 0
        for t in trajs:
            adv, ret = compute_gae(np.asarray(t.rewards, np.float32), np.asarray(t.values, np.float32),
                                   0.9, 0.8, t.terminated, t.bootstrap_value)
            np.testing.assert_allclose(batch.advantages[offset:offset + len(t)], adv, rtol=1e-6)
            offset += len(t)
        assert batch.states.shape == (offset, REL_STATE_DIM)

    def test_ippo_runner_records_no_states(self):
        cfg = tiny(algo="ippo")
        trajs, _ = runner_for(cfg).collect(make_algorithm(cfg).policies(), 50)
        assert all(t.states == [] for t in trajs)
        assert build_batches(trajs, 0.99, 0.95)["main"].states is None

    def test_truncation_bootstraps_with_centralised_value(self):
        cfg = tiny(**{"env.episode_mode": "match", "env.target_score": 1000, "env.max_rounds": 1,
                      "env.num_envs": 1})
        trajs, _ = runner_for(cfg).collect(MAPPO(cfg).policies(), 10)
        assert len(trajs) == 4 and all(t.truncated and not t.terminated for t in trajs)
        assert all(np.isfinite(t.bootstrap_value) for t in trajs)
        assert all(r == 0 for t in trajs for r in t.rewards)


# =========================================================================
# Value normalisation
# =========================================================================

class TestValueNorm:

    def test_first_update_is_debiased(self):
        vn = ValueNorm()
        x = torch.tensor([1.0, 3.0, 5.0, 7.0])
        vn.update(x)
        mean, var = vn.mean_var()
        assert torch.isclose(mean, x.mean()) and torch.isclose(var, x.var(unbiased=False))

    def test_inverse(self):
        vn = ValueNorm()
        vn.update(torch.randn(1000) * 3 + 2)
        x = torch.randn(50)
        torch.testing.assert_close(vn.denormalize(vn.normalize(x)), x)

    def test_tracks_shifting_targets(self):
        vn = ValueNorm(beta=0.9)
        for _ in range(200):
            vn.update(torch.randn(256) * 0.5 + 4.0)
        mean, var = vn.mean_var()
        assert abs(mean.item() - 4.0) < 0.1 and abs(var.item() - 0.25) < 0.05

    def test_policy_value_is_in_return_units(self):
        p = ActorCriticPolicy("main", tiny().model, critic_kind="local", value_norm=True)
        p.value_norm.update(torch.tensor([10.0, 20.0]))
        x = torch.randn(4, 217)
        torch.testing.assert_close(p.value(x), p.value_norm.denormalize(p.value_raw(x)))

    def test_ippo_checkpoint_keys_unchanged_without_value_norm(self):
        p = ActorCriticPolicy("seat_0", tiny().model)
        assert not any(k.startswith("value_norm") for k in p.state_dict())


# =========================================================================
# Training updates
# =========================================================================

class TestUpdates:

    def test_repeated_updates_fit_the_batch(self):
        cfg = tiny(**{"ppo.learning_rate": 3e-3, "ppo.update_epochs": 4})
        algo = MAPPO(cfg)
        trajs, _ = runner_for(cfg).collect(algo.policies(), 400)
        batch = build_batches(trajs, cfg.ppo.gamma, cfg.ppo.gae_lambda)["main"]
        policy, opt = algo.policies()["main"], algo.optimizers["main"]
        g = torch.Generator().manual_seed(0)
        first = ppo_update(policy, opt, batch, cfg.ppo, g)
        for _ in range(6):
            last = ppo_update(policy, opt, batch, cfg.ppo, g)
        assert last["value_loss"] < first["value_loss"]
        assert first["approx_kl"] > 0 and np.isfinite(last["policy_loss"])

    def test_policy_gradient_direction(self):
        """With a positive advantage on one action, its probability rises."""
        cfg = tiny(**{"ppo.learning_rate": 1e-2, "ppo.entropy_coef": 0.0, "ppo.normalize_advantages": False,
                      "ppo.update_epochs": 1})
        algo = MAPPO(cfg)
        trajs, _ = runner_for(cfg).collect(algo.policies(), 30)
        batch = build_batches(trajs, 0.99, 0.95)["main"]
        multi = np.flatnonzero(batch.obs.mask.sum(1) >= 2)[:1]
        sub = type(batch)(batch.obs.index(multi), batch.actions[multi], batch.log_probs[multi],
                          batch.values[multi], np.ones(1, np.float32), batch.returns[multi],
                          batch.states[multi])
        policy = algo.policies()["main"]
        base, cand, mask = to_tensors(sub.obs)
        before = policy.distribution(base, cand, mask).log_prob(torch.as_tensor(sub.actions)).item()
        ppo_update(policy, algo.optimizers["main"], sub, cfg.ppo, torch.Generator().manual_seed(0))
        after = policy.distribution(base, cand, mask).log_prob(torch.as_tensor(sub.actions)).item()
        assert after > before


# =========================================================================
# Parameter sharing modes
# =========================================================================

class TestSharing:

    @pytest.mark.parametrize("sharing, ids", [
        ("shared", ["main"]), ("team", ["team_0", "team_1"]),
        ("independent", ["seat_0", "seat_1", "seat_2", "seat_3"]),
    ])
    def test_policy_ids(self, sharing, ids):
        assert policy_ids(sharing) == ids
        assert list(MAPPO(tiny(**{"seats.sharing": sharing})).policies()) == ids

    def test_team_sharing_maps_partners_together(self):
        assert [seat_policy_id("team", s) for s in range(4)] == ["team_0", "team_1", "team_0", "team_1"]
        cfg = tiny(**{"seats.sharing": "team"})
        trajs, _ = runner_for(cfg).collect(MAPPO(cfg).policies(), 40)
        assert {t.policy_id for t in trajs} == {"team_0", "team_1"}


# =========================================================================
# End to end
# =========================================================================

class TestEndToEnd:

    def test_deterministic_and_resumable(self, tmp_path):
        cfg = tiny(total_decisions=1024)
        a = Trainer(cfg, run_dir=tmp_path / "a", echo=False)
        a.train()
        b = Trainer(cfg, run_dir=tmp_path / "b", echo=False)
        b.train(stop_after_updates=2)
        c = Trainer(cfg, run_dir=tmp_path / "c", echo=False)
        c.load(tmp_path / "b" / "checkpoints" / "last.pt")
        c.train()
        pa = torch.cat([p.flatten() for p in a.algo.policies()["main"].state_dict().values()])
        pc = torch.cat([p.flatten() for p in c.algo.policies()["main"].state_dict().values()])
        assert torch.equal(pa, pc)        # includes ValueNorm buffers

    def test_evaluate_against_a_trained_checkpoint(self, tmp_path):
        ippo_dir = tmp_path / "ippo"
        Trainer(tiny(algo="ippo", **{"seats.sharing": "independent", "ppo.value_norm": False}),
                run_dir=ippo_dir, echo=False).train()
        mappo = Trainer(tiny(), run_dir=tmp_path / "mappo", echo=False)
        mappo.train()
        spec = f"ippo={ippo_dir / 'checkpoints' / 'last.pt'}"
        assert parse_opponent(spec) == ("ippo", str(ippo_dir / "checkpoints" / "last.pt"))
        res = evaluate(mappo.algo.policies(), mappo.cfg, [spec, "random"], deals=1)
        assert set(res) == {"ippo", "random"}
        assert res["ippo"]["illegal_actions_a"] == res["ippo"]["illegal_actions_b"] == 0
        assert res["ippo"]["matches"] == 2

    def test_bad_opponent_spec(self):
        with pytest.raises(ValueError):
            parse_opponent("minimax")


class TestCompareCLI:

    def test_compare_groups_and_cross_play(self, tmp_path):
        import json
        from marl.cli import compare
        for algo, sharing in (("ippo", "independent"), ("mappo", "shared")):
            for s in (0, 1):
                cfg = tiny(algo=algo, seed=s, **{"seats.sharing": sharing,
                                                 "ppo.value_norm": algo == "mappo"})
                Trainer(cfg, run_dir=tmp_path / algo / f"run_s{s}", echo=False).train()
        out = tmp_path / "cmp"
        compare.main(["--group", f"ippo={tmp_path / 'ippo' / 'run_s*'}",
                      "--group", f"mappo={tmp_path / 'mappo' / 'run_s*'}",
                      "--opponents", "random", "--cross", "mappo:ippo",
                      "--deals", "1", "--cross-deals", "1", "--workers", "1", "--out", str(out)])
        report = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        agg = report["aggregate"]
        assert agg["ippo"]["random"]["seeds_or_pairs"] == 2
        assert agg["mappo"]["ippo"]["seeds_or_pairs"] == 4          # 2 MAPPO × 2 IPPO runs
        assert agg["mappo"]["ippo"]["matches"] == 8
        assert all(v["illegal_actions"] == 0 for g in agg.values() for v in g.values())
        assert (out / "summary.md").exists()
