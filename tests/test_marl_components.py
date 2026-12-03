"""Unit tests for the RL infrastructure used by IPPO."""

import random

import numpy as np
import pytest
import torch

from agents.observation import Observation
from environment import env as make_env
from environment.encoding import (
    MAX_ACTIONS, OBS_DIM, OBS_SLICES, encode_from_observation, encode_observation,
)
from game.game_engine import GameEngine
from marl.buffers.rollout import Trajectory, build_batches, compute_gae
from marl.core.config import TrainConfig, apply_overrides, from_dict, load_config
from marl.core.seeding import derive_seed
from marl.envs.preprocessing import BASE_DIM, CompactObs, compact, expand_flat, to_tensors
from marl.models.distributions import MaskedCategorical
from marl.models.networks import CandidateActor


def random_env_observations(n_seeds=3, mode="round"):
    """(flat obs, mask) pairs for acting agents along random episodes."""
    out = []
    for seed in range(n_seeds):
        e = make_env(episode_mode=mode)
        e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for agent in e.agent_iter():
            obs, _, term, trunc, _ = e.last()
            if term or trunc:
                e.step(None)
                continue
            out.append((obs["observation"], obs["action_mask"]))
            e.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    return out


# =========================================================================
# Observation preprocessing
# =========================================================================

class TestPreprocessing:

    def test_base_dim(self):
        assert BASE_DIM == 217 and BASE_DIM + MAX_ACTIONS * 80 == OBS_DIM

    def test_compact_round_trip_is_exact(self):
        pairs = random_env_observations()
        flat = np.stack([p[0] for p in pairs])
        mask = np.stack([p[1] for p in pairs])
        c = compact(flat, mask)
        np.testing.assert_array_equal(expand_flat(c), flat)
        np.testing.assert_array_equal(c.mask, mask.astype(bool))
        assert c.base.nbytes + c.cand_card.nbytes + c.cand_capture.nbytes + c.mask.nbytes < flat.nbytes / 10

    def test_tensors_shapes_and_mask(self):
        flat, mask = random_env_observations(1)[0]
        base, cand, m = to_tensors(compact(flat, mask))
        assert base.shape == (1, BASE_DIM) and cand.shape == (1, MAX_ACTIONS, 80) and m.dtype == torch.bool
        assert int(m.sum()) == int(mask.sum())

    def test_mask_and_candidates_must_agree(self):
        flat, mask = random_env_observations(1)[0]
        bad = mask.copy()
        bad[np.flatnonzero(mask == 0)[0]] = 1
        with pytest.raises(ValueError):
            compact(flat, bad)

    def test_concat_and_index(self):
        pairs = random_env_observations(1)[:5]
        parts = [compact(f, m) for f, m in pairs]
        joined = CompactObs.concat(parts)
        assert len(joined) == 5
        np.testing.assert_array_equal(joined.index(slice(2, 3)).base, parts[2].base)

    @pytest.mark.parametrize("seed", range(5))
    def test_observation_encoder_matches_engine_encoder(self, seed):
        engine = GameEngine(seed=seed, target_score=11)
        engine.start_match()
        rng = random.Random(seed)
        while not engine.match_over:
            while not engine.round_over:
                obs = Observation.from_engine(engine)
                np.testing.assert_array_equal(
                    encode_observation(engine, obs.player_id),
                    encode_from_observation(obs, engine.target_score))
                engine.step(rng.choice(engine.get_legal_actions()))
            if not engine.match_over:
                engine.start_round()

    def test_zero_match_scores(self):
        engine = GameEngine(seed=0)
        engine.start_match()
        engine.match_scores = {0: 10, 1: 5}
        obs = Observation.from_engine(engine)
        full = encode_from_observation(obs, 21)
        zeroed = encode_from_observation(obs, 21, zero_match_scores=True)
        assert full[OBS_SLICES["match_scores"]].any() and not zeroed[OBS_SLICES["match_scores"]].any()
        rest = np.ones(OBS_DIM, bool)
        rest[OBS_SLICES["match_scores"]] = False
        np.testing.assert_array_equal(full[rest], zeroed[rest])


# =========================================================================
# Action masking
# =========================================================================

class TestMaskedCategorical:

    def setup_method(self):
        g = torch.Generator().manual_seed(0)
        self.logits = torch.randn(64, MAX_ACTIONS, generator=g) * 3
        self.mask = torch.zeros(64, MAX_ACTIONS, dtype=torch.bool)
        for i in range(64):
            self.mask[i, : 1 + i % 7] = True
        self.mask[5, 0] = False
        self.mask[5, 10] = True

    def test_illegal_actions_have_zero_probability(self):
        d = MaskedCategorical(self.logits, self.mask)
        assert torch.all(d.probs[~self.mask] == 0)
        torch.testing.assert_close(d.probs.sum(-1), torch.ones(64))

    def test_sampling_and_mode_only_return_legal_actions(self):
        d = MaskedCategorical(self.logits, self.mask)
        g = torch.Generator().manual_seed(1)
        for _ in range(200):
            a = d.sample(g)
            assert bool(self.mask.gather(1, a[:, None]).all())
        assert bool(self.mask.gather(1, d.mode()[:, None]).all())

    def test_illegal_logits_cannot_win_argmax(self):
        logits = self.logits.clone()
        logits[~self.mask] = 1e6
        d = MaskedCategorical(logits, self.mask)
        assert bool(self.mask.gather(1, d.mode()[:, None]).all())

    def test_log_prob_and_entropy_match_legal_only_distribution(self):
        d = MaskedCategorical(self.logits, self.mask)
        last_legal = torch.tensor([int(self.mask[i].nonzero()[-1]) for i in range(64)])
        logp = d.log_prob(last_legal)
        for i in (0, 3, 5, 40):
            legal = self.mask[i].nonzero().squeeze(-1)
            ref = torch.distributions.Categorical(logits=self.logits[i, legal])
            torch.testing.assert_close(d.entropy()[i], ref.entropy())
            torch.testing.assert_close(logp[i], ref.log_prob(torch.tensor(len(legal) - 1)))

    def test_single_legal_action(self):
        d = MaskedCategorical(self.logits[:1], self.mask[:1])        # row 0 has one legal action
        assert d.entropy().item() == 0 and d.log_prob(torch.tensor([0])).item() == 0

    def test_errors(self):
        with pytest.raises(ValueError):
            MaskedCategorical(self.logits, torch.zeros_like(self.mask))
        d = MaskedCategorical(self.logits, self.mask)
        with pytest.raises(ValueError):
            d.log_prob(torch.full((64,), MAX_ACTIONS - 1))

    def test_gradients_are_finite(self):
        logits = self.logits.clone().requires_grad_(True)
        d = MaskedCategorical(logits, self.mask)
        (d.log_prob(d.mode()).sum() + d.entropy().sum()).backward()
        assert torch.isfinite(logits.grad).all()
        assert torch.all(logits.grad[~self.mask] == 0)


class TestActor:

    def test_candidate_scoring_is_slot_permutation_equivariant(self):
        torch.manual_seed(0)
        actor = CandidateActor(BASE_DIM, 32, 1, 16)
        flat, mask = random_env_observations(1)[7]
        base, cand, m = to_tensors(compact(flat, mask))
        perm = torch.randperm(MAX_ACTIONS)
        out = actor(base, cand)
        out_perm = actor(base, cand[:, perm])
        torch.testing.assert_close(out[:, perm], out_perm)


# =========================================================================
# GAE
# =========================================================================

class TestGAE:

    def test_hand_computed(self):
        r = np.array([0.0, 0.0, 1.0], np.float32)
        v = np.array([0.5, 0.6, 0.7], np.float32)
        g, lam = 0.9, 0.8
        d2 = 1.0 - 0.7
        d1 = 0.0 + g * 0.7 - 0.6
        d0 = 0.0 + g * 0.6 - 0.5
        a2 = d2
        a1 = d1 + g * lam * a2
        a0 = d0 + g * lam * a1
        adv, ret = compute_gae(r, v, g, lam, terminated=True)
        np.testing.assert_allclose(adv, [a0, a1, a2], rtol=1e-6)
        np.testing.assert_allclose(ret, adv + v, rtol=1e-6)

    def test_lambda_one_gives_discounted_return(self):
        r = np.array([0.1, -0.2, 0.5, 1.0], np.float32)
        v = np.array([0.3, 0.1, -0.4, 0.2], np.float32)
        _, ret = compute_gae(r, v, 0.95, 1.0, terminated=True)
        expected = [sum(0.95 ** (k - t) * r[k] for k in range(t, 4)) for t in range(4)]
        np.testing.assert_allclose(ret, expected, rtol=1e-5)

    def test_lambda_zero_is_one_step_td(self):
        r = np.array([0.0, 1.0], np.float32)
        v = np.array([0.4, 0.2], np.float32)
        adv, _ = compute_gae(r, v, 0.9, 0.0, terminated=True)
        np.testing.assert_allclose(adv, [0.9 * 0.2 - 0.4, 1.0 - 0.2], rtol=1e-6)

    def test_truncated_trajectory_bootstraps(self):
        r = np.array([0.0], np.float32)
        v = np.array([0.1], np.float32)
        adv_t, _ = compute_gae(r, v, 0.9, 0.95, terminated=False, bootstrap_value=0.5)
        adv_d, _ = compute_gae(r, v, 0.9, 0.95, terminated=True)
        assert np.isclose(adv_t[0], 0.9 * 0.5 - 0.1) and np.isclose(adv_d[0], -0.1)

    def test_unfinished_trajectory_rejected(self):
        t = Trajectory("p", actions=[0], log_probs=[0.0], values=[0.0], rewards=[0.0])
        with pytest.raises(ValueError):
            build_batches([t], 0.99, 0.95)


# =========================================================================
# Config and seeding
# =========================================================================

class TestConfig:

    def test_defaults_validate(self):
        assert TrainConfig().validate().seats.sharing == "independent"

    def test_yaml_and_overrides(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("seed: 3\nppo: {learning_rate: 0.001}\n", encoding="utf-8")
        cfg = load_config(p, ["ppo.gamma=0.9", "seats.opponent_mix={self: 1, greedy: 1}"])
        assert cfg.seed == 3 and cfg.ppo.learning_rate == 0.001 and cfg.ppo.gamma == 0.9
        assert cfg.seats.opponent_mix == {"self": 1, "greedy": 1}

    @pytest.mark.parametrize("data", [
        {"bogus": 1}, {"ppo": {"lr": 1}}, {"seats": {"sharing": "pairs"}},
        {"seats": {"opponent_mix": {"minimax": 1}}}, {"ppo": {"gamma": 1.5}},
        {"env": {"episode_mode": "game"}}, {"total_decisions": 0},
    ])
    def test_invalid(self, data):
        with pytest.raises(ValueError):
            from_dict(TrainConfig, data).validate()

    def test_bad_override_syntax(self):
        with pytest.raises(ValueError):
            apply_overrides({}, ["seed"])

    def test_derived_seeds_are_stable_and_distinct(self):
        assert derive_seed(0, "env/0") == derive_seed(0, "env/0")
        seeds = {derive_seed(0, f"env/{i}") for i in range(100)} | {derive_seed(1, "env/0")}
        assert len(seeds) == 101
