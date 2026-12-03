"""Validation of the PettingZoo AEC environment (environment/chkobba_env.py)."""

import copy
import functools
import importlib
import warnings

import numpy as np
import pytest
from gymnasium import spaces
from pettingzoo.test import api_test, render_test, seed_test

# `pettingzoo.test` re-exports a *function* named state_test that shadows the
# module; load the module itself to reach its individual checks.
pz_state = importlib.import_module("pettingzoo.test.state_test")

from environment import ChkobbaEnv, env as make_env
from environment.chkobba_env import agent_name
from environment.encoding import (
    CANDIDATE_DIM, MAX_ACTIONS, NUM_CARDS, OBS_DIM, OBS_SLICES, STATE_DIM,
    STATE_SLICES, canonical_key, encode_observation, encode_state,
)

from engine_helpers import (
    assert_conservation, hide_and_shuffle_unknown_cards, snapshot,
)

MODES = ["round", "match"]


def cards_vec(cards):
    v = np.zeros(NUM_CARDS, dtype=np.float32)
    for c in cards:
        v[c.id] = 1
    return v


def first_legal(env, agent):
    return int(np.flatnonzero(env.observe(agent)["action_mask"])[0])


def run_episode(env, seed, policy_seed=0, on_live_step=None):
    """Play one episode with random masked actions. Returns per-agent
    (summed reward from last(), final termination, final truncation)."""
    env.reset(seed=seed)
    rng = np.random.default_rng(policy_seed)
    totals, finals = {a: 0.0 for a in env.possible_agents}, {}
    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        totals[agent] += reward
        if term or trunc:
            finals[agent] = (term, trunc, info)
            env.step(None)
            continue
        if on_live_step:
            on_live_step(env, agent, obs)
        legal = np.flatnonzero(obs["action_mask"])
        env.step(int(rng.choice(legal)))
    return totals, finals


# =========================================================================
# Official PettingZoo tests
# =========================================================================

class TestPettingZooCompliance:

    @pytest.mark.parametrize("mode", MODES)
    def test_api_test(self, mode):
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # any API warning fails the test
            api_test(make_env(episode_mode=mode), num_cycles=2000)

    @pytest.mark.parametrize("mode", MODES)
    def test_seed_test(self, mode):
        seed_test(functools.partial(make_env, episode_mode=mode), num_cycles=500)

    def test_render_test(self):
        # render_test first builds the env with render_mode="human" just to read
        # metadata; only "ansi" is supported, so map "human" to no rendering.
        def factory(render_mode=None):
            return make_env(render_mode=None if render_mode == "human" else render_mode)

        render_test(factory, custom_tests={"ansi": lambda r: isinstance(r, str) and "Table" in r})

    @pytest.mark.parametrize("mode", MODES)
    def test_state_test(self, mode):
        # pz_state.test_state() samples *unmasked* random actions, which this
        # env rejects (illegal moves raise ValueError; rules are not relaxed),
        # so the same state checks are run here under masked play instead.
        e = make_env(episode_mode=mode)
        e.reset(seed=0)
        pz_state.test_state_space(e)
        shape = e.state().shape

        def check(env, agent, obs):
            st = env.state()
            assert env.state_space.contains(st)
            assert isinstance(st, np.ndarray) and st.dtype == np.float32
            assert st.shape == shape and np.isfinite(st).all() and st.any()

        for seed in range(3):
            run_episode(e, seed, on_live_step=check)
            assert e.state_space.contains(e.state())   # terminal state too


# =========================================================================
# Spaces
# =========================================================================

class TestSpaces:

    def test_action_and_observation_spaces(self):
        e = make_env()
        for agent in e.possible_agents:
            assert e.action_space(agent) == spaces.Discrete(MAX_ACTIONS)
            obs_space = e.observation_space(agent)
            assert obs_space["observation"].shape == (OBS_DIM,)
            assert obs_space["observation"].dtype == np.float32
            assert obs_space["action_mask"].shape == (MAX_ACTIONS,)
            assert obs_space["action_mask"].dtype == np.int8
            # the same object every time (PettingZoo requirement)
            assert e.action_space(agent) is e.action_space(agent)
            assert e.observation_space(agent) is e.observation_space(agent)
        assert e.state_space.shape == (STATE_DIM,)

    def test_agents_and_teams(self):
        e = make_env()
        e.reset(seed=0)
        assert e.possible_agents == ["player_0", "player_1", "player_2", "player_3"]
        assert [e.infos[a]["team"] for a in e.agents] == [0, 1, 0, 1]

    @pytest.mark.parametrize("mode", MODES)
    def test_every_observation_is_inside_its_space(self, mode):
        e = make_env(episode_mode=mode)

        def check(env, agent, obs):
            for a in env.agents:
                assert env.observation_space(a).contains(env.observe(a))
            assert env.state_space.contains(env.state())

        for seed in range(3):
            run_episode(e, seed, on_live_step=check)

    @pytest.mark.parametrize("kwargs", [
        {"episode_mode": "game"}, {"target_score": 0}, {"max_rounds": 0},
        {"reward_scale": 0}, {"render_mode": "human"},
    ])
    def test_invalid_constructor_arguments(self, kwargs):
        with pytest.raises(ValueError):
            ChkobbaEnv(**kwargs)


# =========================================================================
# Turn order
# =========================================================================

class TestTurnOrder:

    @pytest.mark.parametrize("mode", MODES)
    def test_agent_selection_follows_engine(self, mode):
        e = make_env(episode_mode=mode)
        movers = []

        def check(env, agent, obs):
            assert agent == agent_name(env.engine.current_player_id)
            movers.append((env.engine.round_number, env.engine.move_number,
                           env.engine.starting_player_id, int(agent[-1])))

        for seed in range(3):
            run_episode(e, seed, on_live_step=check)
        for rnd, move, start, mover in movers:
            assert mover == (start + move) % 4

    def test_starting_player_is_randomised_over_seeds(self):
        e = make_env()
        starts = set()
        for seed in range(40):
            e.reset(seed=seed)
            starts.add(e.agent_selection)
        assert starts == set(e.possible_agents)

    def test_fixed_starting_player(self):
        e = make_env(randomize_starting_player=False)
        for seed in range(5):
            e.reset(seed=seed)
            assert e.agent_selection == "player_0"

    def test_match_mode_rotates_round_starter(self):
        e = make_env(episode_mode="match", randomize_starting_player=False)
        starters = {}

        def check(env, agent, obs):
            if env.engine.move_number == 0:
                starters[env.engine.round_number] = agent

        run_episode(e, 1, on_live_step=check)
        assert len(starters) >= 2
        for rnd, agent in starters.items():
            assert agent == agent_name((rnd - 1) % 4)


# =========================================================================
# Observation content and information hiding
# =========================================================================

class TestObservations:

    def test_observation_blocks_match_engine(self):
        e = make_env()
        s = OBS_SLICES

        def check(env, agent, _):
            eng = env.engine
            for a in env.agents:
                pid = int(a[-1])
                o = env.observe(a)["observation"]
                team = pid % 2
                np.testing.assert_array_equal(o[s["hand"]], cards_vec(eng.players[pid].hand))
                np.testing.assert_array_equal(o[s["table"]], cards_vec(eng.table))
                own = [c for p in eng.players if p.team_id == team for c in p.captured]
                opp = [c for p in eng.players if p.team_id != team for c in p.captured]
                np.testing.assert_array_equal(o[s["team_captured"]], cards_vec(own))
                np.testing.assert_array_equal(o[s["opponent_captured"]], cards_vec(opp))
                known = cards_vec(eng.players[pid].hand + eng.table + own + opp)
                np.testing.assert_array_equal(o[s["unseen"]], 1 - known)
                # relative hand sizes: index 0 = me, 2 = partner
                sizes = o[s["hand_sizes"]] * 3
                for p in eng.players:
                    assert sizes[(p.player_id - pid) % 4] == len(p.hand)
                assert o[s["is_my_turn"]][0] == float(a == agent)

        for seed in range(3):
            run_episode(e, seed, on_live_step=check)

    def test_action_mask_and_candidates_match_legal_actions(self):
        e = make_env()

        def check(env, agent, obs):
            legal = env.legal_actions()
            assert legal == sorted(env.engine.get_legal_actions(), key=canonical_key)
            assert set(legal) == set(env.engine.get_legal_actions())
            mask = obs["action_mask"]
            assert mask.sum() == len(legal) and mask[:len(legal)].all()
            cand = obs["observation"][OBS_SLICES["candidates"]].reshape(MAX_ACTIONS, CANDIDATE_DIM)
            for k, action in enumerate(legal):
                np.testing.assert_array_equal(cand[k, :NUM_CARDS], cards_vec([action.card]))
                np.testing.assert_array_equal(cand[k, NUM_CARDS:], cards_vec(action.captured))
                assert env.action_to_index(action) == k
            assert not cand[len(legal):].any()
            for other in env.agents:
                if other != agent:
                    o = env.observe(other)
                    assert not o["action_mask"].any()
                    assert not o["observation"][OBS_SLICES["candidates"]].any()

        for seed in range(3):
            run_episode(e, seed, on_live_step=check)

    @pytest.mark.parametrize("seed", range(15))
    def test_observation_does_not_depend_on_hidden_cards(self, seed):
        e = make_env()
        e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(int(rng.integers(0, 30))):
            e.step(int(rng.choice(np.flatnonzero(e.observe(e.agent_selection)["action_mask"]))))
        for viewer in range(4):
            other = hide_and_shuffle_unknown_cards(e.engine, viewer, seed)
            assert_conservation(other)
            np.testing.assert_array_equal(
                encode_observation(e.engine, viewer), encode_observation(other, viewer))
        # the critic state, by design, does see the hidden cards
        shuffled = hide_and_shuffle_unknown_cards(e.engine, 0, seed + 1)
        if snapshot(shuffled)[3] != snapshot(e.engine)[3]:
            assert not np.array_equal(encode_state(e.engine), encode_state(shuffled))

    def test_observation_changes_with_own_hand(self):
        e = make_env()
        e.reset(seed=0)
        agent = e.agent_selection
        pid = int(agent[-1])
        before = e.observe(agent)["observation"].copy()
        partner = (pid + 2) % 4
        eng = e.engine
        eng.players[pid].hand[0], eng.players[partner].hand[0] = (
            eng.players[partner].hand[0], eng.players[pid].hand[0])
        assert not np.array_equal(before, e.observe(agent)["observation"])

    def test_state_contains_full_information(self):
        e = make_env()
        e.reset(seed=4)
        st = e.state()
        hands = st[STATE_SLICES["hands"]].reshape(4, NUM_CARDS)
        for p in e.engine.players:
            np.testing.assert_array_equal(hands[p.player_id], cards_vec(p.hand))
        np.testing.assert_array_equal(st[STATE_SLICES["deck"]], cards_vec(e.engine.deck.cards))


# =========================================================================
# Rewards, termination, truncation
# =========================================================================

class TestRewardsAndEpisodes:

    @pytest.mark.parametrize("seed", range(10))
    def test_round_mode_rewards(self, seed):
        e = make_env(reward_scale=5.0)
        rewards_seen = []

        def check(env, agent, obs):
            rewards_seen.append(sum(env.rewards.values()))

        totals, finals = run_episode(e, seed, on_live_step=check)
        assert all(r == 0 for r in rewards_seen), "no reward before the round ends"
        p0, p1 = finals["player_0"][2]["round_points"]
        expected = (p0 - p1) / 5.0
        assert totals == pytest.approx({
            "player_0": expected, "player_2": expected,
            "player_1": -expected, "player_3": -expected,
        })
        assert sum(totals.values()) == pytest.approx(0.0)

    def test_round_mode_reward_matches_engine_scores(self):
        e = make_env(reward_scale=2.0)
        e.reset(seed=6)
        while not any(e.terminations.values()):
            e.step(first_legal(e, e.agent_selection))
        s = e.engine.round_scores
        diff = s[0].total - s[1].total
        assert e._cumulative_rewards["player_0"] == pytest.approx(diff / 2.0)
        assert e._cumulative_rewards["player_3"] == pytest.approx(-diff / 2.0)

    @pytest.mark.parametrize("seed", range(5))
    def test_round_mode_terminates_after_36_moves(self, seed):
        e = make_env()
        live = []
        totals, finals = run_episode(e, seed, on_live_step=lambda env, a, o: live.append(a))
        assert len(live) == 36
        assert set(finals) == set(e.possible_agents)
        assert all(term and not trunc for term, trunc, _ in finals.values())
        assert e.agents == []

    @pytest.mark.parametrize("seed", range(5))
    def test_match_mode_win_loss(self, seed):
        e = make_env(episode_mode="match")
        rounds = set()
        totals, finals = run_episode(
            e, seed, on_live_step=lambda env, a, o: rounds.add(env.engine.round_number))
        winner = finals["player_0"][2]["winner"]
        assert winner in (0, 1) and len(rounds) > 1
        for agent, total in totals.items():
            assert total == (1.0 if int(agent[-1]) % 2 == winner else -1.0)
        assert all(term and not trunc for term, trunc, _ in finals.values())
        assert e.engine.match_over

    def test_match_mode_truncation(self):
        e = make_env(episode_mode="match", target_score=10_000, max_rounds=2)
        live = []
        totals, finals = run_episode(e, 0, on_live_step=lambda env, a, o: live.append(a))
        assert len(live) == 72
        assert all(trunc and not term for term, trunc, _ in finals.values())
        assert all(t == 0 for t in totals.values())
        assert not e.engine.match_over and e.agents == []

    def test_each_agent_retired_by_one_dead_step(self):
        e = make_env()
        e.reset(seed=2)
        while not any(e.terminations.values()):
            e.step(first_legal(e, e.agent_selection))
        retired = []
        while e.agents:
            agent = e.agent_selection
            assert e.terminations[agent]
            with pytest.raises(ValueError):
                e.step(0)                    # a dead agent may only pass None
            e.step(None)
            retired.append(agent)
            assert agent not in e.agents
        assert sorted(retired) == e.possible_agents


# =========================================================================
# Invalid actions
# =========================================================================

class TestInvalidActions:

    @pytest.mark.parametrize("bad", [None, -1, MAX_ACTIONS, 63, 1.5, "0"])
    def test_invalid_action_rejected_without_side_effects(self, bad):
        e = make_env()
        e.reset(seed=0)
        if bad == 63:
            assert len(e.legal_actions()) < 63
        before = (snapshot(e.engine), e.agent_selection, dict(e._cumulative_rewards))
        with pytest.raises(ValueError):
            e.step(bad)
        assert (snapshot(e.engine), e.agent_selection, dict(e._cumulative_rewards)) == before

    def test_index_beyond_legal_list_is_rejected(self):
        e = make_env()
        e.reset(seed=0)
        n = len(e.legal_actions())
        with pytest.raises(ValueError):
            e.step(n)

    def test_numpy_integer_actions_are_accepted(self):
        e = make_env()
        e.reset(seed=0)
        e.step(np.int64(first_legal(e, e.agent_selection)))
        assert e.engine.move_number == 1

    def test_action_to_index_rejects_illegal_action(self):
        from game.action import Action
        from game.card import Card, Rank, Suit
        e = make_env()
        e.reset(seed=0)
        hand = e.engine.current_player.hand
        foreign = next(Card(s, r) for s in Suit for r in Rank
                       if Card(s, r) not in hand)
        with pytest.raises(ValueError):
            e.action_to_index(Action(foreign))


# =========================================================================
# Seeding and determinism
# =========================================================================

class TestSeeding:

    def _trace(self, env, seed):
        trace = []
        run_episode(env, seed, on_live_step=lambda e, a, o: trace.append(
            (a, o["observation"].tobytes(), o["action_mask"].tobytes())))
        return trace

    @pytest.mark.parametrize("mode", MODES)
    def test_same_seed_same_episode(self, mode):
        assert self._trace(make_env(episode_mode=mode), 3) == self._trace(make_env(episode_mode=mode), 3)

    def test_different_seeds_differ(self):
        assert self._trace(make_env(), 3) != self._trace(make_env(), 4)

    def test_unseeded_reset_gives_new_deal(self):
        """Regression for audit bug B4: consecutive resets must not replay a game."""
        e = make_env()
        e.reset(seed=0)
        first = snapshot(e.engine)
        e.reset()
        second = snapshot(e.engine)
        assert first[:4] != second[:4]
        # ...and the sequence is still reproducible from the first seed
        f = make_env()
        f.reset(seed=0)
        f.reset()
        assert snapshot(f.engine) == second

    def test_env_copy_steps_identically(self):
        e = make_env()
        e.reset(seed=5)
        for _ in range(10):
            e.step(first_legal(e, e.agent_selection))
        twin = copy.deepcopy(e)
        a = first_legal(e, e.agent_selection)
        e.step(a)
        twin.step(a)
        assert snapshot(e.engine) == snapshot(twin.engine)
        assert e.agent_selection == twin.agent_selection
