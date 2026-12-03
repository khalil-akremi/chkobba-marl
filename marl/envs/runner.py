"""Turn-based rollout collection over several environment instances.

Each tick, every env's acting agent is resolved:
  * terminated/truncated agents take their final `step(None)`; the reward
    returned by `last()` closes their trajectory;
  * baseline seats act through `environment.agent_adapter.agent_action`;
  * learner seats are grouped by policy id and act in one batched forward
    pass per policy.

Reward attribution: `env.last()` returns what was credited to the agent since
its previous action (PettingZoo `_cumulative_rewards`), so it is added to the
agent's previous decision. Only learner seats are recorded.

`collect(n)` returns finished trajectories only: once `n` learner decisions
have been gathered no new episodes are started, and running episodes are
played to the end (no truncated rollouts, no bootstrapping at batch edges).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from environment.agent_adapter import agent_action
from environment.chkobba_env import ChkobbaEnv, agent_id
from environment.encoding import MAX_ACTIONS, encode_observation, encode_state_relative
from marl.buffers.rollout import Trajectory
from marl.core.config import EnvConfig
from marl.core.interfaces import Policy
from marl.envs.preprocessing import compact, to_tensors
from marl.envs.seats import EpisodeLineup, SeatSampler


class _Slot:
    """One environment instance and its in-progress episode."""

    def __init__(self, env: ChkobbaEnv, seed: int):
        self.env = env
        self.first_seed = seed
        self.started = False
        self.active = False
        self.lineup: EpisodeLineup | None = None
        self.traj: dict[str, Trajectory] = {}
        self.steps = 0          # live (non-terminal) env steps this episode
        self.reward_events: list = []   # [(live step index, team-0 reward, team-1 reward)]
        self.episode_id = -1

    def reset(self, lineup: EpisodeLineup, episode_id: int = -1) -> None:
        self.env.reset(seed=None if self.started else self.first_seed)
        self.started = True
        self.active = True
        self.steps = 0
        self.reward_events = []
        self.episode_id = episode_id
        self.lineup = lineup
        self.traj = {
            f"player_{s}": Trajectory(policy_id=pid, seat=s, episode=episode_id)
            for s, pid in lineup.policy_of_seat.items()
        }

    def live_step(self, action: int) -> None:
        """Step the env for a live agent and log any reward it produced
        (exact per-step reward timing, used by team-level learners)."""
        index = self.steps
        self.env.step(action)
        self.steps += 1
        r = self.env.rewards
        r0, r1 = float(r.get("player_0", 0.0)), float(r.get("player_1", 0.0))
        if r0 or r1:
            self.reward_events.append((index, r0, r1))


class RolloutRunner:

    def __init__(self, env_cfg: EnvConfig, sampler: SeatSampler, env_seeds: list[int],
                 device: str = "cpu", generator: torch.Generator | None = None):
        self.device = device
        self.sampler = sampler
        self.generator = generator
        self.slots = [
            _Slot(ChkobbaEnv(episode_mode=env_cfg.episode_mode, target_score=env_cfg.target_score,
                             max_rounds=env_cfg.max_rounds, reward_scale=env_cfg.reward_scale), seed)
            for seed in env_seeds
        ]
        self.episodes = 0
        self.episode_stats: list[dict] = []

    def collect(self, policies: dict[str, Policy], target_decisions: int) -> tuple[list[Trajectory], dict]:
        t0 = time.time()
        finished: list[Trajectory] = []
        decisions = 0
        env_steps = 0
        self.episode_stats = []

        for slot in self.slots:
            if not slot.active:
                slot.reset(self.sampler.sample(), self._next_episode_id())

        while any(s.active for s in self.slots):
            pending: dict[str, list] = {}   # policy id → [(slot, agent, flat_obs, mask)]

            for slot in self.slots:
                while slot.active:
                    env = slot.env
                    if not env.agents:
                        self._finish_episode(slot, finished)
                        if decisions < target_decisions:
                            slot.reset(self.sampler.sample(), self._next_episode_id())
                        continue
                    agent = env.agent_selection
                    obs, reward, term, trunc, _ = env.last()
                    traj = slot.traj.get(agent)
                    if traj is not None and len(traj):
                        traj.rewards[-1] += float(reward)
                    if term or trunc:
                        if traj is not None:
                            traj.terminated = bool(term)
                            traj.truncated = bool(trunc) and not term
                            if traj.truncated and len(traj):
                                # Off-policy learners bootstrap from the final
                                # observation; actor-critics from their critic.
                                traj.final_obs = compact(obs["observation"], obs["action_mask"])
                                if getattr(policies[traj.policy_id], "has_critic", True):
                                    traj.bootstrap_value = self._value(
                                        policies[traj.policy_id], obs, env, agent_id(agent))
                        env.step(None)
                        env_steps += 1
                        continue
                    seat = agent_id(agent)
                    if seat in slot.lineup.baselines:
                        slot.live_step(agent_action(env, agent, slot.lineup.baselines[seat]))
                        env_steps += 1
                        continue
                    pid = slot.lineup.policy_of_seat[seat]
                    # Centralised critics get the seat-relative global state.
                    # It is stored for the critic only; the actor never sees it.
                    state = (encode_state_relative(env.engine, seat)
                             if getattr(policies[pid], "needs_global_state", False) else None)
                    if getattr(policies[pid], "needs_team_view", False):
                        # Team learners (QMIX): the waiting partner's own
                        # observation and the team-perspective global state.
                        partner = (seat + 2) % 4
                        traj = slot.traj[agent]
                        traj.partner_obs.append(compact(encode_observation(env.engine, partner),
                                                        np.zeros(MAX_ACTIONS, dtype=np.int8)))
                        traj.team_states.append(encode_state_relative(env.engine, seat % 2))
                    pending.setdefault(pid, []).append(
                        (slot, agent, obs["observation"], obs["action_mask"], state))
                    break   # wait for the batched forward pass

            for pid, items in pending.items():
                obs_c = compact(np.stack([i[2] for i in items]), np.stack([i[3] for i in items]))
                base, cand, mask = to_tensors(obs_c, self.device)
                policy = policies[pid]
                out = policy.act(base, cand, mask, deterministic=False, generator=self.generator)
                states = (torch.as_tensor(np.stack([i[4] for i in items]), device=self.device)
                          if items[0][4] is not None else None)
                if getattr(policy, "has_critic", True):
                    with torch.no_grad():
                        values = policy.value(policy.critic_features(base, states)).cpu().numpy()
                else:
                    values = np.zeros(len(items), dtype=np.float32)
                actions = out.actions.cpu().numpy()
                logps = (out.log_probs.cpu().numpy() if out.log_probs is not None
                         else np.zeros(len(items), dtype=np.float32))
                for k, (slot, agent, _, _, state) in enumerate(items):
                    traj = slot.traj[agent]
                    traj.obs.append(obs_c.index(slice(k, k + 1)))
                    if state is not None:
                        traj.states.append(state)
                    traj.actions.append(int(actions[k]))
                    traj.log_probs.append(float(logps[k]))
                    traj.values.append(float(values[k]))
                    traj.rewards.append(0.0)
                    traj.steps.append(slot.steps)
                    slot.live_step(int(actions[k]))
                    env_steps += 1
                    decisions += 1

        elapsed = time.time() - t0
        returns = [s["return"] for s in self.episode_stats]
        stats = {
            "rollout/decisions": decisions,
            "rollout/env_steps": env_steps,
            "rollout/episodes": len(self.episode_stats),
            "rollout/sps": env_steps / elapsed if elapsed > 0 else float("nan"),
            "rollout/mean_return": float(np.mean(returns)) if returns else float("nan"),
            "rollout/episode_len": float(np.mean([s["length"] for s in self.episode_stats]))
            if self.episode_stats else float("nan"),
        }
        for name in {s["opponent"] for s in self.episode_stats}:
            rets = [s["return"] for s in self.episode_stats if s["opponent"] == name]
            stats[f"rollout/return_vs_{name}"] = float(np.mean(rets))
        return finished, stats

    def _next_episode_id(self) -> int:
        self._episode_counter = getattr(self, "_episode_counter", 0) + 1
        return self._episode_counter

    def _value(self, policy: Policy, obs: dict, env: ChkobbaEnv, seat: int) -> float:
        base, _, _ = to_tensors(compact(obs["observation"], obs["action_mask"]), self.device)
        state = None
        if getattr(policy, "needs_global_state", False):
            state = torch.as_tensor(encode_state_relative(env.engine, seat), device=self.device)[None]
        with torch.no_grad():
            return float(policy.value(policy.critic_features(base, state))[0])

    def _finish_episode(self, slot: _Slot, finished: list[Trajectory]) -> None:
        slot.active = False
        self.episodes += 1
        learner_returns = []
        length = 0
        for traj in slot.traj.values():
            team = traj.seat % 2
            traj.team_reward_events = [(i, r[1 + team]) for r in slot.reward_events
                                       for i in (r[0],) if r[1 + team]]
            if len(traj):
                finished.append(traj)
                learner_returns.append(sum(traj.rewards))
                length = max(length, len(traj))
        # "return" = mean return of the learner's seats (0 in pure self-play,
        # where the two teams' returns cancel by construction).
        self.episode_stats.append({
            "opponent": slot.lineup.opponent,
            "from_pool": slot.lineup.from_pool,
            "return": float(np.mean(learner_returns)) if learner_returns else 0.0,
            "length": slot.steps,
        })
