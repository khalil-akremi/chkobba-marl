"""Run rule-based `BaseAgent`s inside the PettingZoo environment.

Baseline agents reason over the structured `agents.observation.Observation`
(cards, table, public history) rather than the tensor observation, so the
adapter builds that object for the acting seat and maps the chosen engine
`Action` back to the environment's action index. `Observation` contains
only information the acting player is allowed to know (see
tests/test_agents.py::TestObservation).
"""

from __future__ import annotations

from agents.base_agent import BaseAgent
from agents.observation import Observation
from environment.chkobba_env import ChkobbaEnv, agent_id


def structured_observation(env: ChkobbaEnv, agent: str) -> Observation:
    if agent != env.agent_selection:
        raise ValueError(f"{agent} is not the agent to act")
    return Observation.from_engine(env.engine)


def agent_action(env: ChkobbaEnv, agent: str, policy: BaseAgent) -> int:
    """Environment action index chosen by `policy` for `agent`."""
    if policy.agent_id != agent_id(agent):
        raise ValueError(
            f"{policy} sits in seat {policy.agent_id}, not {agent}"
        )
    action = policy.select_action(structured_observation(env, agent))
    return env.action_to_index(action)


def play_env_episode(env: ChkobbaEnv, policies: dict[str, BaseAgent], seed: int | None = None):
    """Play one episode with one `BaseAgent` per seat.

    Returns the total reward each agent collected via `env.last()`.
    """
    env.reset(seed=seed)
    totals = {agent: 0.0 for agent in env.possible_agents}
    for agent in env.agent_iter():
        _, reward, terminated, truncated, _ = env.last()
        totals[agent] += reward
        if terminated or truncated:
            env.step(None)
        else:
            env.step(agent_action(env, agent, policies[agent]))
    return totals
