from agents.base_agent import BaseAgent
from agents.greedy_agent import GreedyAgent
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "heuristic": HeuristicAgent,
}


def make_agent(name: str, agent_id: int, seed: int | None = None) -> BaseAgent:
    try:
        cls = AGENT_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown agent {name!r}; choose from {sorted(AGENT_REGISTRY)}"
        ) from None
    return cls(agent_id, seed=seed)


__all__ = [
    "AGENT_REGISTRY", "BaseAgent", "GreedyAgent", "HeuristicAgent",
    "RandomAgent", "make_agent",
]
