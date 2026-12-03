"""A trained policy as a `BaseAgent`, interchangeable with the baselines.

It encodes the `Observation` with `environment.encoding.encode_from_observation`
— identical to the env's encoder at decision points (tested) — so the policy
sees the same inputs in the Simulator/benchmark as during training.
"""

from __future__ import annotations

import numpy as np
import torch

from agents.base_agent import BaseAgent
from agents.decision import DecisionInfo
from agents.observation import Observation
from environment.encoding import canonical_key, encode_from_observation, legal_mask_from_observation
from game.action import Action
from marl.core.interfaces import Policy
from marl.envs.preprocessing import compact, to_tensors


class PolicyAgent(BaseAgent):

    def __init__(self, agent_id: int, policy: Policy, name: str = "PolicyAgent",
                 deterministic: bool = True, target_score: int = 21,
                 zero_match_scores: bool = False, seed: int | None = None):
        super().__init__(agent_id=agent_id, name=name, seed=seed)
        self.policy = policy
        self.deterministic = deterministic
        self.target_score = target_score
        self.zero_match_scores = zero_match_scores
        self._generator = torch.Generator().manual_seed(seed if seed is not None else 0)

    def reset(self, seed: int | None = None):
        super().reset(seed)
        if seed is not None:
            self._generator.manual_seed(seed)

    def _tensors(self, observation: Observation):
        flat = encode_from_observation(observation, self.target_score, self.zero_match_scores)
        mask = legal_mask_from_observation(observation)
        return to_tensors(compact(flat, mask))

    def select_action(self, observation: Observation) -> Action:
        self._check_observation(observation)
        base, cand, m = self._tensors(observation)
        with torch.no_grad():
            out = self.policy.act(base, cand, m, deterministic=self.deterministic,
                                  generator=self._generator)
        legal = sorted(observation.legal_actions, key=canonical_key)
        return legal[int(out.actions[0])]

    def decision_info(self, observation: Observation) -> DecisionInfo | None:
        """π(·|o) or Q(o,·) over the legal moves (slot i = i-th canonical
        legal action, as in `select_action`). Uses no generator."""
        self._check_observation(observation)
        base, cand, m = self._tensors(observation)
        out = self.policy.action_values(base, cand, m)
        if out is None:
            return None
        kind, values = out
        legal = sorted(observation.legal_actions, key=canonical_key)
        row = values[0, :len(legal)].tolist()
        return DecisionInfo(kind, tuple(zip(legal, (float(v) for v in row))),
                            {"policy_id": self.policy.policy_id,
                             "deterministic": self.deterministic})


def policy_agent_factory(policies: dict[str, Policy], sharing: str, name: str,
                         target_score: int, zero_match_scores: bool, deterministic: bool = True):
    """seat → PolicyAgent using the policy mapped to that seat."""
    from marl.envs.seats import seat_policy_id

    def make(seat: int) -> PolicyAgent:
        return PolicyAgent(seat, policies[seat_policy_id(sharing, seat)], name=name,
                           target_score=target_score, zero_match_scores=zero_match_scores,
                           deterministic=deterministic)
    return make
