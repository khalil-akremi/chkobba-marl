"""What an agent "thinks" about the legal moves of one decision.

Returned by `BaseAgent.decision_info(observation)` for inspection and
visualisation only — it never influences play. It is derived from the
acting player's own `Observation`, so it is private to that player: it lists
their legal moves, which reveals their hand.

`kind`:
    "probabilities"  π(a | o) of a policy-based agent (sums to 1 over legal moves)
    "q_values"       Q(o, a) of a value-based agent (for QMIX: the per-agent
                     utility Q_i(o_i, a), the mixer is not used at execution)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from game.action import Action

DECISION_KINDS = ("probabilities", "q_values")


@dataclass(frozen=True)
class DecisionInfo:

    kind: str
    action_values: tuple[tuple[Action, float], ...]
    details: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.kind not in DECISION_KINDS:
            raise ValueError(f"kind must be one of {DECISION_KINDS}, got {self.kind!r}")

    def value_of(self, action: Action) -> float:
        for a, v in self.action_values:
            if a == action:
                return v
        raise KeyError(action)
