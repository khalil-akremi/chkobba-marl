from __future__ import annotations

from marl.algorithms import make_algorithm
from marl.core.checkpoint import load_checkpoint
from marl.core.config import TrainConfig, from_dict


def load_policies_from_checkpoint(path):
    """(policies, config) from a checkpoint, ready for evaluation."""
    payload = load_checkpoint(path)
    cfg = from_dict(TrainConfig, payload["config"]).validate()
    algo = make_algorithm(cfg)
    algo.load_state_dict(payload["algo"])
    policies = algo.policies()
    for p in policies.values():
        p.eval()
    return policies, cfg
