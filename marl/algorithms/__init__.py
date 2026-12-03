"""Algorithm registry: config `algo` name → Algorithm class."""

from marl.algorithms.ippo import IPPO
from marl.algorithms.dqn import DQN
from marl.algorithms.mappo import MAPPO
from marl.algorithms.qmix import QMIX

ALGORITHMS = {"ippo": IPPO, "mappo": MAPPO, "dqn": DQN, "qmix": QMIX}


def make_algorithm(cfg):
    try:
        return ALGORITHMS[cfg.algo](cfg)
    except KeyError:
        raise ValueError(f"Unknown algo {cfg.algo!r}; available: {sorted(ALGORITHMS)}") from None
