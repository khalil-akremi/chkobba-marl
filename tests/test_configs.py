"""Every config shipped in configs/ loads and passes validation (unknown keys are errors)."""

from pathlib import Path

import pytest

from marl.core.config import load_config

CONFIGS = sorted(Path("configs").glob("**/*.yaml"))


def test_configs_found():
    assert len(CONFIGS) >= 13


@pytest.mark.parametrize("path", CONFIGS, ids=[str(p) for p in CONFIGS])
def test_config_loads(path):
    cfg = load_config(path)
    assert cfg.algo in {"ippo", "mappo", "dqn", "qmix"}
    assert cfg.total_decisions > 0
