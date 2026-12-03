"""Agent selection: baseline names and trained checkpoints → `BaseAgent`s.

Checkpoints are only loaded from files found under the configured runs
directory: `torch.load` unpickles arbitrary objects, so a client must never
be able to point the server at a file of its choosing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from agents import AGENT_REGISTRY, BaseAgent, make_agent

CHECKPOINT_TYPE = "checkpoint"


class AgentSpecError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedCheckpoint:
    policies: dict
    algo: str
    sharing: str
    target_score: int
    zero_match_scores: bool


def available_agent_types() -> list[dict]:
    out = [{"type": name, "kind": "baseline", "decision_info": None,
            "description": (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else name}
           for name, cls in sorted(AGENT_REGISTRY.items())]
    out.append({"type": CHECKPOINT_TYPE, "kind": "trained",
                "decision_info": "probabilities (PPO family) or q_values (DQN, QMIX)",
                "description": "A trained policy loaded from a checkpoint listed by GET /checkpoints."})
    return out


class CheckpointStore:
    """Discovers checkpoints under `runs_dir` and caches loaded policies."""

    def __init__(self, runs_dir: Path, cache_size: int = 8):
        self.runs_dir = Path(runs_dir)
        self.cache_size = cache_size
        self._cache: OrderedDict[Path, LoadedCheckpoint] = OrderedDict()

    def discover(self) -> list[dict]:
        if not self.runs_dir.is_dir():
            return []
        out = []
        for path in sorted(self.runs_dir.rglob("*.pt")):
            rel = path.relative_to(self.runs_dir).as_posix()
            run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
            out.append({
                "id": rel,
                "run": run_dir.relative_to(self.runs_dir).as_posix(),
                "name": path.stem,
                "algo": _run_algo(run_dir),
                "size_bytes": path.stat().st_size,
                "modified": path.stat().st_mtime,
            })
        return out

    def resolve(self, checkpoint_id: str) -> Path:
        root = self.runs_dir.resolve()
        path = (root / checkpoint_id).resolve()
        if not path.is_relative_to(root) or path.suffix != ".pt" or not path.is_file():
            raise AgentSpecError(f"Unknown checkpoint {checkpoint_id!r} (see GET /checkpoints)")
        return path

    def load(self, checkpoint_id: str) -> LoadedCheckpoint:
        path = self.resolve(checkpoint_id)
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        from marl.cli.common import load_policies_from_checkpoint   # torch only when needed
        try:
            policies, cfg = load_policies_from_checkpoint(path)
        except Exception as e:   # incompatible / corrupt checkpoint
            raise AgentSpecError(f"Cannot load checkpoint {checkpoint_id!r}: {e}") from e
        loaded = LoadedCheckpoint(policies, cfg.algo, cfg.seats.sharing, cfg.env.target_score,
                                  cfg.env.episode_mode == "round")
        self._cache[path] = loaded
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return loaded


def _run_algo(run_dir: Path) -> str | None:
    cfg = run_dir / "config.yaml"
    if not cfg.is_file():
        return None
    for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("algo:"):
            return line.split(":", 1)[1].strip().strip("'\"")
    return None


def build_agent(spec, seat: int, seed: int | None, store: CheckpointStore) -> tuple[BaseAgent, dict]:
    """`spec` (api.schemas.AgentSpec) → (agent, public description)."""
    if spec.type in AGENT_REGISTRY:
        if spec.checkpoint is not None:
            raise AgentSpecError(f"Agent type {spec.type!r} takes no checkpoint")
        agent = make_agent(spec.type, seat, seed=seed)
        return agent, {"seat": seat, "team": seat % 2, "type": spec.type, "label": spec.label or spec.type,
                       "seed": seed, "checkpoint": None, "algo": None}
    if spec.type == CHECKPOINT_TYPE:
        if not spec.checkpoint:
            raise AgentSpecError("Agent type 'checkpoint' needs a 'checkpoint' id")
        from marl.envs.seats import seat_policy_id
        from marl.evaluation.policy_agent import PolicyAgent
        ck = store.load(spec.checkpoint)
        label = spec.label or spec.checkpoint
        policy = ck.policies[seat_policy_id(ck.sharing, seat)]
        agent = PolicyAgent(seat, policy, name=label, deterministic=spec.deterministic,
                            target_score=ck.target_score, zero_match_scores=ck.zero_match_scores,
                            seed=seed)
        return agent, {"seat": seat, "team": seat % 2, "type": CHECKPOINT_TYPE, "label": label,
                       "seed": seed, "checkpoint": spec.checkpoint, "algo": ck.algo,
                       "deterministic": spec.deterministic}
    raise AgentSpecError(
        f"Unknown agent type {spec.type!r}; choose from {sorted(AGENT_REGISTRY) + [CHECKPOINT_TYPE]}")
