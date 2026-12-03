"""Opponent pool with versioned, immutable policy snapshots.

Layout (inside a run directory):

    pool/
      manifest.json          all entries + statistics (rewritten on change)
      v000_u00000.pt         snapshot of the learner at update 0
      v001_u00010.pt         ... every `snapshot_every` updates
      results.jsonl          one row per (update, opponent): games, W/T/L,
                             point difference — which learner version
                             played which opponent version, always

Entries are of three kinds:
    snapshot    a frozen copy of this run's learner (`v003`)
    baseline    random / greedy / heuristic
    checkpoint  an external trained policy, e.g. another algorithm (cross-play)

Snapshots are written once (refusing to overwrite) and never change; a
snapshot that falls out of the active window (`max_snapshots`) is *retired*
— no longer sampled, but its file and statistics are kept.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from marl.core.checkpoint import compatibility, load_checkpoint, save_atomic
from marl.selfplay.ratings import elo_update
from marl.selfplay.strategies import sampling_weights

INITIAL_ELO = 1500.0


@dataclass
class PoolEntry:
    id: str
    kind: str                         # "snapshot" | "baseline" | "checkpoint"
    spec: str                         # baseline name or "id=path" (opponent spec)
    version: int = -1                 # snapshot version number
    created_update: int = -1
    created_decisions: int = -1
    path: str | None = None
    retired: bool = False
    games: int = 0                    # training games (rounds/matches) vs the learner
    learner_wins: int = 0
    ties: int = 0
    learner_losses: int = 0
    point_diff_sum: float = 0.0       # learner return summed (reward units)
    p_win: float = 0.5                # EMA of the learner's score against this entry
    elo: float = INITIAL_ELO

    @property
    def learner_win_rate(self) -> float:
        return self.learner_wins / self.games if self.games else float("nan")


@dataclass
class OpponentPool:
    directory: Path
    strategy: str = "latest"
    max_snapshots: int = 20
    keep_first: bool = True
    recency_decay: float = 0.8
    ema: float = 0.05
    elo_k: float = 4.0
    entries: list[PoolEntry] = field(default_factory=list)
    learner_elo: float = INITIAL_ELO
    next_version: int = 0

    def __post_init__(self):
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._pending: dict[str, list] = {}

    # ------------------------------------------------------------- entries

    def get(self, entry_id: str) -> PoolEntry:
        for e in self.entries:
            if e.id == entry_id:
                return e
        raise KeyError(entry_id)

    def active(self) -> list[PoolEntry]:
        return [e for e in self.entries if not e.retired]

    def add_baseline(self, name: str) -> PoolEntry:
        entry = PoolEntry(id=name, kind="baseline", spec=name)
        self._add(entry)
        return entry

    def add_checkpoint(self, label: str, path: str) -> PoolEntry:
        load_checkpoint(path)             # fail early if incompatible
        entry = PoolEntry(id=label, kind="checkpoint", spec=f"{label}={path}", path=str(path))
        self._add(entry)
        return entry

    def add_snapshot(self, algo_state: dict, config: dict, algo_name: str,
                     update: int, decisions: int) -> PoolEntry:
        """Freeze the learner's current policies as a new immutable version."""
        v = self.next_version
        entry_id = f"v{v:03d}"
        path = self.directory / f"{entry_id}_u{update:05d}.pt"
        if path.exists():
            raise FileExistsError(f"snapshot {path} already exists (snapshots are immutable)")
        payload = {
            "compat": compatibility(), "config": config, "algo_name": algo_name,
            "algo": {"policies": algo_state["policies"]},       # weights only, no optimiser
            "snapshot": {"version": v, "update": update, "decisions": decisions},
        }
        save_atomic(payload, path)
        entry = PoolEntry(id=entry_id, kind="snapshot", spec=f"{entry_id}={path}", version=v,
                          created_update=update, created_decisions=decisions, path=str(path),
                          elo=self.learner_elo)
        self.next_version += 1
        self._add(entry)
        self._retire_old_snapshots()
        self.save()
        return entry

    def _add(self, entry: PoolEntry) -> None:
        if any(e.id == entry.id for e in self.entries):
            raise ValueError(f"duplicate pool entry {entry.id!r}")
        self.entries.append(entry)

    def _retire_old_snapshots(self) -> None:
        snaps = [e for e in self.entries if e.kind == "snapshot" and not e.retired]
        protected = {snaps[0].id} if (self.keep_first and snaps) else set()
        excess = len(snaps) - self.max_snapshots
        for e in snaps:
            if excess <= 0:
                break
            if e.id in protected:
                continue
            e.retired = True
            excess -= 1

    # ---------------------------------------------------------- matchmaking

    def sample(self, rng: np.random.Generator) -> PoolEntry:
        candidates = self.active()
        w = sampling_weights(self.strategy, candidates, self.recency_decay)
        return candidates[int(rng.choice(len(candidates), p=w))]

    # ------------------------------------------------------------- tracking

    def record(self, entry_id: str, learner_return: float, update: int) -> None:
        """One finished training game of the learner against `entry_id`."""
        e = self.get(entry_id)
        score = 1.0 if learner_return > 0 else 0.0 if learner_return < 0 else 0.5
        e.games += 1
        e.learner_wins += score == 1.0
        e.ties += score == 0.5
        e.learner_losses += score == 0.0
        e.point_diff_sum += learner_return
        e.p_win += self.ema * (score - e.p_win)
        self.learner_elo, e.elo = elo_update(self.learner_elo, e.elo, score, self.elo_k)
        row = self._pending.setdefault(entry_id, [0, 0, 0, 0, 0.0])
        row[0] += 1
        row[1] += score == 1.0
        row[2] += score == 0.5
        row[3] += score == 0.0
        row[4] += learner_return

    def flush_results(self, update: int, decisions: int) -> None:
        """Append this update's per-opponent results to results.jsonl."""
        if not self._pending:
            return
        with open(self.directory / "results.jsonl", "a", encoding="utf-8") as f:
            for entry_id, (g, w, t, l, ret) in sorted(self._pending.items()):
                f.write(json.dumps({
                    "learner_update": update, "learner_decisions": decisions, "opponent": entry_id,
                    "games": g, "learner_wins": w, "ties": t, "learner_losses": l,
                    "mean_return": ret / g, "learner_elo": round(self.learner_elo, 1),
                    "opponent_elo": round(self.get(entry_id).elo, 1),
                }) + "\n")
        self._pending = {}
        self.save()

    # ----------------------------------------------------------- persistence

    def state_dict(self) -> dict:
        return {
            "strategy": self.strategy, "learner_elo": self.learner_elo,
            "next_version": self.next_version, "entries": [asdict(e) for e in self.entries],
        }

    def load_state_dict(self, state: dict) -> None:
        self.learner_elo = state["learner_elo"]
        self.next_version = state["next_version"]
        self.entries = [PoolEntry(**e) for e in state["entries"]]

    def save(self) -> None:
        tmp = self.directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.state_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.directory / "manifest.json")
