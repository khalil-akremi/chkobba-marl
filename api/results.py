"""Read-only access to benchmark/evaluation results and training runs.

Result sets are directories holding a `summary.json` written by
`evaluation/benchmark.py` (under the results dir) or `marl.cli.evaluate`
(`<run>/final_eval/` under the runs dir). Ids are `results/<rel>` or
`runs/<rel>`; they are resolved strictly inside those two roots.
"""

from __future__ import annotations

import json
from pathlib import Path


class ResultNotFound(KeyError):
    pass


class ResultsStore:

    def __init__(self, results_dir: Path, runs_dir: Path):
        self.roots = {"results": Path(results_dir), "runs": Path(runs_dir)}

    # ------------------------------------------------------------ results

    def list_results(self) -> list[dict]:
        out = []
        for source, root in self.roots.items():
            if not root.is_dir():
                continue
            for summary in sorted(root.rglob("summary.json")):
                rid = f"{source}/{summary.parent.relative_to(root).as_posix()}"
                try:
                    data = json.loads(summary.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                run = data.get("run", {})
                out.append({
                    "id": rid,
                    "source": source,
                    "kind": "benchmark" if "script" in run else "checkpoint_evaluation",
                    "pairings": len(data.get("pairings", [])),
                    "checkpoint": run.get("checkpoint"),
                    "started_utc": run.get("started_utc"),
                    "files": sorted(p.name for p in summary.parent.iterdir() if p.is_file()),
                })
        return out

    def load_result(self, result_id: str) -> dict:
        directory = self._resolve(result_id)
        path = directory / "summary.json"
        if not path.is_file():
            raise ResultNotFound(result_id)
        return {"id": result_id, **json.loads(path.read_text(encoding="utf-8"))}

    # --------------------------------------------------------------- runs

    def list_runs(self) -> list[dict]:
        root = self.roots["runs"]
        if not root.is_dir():
            return []
        out = []
        for run_json in sorted(root.rglob("run.json")):
            d = run_json.parent
            try:
                meta = json.loads(run_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
            cfg = _read_yaml(d / "config.yaml")
            out.append({
                "id": d.relative_to(root).as_posix(),
                "algo": cfg.get("algo"),
                "run_name": cfg.get("run_name"),
                "seed": cfg.get("seed"),
                "sharing": (cfg.get("seats") or {}).get("sharing"),
                "total_decisions": cfg.get("total_decisions"),
                "started": meta.get("started"),
                "config_hash": meta.get("config_hash"),
                "has_eval": (d / "eval.jsonl").is_file(),
                "has_final_eval": (d / "final_eval" / "summary.json").is_file(),
                "checkpoints": sorted(p.name for p in (d / "checkpoints").glob("*.pt"))
                if (d / "checkpoints").is_dir() else [],
            })
        return out

    def run_evaluations(self, run_id: str) -> list[dict]:
        """Training-time evaluation curve (`eval.jsonl`), one dict per eval."""
        path = self._resolve(f"runs/{run_id}") / "eval.jsonl"
        if not path.is_file():
            raise ResultNotFound(run_id)
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass        # a run still being written may end with a partial line
        return rows

    # ------------------------------------------------------------ helpers

    def _resolve(self, result_id: str) -> Path:
        source, _, rel = result_id.partition("/")
        if source not in self.roots:
            raise ResultNotFound(result_id)
        root = self.roots[source].resolve()
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_dir():
            raise ResultNotFound(result_id)
        return path


def _read_yaml(path: Path) -> dict:
    """Resolved run config (`config.yaml`), or {} if missing/unreadable."""
    if not path.is_file():
        return {}
    import yaml
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}
