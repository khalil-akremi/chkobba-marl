# Reproducing the project

This is the practical guide: install, test, train every algorithm, evaluate, make the figures and start the UI. Commands are for Windows PowerShell, the platform the experiments ran on. On Linux or macOS, replace `.venv\Scripts\Activate.ps1` with `source .venv/bin/activate`; everything else is the same.

## 1. Environment used for the experiments

| | |
|---|---|
| OS | Windows 11 Pro (10.0.26200) |
| CPU | AMD Ryzen 5 7535HS, 6 cores / 12 threads |
| RAM | 31.2 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU. **Not used:** all training runs on the CPU build of PyTorch (`device: cpu`) |
| Python | 3.12.4 (Anaconda build) |
| Key packages | torch 2.15.0+cpu, numpy 2.4.6, pettingzoo 1.28.0, gymnasium 1.4.0, PyYAML 6.0.4, matplotlib 3.11.2, fastapi 0.165.0, uvicorn 0.55.0, websockets 17.4, pytest 9.2.0 |
| Frontend | Node.js 22.17.0, npm 10.9.2 (versions locked in `web/package-lock.json`) |

Every training run writes `run.json` (git commit and dirty flag, Python, torch and numpy versions, platform, config hash, start time) and its resolved `config.yaml`. Benchmark summaries record the same in their `run` block.

## 2. Installation from a clean checkout

```powershell
git clone <repository-url> chkobba-marl
cd chkobba-marl
python -m venv .venv                       # Python 3.12
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt            # ~130 MB download for torch
```

`requirements.txt` pins exact versions.
- **Windows:** the PyPI `torch` wheel is CPU-only.
- **Linux:** the default wheel is the much larger CUDA build. Use `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` first if you want the CPU build used here.

Quick check:

```powershell
python main.py                             # one random-vs-random match, printed to the terminal
python -m pytest -q                        # full suite, about 4 minutes
```

`pyproject.toml` puts the repository root on `sys.path` for pytest. If your `PYTHONPATH` contains another package called `game` (on the development machine, SUMO's tools folder does), run scripts from the repository root.

**What a fresh checkout does *not* contain:** `runs/` (checkpoints and training logs) and raw `matches.csv` files are git-ignored. The committed results are:
- the baseline benchmark summary in `results/baselines/`;
- the figures in `docs/figures/` together with `figures.json`, which lists exactly which runs and evaluation points each figure used.

To get the trained agents themselves you must train them (§4) or copy a `runs/` folder.

## 3. Tests

| Suite | Command | Count | Time on the machine above |
|---|---|---|---|
| Python (engine, env, agents, RL, self-play, API, figures, configs) | `python -m pytest -q` | 662 | ≈ 4 min |
| API only | `python -m pytest tests/test_api.py -q` | 58 | ≈ 30 s |
| Frontend unit tests | `cd web; npm test` | 19 | ≈ 3 s |
| Frontend type check + build | `cd web; npm run build` | | ≈ 5 s |

## 4. Training

One entry point serves every algorithm: `python -m marl.cli.train --config <yaml> [--set key=value ...] [--run-dir DIR]`.
- The run directory (default `runs/<algo>/<timestamp>_<run_name>_s<seed>/`) receives:
  - `config.yaml` and `run.json`;
  - `metrics.jsonl` / `metrics.csv` (one row per update);
  - `eval.jsonl` (periodic evaluation);
  - `checkpoints/` (`ckpt_<update>.pt`, `last.pt`, `best.pt`).
- `--resume path/to/last.pt` continues a run. PPO resumes exactly. DQN and QMIX refill their replay buffers, so their resumed runs are not bit-identical.
- `--final-eval-deals N` evaluates `last.pt` against the baselines when training ends.

### 4.1 Smoke tests (about a minute each, CPU)

These prove the pipeline runs; at this budget they say nothing about learning (`configs/examples/README.md`).

```powershell
python -m marl.cli.train --config configs/ippo_smoke.yaml                    --run-dir runs/examples/ippo
python -m marl.cli.train --config configs/examples/mappo_smoke.yaml          --run-dir runs/examples/mappo
python -m marl.cli.train --config configs/examples/dqn_smoke.yaml            --run-dir runs/examples/dqn
python -m marl.cli.train --config configs/examples/qmix_smoke.yaml           --run-dir runs/examples/qmix
python -m marl.cli.train --config configs/examples/selfplay_pool_smoke.yaml  --run-dir runs/examples/selfplay
```

Measured on the machine above: 20 s (MAPPO), 21 s (DQN), 33 s (QMIX), 48 s (pool self-play).

### 4.2 Full experiment configs (2M learner decisions, mirror self-play)

```powershell
# IPPO: independent actor-critic per seat, local critics
python -m marl.cli.train --config configs/ippo.yaml  --set seed=0 --run-dir runs/ippo/main_s0
# MAPPO: shared actor, centralised critic on the global state, value normalisation
python -m marl.cli.train --config configs/mappo.yaml --set seed=0 --run-dir runs/mappo/main_s0
# MAPPO ablation: centralised critic but one network per seat (isolates the critic from sharing)
python -m marl.cli.train --config configs/mappo.yaml --set seed=0 --set seats.sharing=independent --set run_name=mappo_independent --run-dir runs/mappo/indep_s0
# Independent double DQN
python -m marl.cli.train --config configs/dqn.yaml   --set seed=0 --run-dir runs/dqn/main_s0
# QMIX (one team learner with a monotonic mixer; self-play by default)
python -m marl.cli.train --config configs/qmix.yaml  --set seed=0 --run-dir runs/qmix/main_s0
# QMIX against a fixed heuristic team instead of self-play
python -m marl.cli.train --config configs/qmix.yaml  --set seed=0 --set "seats.opponent_mix={heuristic: 1.0}" --run-dir runs/qmix/vs_heuristic_s0
```

Repeat with `seed=1`, `seed=2` (or more) for independent runs. These are the exact settings of the existing runs.

**Throughput:** measured on the machine above, with up to about six jobs running in parallel and `torch_threads` 1–3 each.
- PPO runs collected 2M decisions in roughly 1.5–2 h.
- DQN collected about 165k decisions in 0.37 h.
- QMIX collected about 20k in 0.09 h.

These times are not controlled benchmarks: they depend heavily on how many jobs shared the CPU. DQN and QMIX are slower per decision because of their replay ratio of 8.

### 4.3 Self-play study (Phase 5, MAPPO learner, 1M decisions)

```powershell
python -m marl.cli.train --config configs/selfplay/vs_random.yaml       --set seed=0 --run-dir runs/selfplay/vs_random_s0
python -m marl.cli.train --config configs/selfplay/vs_heuristic.yaml    --set seed=0 --run-dir runs/selfplay/vs_heuristic_s0
python -m marl.cli.train --config configs/selfplay/selfplay_latest.yaml --set seed=0 --run-dir runs/selfplay/selfplay_latest_s0
python -m marl.cli.train --config configs/selfplay/pool_uniform.yaml    --set seed=0 --run-dir runs/selfplay/pool_uniform_s0
```

### 4.4 Running many jobs

`scripts/run_queue.py` runs a job list with bounded parallelism and a free-RAM guard. Logs go to `logs/queue/`. A restarted queue skips jobs that finished.

```powershell
python scripts/run_queue.py scripts/jobs_phase4e_5.txt --max-parallel 4 --min-free-gb 4
```

`scripts/jobs_phase4e_5.txt` holds the remaining Phase 4 and Phase 5 jobs.

## 5. Evaluation

All evaluation shares the same rules:
- full matches to 21;
- the duplicate format (each deal twice, teams swapped);
- held-out deal seeds starting at 1,000,000;
- deterministic (argmax) policies;
- Wilson 95 % intervals.

```powershell
# Baselines against each other (writes results/baselines/: matches.csv, summary.json/.csv/.md)
python -m evaluation.benchmark --deals 1000 --workers 11 --out results/baselines

# One checkpoint against the baselines (writes <run>/final_eval/ by default)
python -m marl.cli.evaluate --checkpoint runs/mappo/main_s0/checkpoints/last.pt --opponents random greedy heuristic --deals 1000 --workers 11

# Several seeds per algorithm, plus head-to-head cross-play; uses each run's last.pt
python -m marl.cli.compare --group ippo="runs/ippo/main_s*" --group mappo="runs/mappo/main_s*" --group mappo_indep="runs/mappo/indep_s*" --group dqn="runs/dqn/main_s*" --group qmix="runs/qmix/main_s*" --opponents random greedy heuristic --cross mappo:ippo --cross mappo:mappo_indep --deals 500 --cross-deals 300 --out results/phase4

# Round-robin tournament with Bradley-Terry ratings (baselines, checkpoints, pool snapshots)
python -m marl.cli.tournament --entry random --entry greedy --entry heuristic --entry ippo_s0=runs/ippo/main_s0/checkpoints/last.pt --entry mappo_s0=runs/mappo/main_s0/checkpoints/last.pt --deals 100 --out results/tournament
```

Every run matched by a `--group` glob needs a `checkpoints/last.pt`. As of 2026-12-03, the DQN and QMIX runs have none, so drop those groups until they are retrained.

`compare` deliberately uses `last.pt`, not `best.pt`. `best.pt` is selected on the training-time evaluation deals (seeds 1,000,000–1,000,049), which overlap the held-out range, so numbers from it would be biased upward.

## 6. Figures

```powershell
python -m evaluation.visualize --runs runs --results results --out docs/figures
```

This writes `baselines.png`, `learning_curves_vs_greedy.png`, `learning_curves_vs_random.png`, `ppo_diagnostics.png` and `figures.json`. The figures are drawn only from `eval.jsonl`, `metrics.jsonl`, `config.yaml` and benchmark `summary.json` files. Algorithms without recorded evaluations are listed as missing in `figures.json`; nothing is interpolated.

## 7. Visualisation UI

```powershell
# terminal 1: backend (http://127.0.0.1:8000, OpenAPI docs at /docs)
.venv\Scripts\Activate.ps1
python -m api --runs-dir runs --results-dir results

# terminal 2: frontend (http://localhost:5173)
cd web
npm install
npm run dev
```

The backend lists every `*.pt` under `--runs-dir` as a selectable agent. Without trained checkpoints, only the baselines (random, greedy, heuristic) are available. See [API.md](API.md) and [FRONTEND.md](FRONTEND.md).

## 8. Verification log

**2026-12-03:**
- A copy of the files a checkout would contain (`git ls-files -co --exclude-standard`) was placed in an empty directory and given a new virtual environment (CPython 3.12.11).
- `pip install -r requirements.txt` installed cleanly.
- The first run in that environment **failed**. `.gitignore` excluded the source package `marl/models/`, so 7 test modules and every training command failed with `ModuleNotFoundError`. The pattern was fixed (`/models/`) and a regression test added (`tests/test_repository.py`).
- After the fix, the same environment ran the full test suite, the five smoke configs, `marl.cli.evaluate`, `evaluation.benchmark` and `evaluation.visualize`.
- The frontend passed `npm ci`, typecheck, tests and build in a clean copy of `web/`.
- Details are in [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) under Phase 8.
