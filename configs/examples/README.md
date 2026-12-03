# Example configurations

Small, fast configs that exercise every code path of each algorithm in a minute or two on a laptop CPU. They show that training, evaluation and checkpointing run; at this budget **they say nothing about learning**.

| File | Algorithm and setup |
|---|---|
| `../ippo_smoke.yaml` | IPPO, independent policies, a mix of self-play and baseline opponents |
| `mappo_smoke.yaml` | MAPPO, one shared actor and centralised critic, mirror self-play |
| `dqn_smoke.yaml` | Independent double DQN, mirror self-play |
| `qmix_smoke.yaml` | QMIX for one team against a fixed heuristic team |
| `selfplay_pool_smoke.yaml` | MAPPO learner against a pool of its own frozen snapshots (PFSP sampling) |

```powershell
python -m marl.cli.train --config configs/examples/mappo_smoke.yaml --run-dir runs/examples/mappo_smoke
```

The full experiment configs are one level up: `configs/{ippo,mappo,dqn,qmix}.yaml` and `configs/selfplay/*.yaml`. Every key can be overridden from the command line with `--set key.subkey=value`.
