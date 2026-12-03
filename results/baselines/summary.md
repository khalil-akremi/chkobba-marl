# Baseline benchmark (2026-12-03)

Duplicate format, 1000 deals × 2 seat assignments per pairing; target score 21, max rounds 200; commit `fabec98` (dirty); 104.26 s on 12 CPUs.

Perspective: agent A. The score-difference CI is paired by deal. Mirror rows (same agent on both teams) replay each deal as the same game with labels swapped, so A vs B is 50 % by construction; their informative statistic is the team-0 (seat) win rate over unique games. Draw = truncated at max rounds (the rules have no drawn matches).

| A | B | matches (unique) | A win % (95% CI) | B win % | draw % | team-0 win % (95% CI) | avg final score A / B | avg diff A-B (95% CI) | illegal A/B | rounds | moves | round diff/round |
|---|---|---:|---|---:|---:|---|---|---|---|---:|---:|---:|
| random | random | 2000 (1000) | 50.0 (mirror) | 50.0 | 0.0 | 50.0 (46.9-53.1) | 18.42 / 18.42 | 0 (mirror) | 0/0 | 8.94 | 321.9 | +0.000 |
| random | greedy | 2000 (2000) | 1.5 (1.0-2.1) | 98.6 | 0.0 | 49.4 (47.2-51.5) | 8.99 / 22.45 | -13.45 (-13.65, -13.25) | 0/0 | 6.74 | 242.5 | -1.997 |
| random | heuristic | 2000 (2000) | 1.1 (0.7-1.7) | 98.9 | 0.0 | 50.2 (48.0-52.4) | 8.38 / 22.38 | -13.99 (-14.19, -13.80) | 0/0 | 7.04 | 253.6 | -1.987 |
| greedy | greedy | 2000 (1000) | 50.0 (mirror) | 50.0 | 0.0 | 49.5 (46.4-52.6) | 18.89 / 18.89 | 0 (mirror) | 0/0 | 7.08 | 255.0 | +0.000 |
| greedy | heuristic | 2000 (2000) | 36.1 (34.1-38.3) | 63.8 | 0.0 | 48.9 (46.7-51.0) | 17.20 / 19.97 | -2.77 (-3.07, -2.47) | 0/0 | 7.83 | 281.8 | -0.354 |
| heuristic | heuristic | 2000 (1000) | 50.0 (mirror) | 50.0 | 0.0 | 49.0 (45.9-52.1) | 18.54 / 18.54 | 0 (mirror) | 0/0 | 8.66 | 311.8 | +0.000 |
