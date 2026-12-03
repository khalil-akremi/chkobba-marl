# Baseline Agents

Three rule-based policies, used as reference opponents and sanity checks for the learning algorithms. All three:

- subclass `agents/base_agent.py::BaseAgent` and implement `select_action(Observation) -> Action`;
- choose only from `observation.legal_actions`. The benchmark recorded 0 illegal actions in 12,000 matches, and the tests run them under `Simulator`'s `"raise"` policy, where any illegal action fails the test;
- are seeded: `Agent(seat, seed=s)`. `reset(seed=s)` re-seeds for reproducible evaluation; `reset()` keeps the current stream;
- can be swapped for one another in `Simulator` and in the PettingZoo env, via `environment/agent_adapter.py`;
- use only public information plus the player's own hand. Everything they derive comes from the `Observation` (`agents/features.py`).

Factory: `agents.make_agent("random" | "greedy" | "heuristic", seat, seed)`.

## Card values (shared by Greedy and Heuristic)

Defined and justified in `agents/features.py`. A round awards one point for each majority category, plus haya and one per chkobba. Haya and chkobba have exact values (1 point each). Majority categories use the **linear majority approximation**: each card of a category is worth `1 / (cards needed for a sure majority)`, so a sure majority adds up to exactly one point.

| Card property | Value | Why |
|---|---|---|
| any card (karta) | 1/21 | 21 of 40 cards guarantee karta |
| diamond (dinari) | 1/6 | 6 of 10 diamonds guarantee dinari |
| seven (bermila) | 1/3 | 3 of 4 sevens guarantee bermila |
| six | (6/16)·(1/3) | sixes only matter on a 2–2 sevens split, which has probability C(4,2)/2⁴ = 6/16 if each seven is equally likely to go either way |
| 7♦ (haya) | +1 | exact point |
| chkobba | +1 | exact point (never on the round's final move, as in the rules) |

Values add up, so 7♦ = 1/21 + 1/6 + 1/3 + 1 ≈ 1.55.

## RandomAgent (`agents/random_agent.py`)

Picks a legal action uniformly at random with its seeded RNG. Its behaviour is unchanged from the original (`main.py` output is identical).

## GreedyAgent (`agents/greedy_agent.py`)

Maximises the value captured *this move*, using the static card values.

1. Score = value of every card taken (played card plus captured cards), plus 1 for a chkobba. A discard scores 0.
2. Among equal scores it discards the least valuable card: valuable cards are kept for later captures, and the opponents get as little as possible.
3. Any remaining exact ties are broken by the seeded RNG.

## HeuristicAgent (`agents/heuristic_agent.py`)

One-ply lookahead:

```
score(a) = own_gain(a) − E[best reply value of the next opponent after a]
```

| Requirement | How it is handled |
|---|---|
| Immediate captures, valuable cards, chkobba | `own_gain` = value of cards taken plus chkobba |
| Team awareness | Card values come from `dynamic_weights` over **team** piles, with partners' captures pooled. A category already secured by either team is worth 0. Once sevens are split 2–2, sixes decide bermila and are worth 1/3. |
| Avoiding opponent advantages | The next seat is always an opponent. Their hand is modelled as a uniformly random subset (of the known size) of the cards this player cannot see. For each possible card, the agent computes their best capture on the table left behind, including chkobbas, and takes the exact expected best (`expected_max_over_random_hand`, checked against brute force). The penalty weight is 1, because the reward is a point *difference*: an opponent's point costs exactly as much as one of ours. |
| Endgame | On the round's final move, the last capturer collects the leftover table. A final capture also counts the rest of the table; a final discard gives table plus card to the last capturer's team (positive if ours, negative if theirs). The same accounting applies when the opponent's reply is the final move. The opponent's hand size is exact, and becomes 3 when our move ends a deal. |

Tie-breaks are the same as Greedy's.

## Results (`results/baselines/`, 2026-12-03)

`python -m evaluation.benchmark --deals 1000 --workers 11`. Duplicate format: each of 1,000 held-out deal seeds (1,000,000+) is played twice with the teams swapped. Matches are to 21, with a 200-round cap. 12,000 matches took 104 s on 12 CPUs. The run was on an uncommitted working tree (`git_dirty: true` in `summary.json`), so re-run it after committing for a clean provenance record.

| A | B | A win % (95% CI) | B win % | avg final score A / B | avg diff A−B (95% CI) | rounds/match | moves/match |
|---|---|---|---:|---|---|---:|---:|
| random | greedy | 1.5 (1.0–2.1) | 98.6 | 8.99 / 22.45 | −13.45 (−13.65, −13.25) | 6.74 | 242.5 |
| random | heuristic | 1.1 (0.7–1.7) | 98.9 | 8.38 / 22.38 | −13.99 (−14.19, −13.80) | 7.04 | 253.6 |
| greedy | heuristic | 36.1 (34.1–38.3) | **63.8** | 17.20 / 19.97 | −2.77 (−3.07, −2.47) | 7.83 | 281.8 |

Mirror pairings (one agent on both teams) measure the seat effect only. Team-0 win rate over 1,000 unique games:
- random: 50.0% (46.9–53.1)
- greedy: 49.5% (46.4–52.6)
- heuristic: 49.0% (45.9–52.1)

Average game length in these pairings is 8.94, 7.08 and 8.66 rounds respectively.

Other results:
- **Draw rate is 0% everywhere.** The rules have no drawn matches (a tie at or above 21 continues), and the 200-round cap was never reached.
- **Illegal actions: 0 everywhere.**
- **Chkobbas per round, greedy vs heuristic:** heuristic 0.76, greedy 0.42. In greedy vs greedy each side makes 0.88. The heuristic mainly wins by not leaving sweepable tables.

Strength order: **Heuristic > Greedy ≫ Random**. All differences are far outside the confidence intervals.

## Limitations

**Random**
- A floor, not an opponent. Any learner should beat it by about 98%.

**Greedy**
- Ignores what it leaves on the table, so it hands out many chkobbas.
- Uses static values that ignore the round's category state.
- Has no notion of partner or opponents.

**Heuristic**
- **One ply only.** It models the next opponent's reply, but not the partner's move or the second opponent's.
- **Naive hand model.** Opponents' hands are treated as uniformly random among unseen cards. It never infers from their past play (for example, a player who discarded instead of capturing a 5 probably holds no 5).
- **Assumed opponent.** The opponent is modelled as a myopic maximiser of the same value function.
- **Approximate majority values.** The linear majority approximation is not the true probability of winning a category; undecided categories keep static priors however close they are.
- **No match-score awareness.** It plays the same at 0–0 and at 20–20.
- **No deliberate cooperation.** It doesn't set up captures for its partner; teamwork is limited to pooled category tracking.
- **Exploitable.** It is deterministic apart from ties, so a learner can exploit its fixed habits. Results against it measure progress, not absolute strength.
- **Slower.** About 6× slower than Greedy (roughly 0.1 s per match).

These limitations are deliberate. The baselines are transparent references, and stronger hand-crafted play (inference, deeper search, ISMCTS) is listed as optional future work in ALGORITHM_DESIGN.md §6.1.

## Reproducing

```powershell
python -m evaluation.benchmark --deals 1000 --workers 11 --out results/baselines
python -m evaluation.benchmark --agents greedy heuristic --deals 200 --out results/quick
```

`matches.csv` (raw rows) is git-ignored. `summary.json` (with run metadata: commit, dirty flag, Python, platform, arguments, timing), `summary.csv` and `summary.md` are meant to be committed.
