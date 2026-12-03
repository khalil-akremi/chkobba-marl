# Chkobba-MARL — Architecture & Repository Audit

> **Historical document.** This is the audit of the original engine (commit `fabec98`). The current architecture of the whole project is in [README.md](../README.md) §3; the bug status updates below still apply.

> **Update 2026-12-03 (Phase 2):** this audit describes commit `fabec98`. Since then:
> - **B1** fixed: `pyproject.toml` adds `pythonpath = ["."]`, so bare `pytest` works.
> - **B3** fixed: `Action` equality ignores capture order (duplicates still differ).
> - **B4** addressed: `GameEngine.start_match(seed=None, starting_player_id=0)` is backward-compatible, and the env builds a fresh engine on every reset.
> - **Q10** now answered: `environment/` holds a PettingZoo AEC env that passes `api_test`, `seed_test` and `render_test` (see §6).
> - **Tests:** 72 → 325, including `tests/test_agents.py` (previously empty).
> - **B5** is unchanged (pending decision D4) and pinned by `test_round_without_any_capture_currently_raises`.

> Audit date: 2026-12-03 · Audited commit: `fabec98` ("feat: implement core Chkobba game engine") on branch `feature/rl-algorithms`.
> Every claim below comes from reading the source and running it (`python -m pytest`: **72 passed**; plus empirical probes over 2,000 random-play matches). Line numbers refer to that commit.

Status legend: ✅ **Implemented** · 🟡 **Partial** · ❌ **Missing** · 🐞 **Potential bug / risk**

---

## 1. Repository map

| Path | Lines | Status | Content |
|---|---|---|---|
| `game/card.py` | 52 | ✅ | `Suit`, `Rank` enums, frozen `Card` dataclass |
| `game/deck.py` | 38 | ✅ | Seeded 40-card `Deck` |
| `game/action.py` | 26 | ✅ | Frozen `Action(card, captured)` dataclass |
| `game/player.py` | 52 | ✅ | `Player` (hand, captured pile, chkobba count, team) |
| `game/rules.py` | 89 | ✅ | Capture enumeration, legal actions, chkobba detection |
| `game/scoring.py` | 167 | ✅ | Round scoring (karta, dinari, bermila, haya, chkobba), match winner |
| `game/game_engine.py` | 416 | ✅ | Full match state machine: deals, turns, rounds, scoring |
| `agents/base_agent.py` | 43 | ✅ | Abstract `BaseAgent.select_action(observation)` |
| `agents/observation.py` | 83 | 🟡 | `Observation` dataclass for the **current** player only; no tensor encoding |
| `agents/random_agent.py` | 41 | ✅ | Uniform-random legal-action agent |
| `evaluation/simulator.py` | 133 | ✅ | Runs one full match between 4 `BaseAgent`s → `MatchResult` |
| `evaluation/benchmark.py` | 0 | ❌ | Empty |
| `evaluation/visualize.py` | 0 | ❌ | Empty |
| `environment/__init__.py` | 0 | ❌ | Empty package; **no environment exists** |
| `main.py` | 35 | ✅ | Plays one random-vs-random match and prints the result |
| `tests/test_*.py` | 949 | ✅ / ❌ | 72 tests across deck, player, rules, scoring, engine; `tests/test_agents.py` is empty |
| `requirements.txt` | 21 | 🐞 | Pinned deps, **UTF-16 LE encoded** (git shows it as binary) |
| `README.md` | 68 | 🟡 | Progress list is out of date; clone URL is a placeholder |

All `__init__.py` files are empty. The project has no `pyproject.toml`, `setup.py`, `conftest.py` or pytest configuration.

---

## 2. Layered architecture (as implemented)

```
┌────────────────────────────────────────────────────────────┐
│ main.py                    (entry point: one random match) │
├────────────────────────────────────────────────────────────┤
│ evaluation/simulator.py    Simulator.play_match → MatchResult
├────────────────────────────────────────────────────────────┤
│ agents/                    BaseAgent ← RandomAgent         │
│                            Observation.from_engine(engine) │
├────────────────────────────────────────────────────────────┤
│ environment/               ❌ (empty — no PettingZoo env)  │
├────────────────────────────────────────────────────────────┤
│ game/game_engine.py        GameEngine (state machine)      │
│ game/rules.py  game/scoring.py                             │
│ game/player.py game/deck.py game/action.py game/card.py    │
└────────────────────────────────────────────────────────────┘
```

Dependency direction is clean: `game` imports nothing from other packages; `agents` imports `game`; `evaluation` imports `game` and `agents`. The only coupling worth noting: `agents/observation.py` imports `GameEngine` to build observations, so the observation schema currently lives in the agents layer rather than in an environment layer.

---

## 3. Answers to the audit questions

### Q1. How is the Chkobba game represented internally?

- **Cards** — `game/card.py`. `Card(suit: Suit, rank: Rank)` is a frozen, hashable dataclass. `Rank` values are the capture values: `ACE=1 … SEVEN=7, QUEEN=8, JACK=9, KING=10` (`card.py:13-23`). `Card.id` (`card.py:35-38`) maps to `0..39` as `suit_index*10 + value-1`, suit order `HEARTS, DIAMONDS, CLUBS, SPADES`. This id is the natural index for one-hot/bitmask encodings.
- **Deck** — `game/deck.py`. `Deck(seed)` owns a `random.Random(seed)` (`deck.py:10`); `reset()` rebuilds the ordered 40 cards, `shuffle()` uses the deck's RNG, `deal(n)` pops from the end.
- **Actions** — `game/action.py`. `Action(card, captured: tuple[Card, ...] = ())`; `is_capture` ⇔ `captured` non-empty. A "discard" (trail) is `Action(card)`.
- **State** — `game/game_engine.py`, `GameEngine.__init__` (`:12-53`) holds: `deck`, `players[4]`, `table: list[Card]`, `match_scores {0,1}`, `round_scores`, counters `round_number / deal_number / move_number`, `current_player_id`, `starting_player_id`, `last_capture_player_id`, flags `round_over / match_over`, `winner`, and `history: list[(player_id, Action)]`.
- **Flow** — `start_match()` (`:55-73`) → `start_round()` (`:75-117`: reset players, reshuffle, 4 cards to table, 3 cards each via `_deal_cards()` `:119-144`) → repeated `step(action)` (`:167-280`) → automatic re-deal when all hands are empty and the deck is not (`:256-270`) → `_finish_round()` (`:283-339`) when hands and deck are both empty. **The engine does not start the next round itself**; the caller must call `start_round()` (see `Simulator.play_match`, `simulator.py:117`).
- Deal arithmetic: 4 (table) + 3 deals × 12 = 40 cards, 36 moves per round (asserted by `test_round_completion`).

### Q2. How are the four agents organized?

- Engine side: `GameEngine.players = [Player(0..3)]` (`game_engine.py:26-28`). `Player.player_id ∈ {0,1,2,3}` (validated `player.py:9-10`).
- Agent side: `BaseAgent(agent_id)` with the same 0–3 id and `team_id = agent_id % 2` (`base_agent.py:16-22`). `Simulator.play_match` requires exactly four agents with ids `{0,1,2,3}` and dispatches by `engine.current_player_id` (`simulator.py:51-63, 86-88`).
- There is **no agent naming scheme** (`"player_0"` etc.) — that is a PettingZoo concern and does not exist yet.

### Q3. How are teams and turns represented?

- **Teams**: `team_id = player_id % 2` in both `Player` (`player.py:13`) and `BaseAgent` (`base_agent.py:22`). Team 0 = players {0, 2}, team 1 = {1, 3}; partners sit opposite and play alternates teams. Tested in `test_player.py::test_team_assignment`.
- **Turns**: `_next_player()` increments `current_player_id` mod 4 (`game_engine.py:161-165`). After a re-deal, `current_player_id = starting_player_id` (`:266-268`) — since a deal is exactly 12 moves this equals the natural rotation.
- **Round starter**: `starting_player_id` starts at 0 for every match (`:67`) and rotates +1 each round (`:84-88`). Consequence: **player 0 (team 0) always opens round 1**. Empirically team 0 won 51.1 % of 2,000 random matches — within noise, but benchmarks must still swap seats (see EXPERIMENT_PROTOCOL.md).

### Q4. How are observations generated?

`Observation.from_engine(engine)` (`agents/observation.py:34-83`) builds a frozen dataclass for **the current player only**:

| Field | Source | Visibility |
|---|---|---|
| `player_id`, `team_id` | current player | own |
| `hand` | `player.hand` | **private (own only)** |
| `table` | `engine.table` | public |
| `match_scores` | `engine.match_scores` | public |
| `captured_counts`, `chkobba_counts`, `hand_sizes` | per-player counts | public |
| `remaining_deck` | `len(engine.deck)` | public |
| `round_number`, `deal_number`, `move_number` | counters | public |
| `history` | `engine.history` (this round only — cleared in `start_round`, `:100`) | public |
| `legal_actions` | `engine.get_legal_actions()` | derived from own hand |

Limitations (🟡):
- Raises `RuntimeError` if the round/match is over (`:40-41`) and has no `player_id` parameter → cannot build an observation for a non-acting agent (needed by PettingZoo `observe(agent)` and for terminal observations).
- Python objects only; **no numeric/tensor encoding**, no fixed-size vector, no action mask.
- No **global state** (all hands, deck order) for a centralized critic.
- Copies the full round history every call → O(n²) per round (minor: ~6,400 engine steps/s including observation construction on this machine).

### Q5. Is the environment partially observable?

**Yes, at the `Observation` level** — other players' hands and the deck order are not exposed; everything else in `Observation` is information a real player has (captured cards are inferable from the public `history`). However:
- There is no *environment* yet, so partial observability is only enforced by convention: `Simulator` passes only the `Observation` to agents (`simulator.py:90-96`), but nothing in the architecture prevents future code from handing an agent the engine.
- Cross-round memory is not in the observation (history is per round) — acceptable, since rounds are independent deals.

### Q6. How are legal actions represented?

`Rules.get_legal_actions(hand, table)` (`rules.py:46-76`) returns a `list[Action]`, one per (card, capture option). `Rules.get_capture_options(card, table)` (`:11-43`):
1. **Direct capture priority** — if any table card has the same value, the options are exactly those single cards (`:17-25`); combinations are not allowed.
2. Otherwise, all table subsets of size ≥2 summing to the card value (`itertools.combinations`, `:30-41`).
3. If the card has any capture option, **capturing is mandatory for that card** (no discard action is generated, `:59-74`); the player may still choose another card that discards.

Measured over ~321k decisions: max 19 legal actions (median 2), 32.7 % of decisions are forced (1 legal action), and in 4.7 % of decisions some card has ≥2 distinct capture options. Max table size observed: 11.

### Q7. How are illegal actions prevented?

`GameEngine.step` recomputes the legal list and raises `ValueError("Illegal action")` if `action not in legal_actions` (`game_engine.py:176-179`), before any mutation (verified by `test_illegal_action`, which checks `move_number` stays 0). `Player.play_card` also guards against cards not in hand (`player.py:24-25`).

🐞 **Order-sensitive action equality.** `Action` equality compares the `captured` tuple, whose order follows the current `table` list order. `Action(7♦, (4♥, 3♣))` is rejected when the legal list contains `Action(7♦, (3♣, 4♥))` (reproduced). Any agent or action decoder that builds an `Action` itself (rather than picking from the legal list) can be wrongly rejected. Needs a canonical ordering before action encoding is designed.

There is **no action masking** (no mask vector exists) — agents simply choose from `observation.legal_actions`.

### Q8. How are rewards calculated?

❌ **There are no RL rewards anywhere in the code.** What exists is game scoring:
- `Scoring.calculate_round_scores(players)` (`scoring.py:100-150`), per team: **karta** (more captured cards; tie → nobody), **dinari** (more diamonds; tie → nobody), **bermila** (more sevens, tie broken by more sixes, full tie → nobody), **haya** (7♦), **chkobba** (+1 per sweep). Aggregated over both teammates by `get_team_stats` (`:54-97`).
- `GameEngine._finish_round` adds round totals to `match_scores` (`game_engine.py:324-328`).
- `step()` returns an info dict (`:238-248`: `player_id, team_id, action, captured_cards, is_chkobba, new_deal, round_over, match_over, winner`) but **no reward and no round score**.

Empirically a round yields 4.16 points on average (both teams combined).

### Q9. How does an episode terminate?

There is no RL episode. Game-level termination:
- **Round** ends inside `step` when all hands and the deck are empty → `_finish_round()` (`:256-260`). Leftover table cards go to the last capturer (`:286-299`); a 40-card conservation check raises `RuntimeError` on failure (`:302-314`).
- **Match** ends when `Scoring.get_winner` (`scoring.py:153-167`) finds a team ≥ `target_score` (default 21) **and strictly ahead**; a tie at/above target continues play.
- **Truncation** exists only in `Simulator` (`max_rounds=200`, `simulator.py:114-115`, `truncated=not engine.match_over`). Never triggered in 2,000 random matches (5–14 rounds, mean 8.95, ≈ 322 moves ≈ 80 decisions per agent).

### Q10. Does the environment follow PettingZoo conventions?

**Not applicable — no environment exists.** `environment/__init__.py` is empty. `pettingzoo==1.28.0` and `gymnasium==1.4.0` are installed/pinned but never imported. Missing for compliance: `AECEnv` subclass, `possible_agents`/`agents`, `observation_space(agent)`/`action_space(agent)`, `{"observation", "action_mask"}` dict observations, `rewards`/`_cumulative_rewards`, `terminations`/`truncations`/`infos`, `agent_selection`, `reset(seed, options)`, `render_mode`, and `pettingzoo.test.api_test`.

### Q11. What agents are already implemented?

- ✅ `RandomAgent` (`agents/random_agent.py`) — uniform over `observation.legal_actions`, own seeded RNG, validates the observation belongs to it (`:29-32`).
- ❌ No heuristic agent, no learned agent, no human/interactive agent.

### Q12. What evaluation metrics are currently available?

`Simulator.play_match` → `MatchResult` (`simulator.py:11-26`): `seed, winner, team0_score, team1_score, rounds, total_moves, team0_chkobbas, team1_chkobbas, truncated`. That is all.
❌ Missing: multi-match runner (`benchmark.py` empty), win rate + confidence intervals, seat swapping, per-category point breakdowns (karta/dinari/bermila/haya), round-level metrics, cross-play matrices, Elo/TrueSkill, CSV/JSON export, plots (`visualize.py` empty).

### Q13. What tests exist, and what important tests are missing?

Existing (72 tests, all passing with `python -m pytest`):

| File | Covers |
|---|---|
| `test_deck.py` (7) | size, uniqueness of ids, shuffle, deal, empty, invalid deal, seeded reproducibility |
| `test_player.py` (6) | team assignment, receive/play/capture, invalid card, reset |
| `test_rules.py` (12) | direct/sum/3-card capture, direct priority, multiple options, discard, empty table, mandatory capture, chkobba, last-move non-chkobba |
| `test_scoring.py` (18) | totals, team aggregation, karta/dinari/bermila/haya incl. ties, chkobba aggregation, match winner incl. tie-at-target, custom target |
| `test_game_engine.py` (29) | init, distribution, rotation, illegal action, capture/discard/chkobba execution, 2nd/3rd deal, round completion, card conservation (10 seeds), scoring, new round, complete match, last-move chkobba exclusion, leftover cards |
| `test_agents.py` | **empty** |

Important missing tests:
- `RandomAgent`, `BaseAgent`, `Observation` (no hidden-information leak, correct fields, error on wrong player).
- `Simulator` (valid result, truncation path, determinism given seeds, agent-id validation).
- Engine determinism across full matches; `start_match()` reuse behaviour (see bug B4).
- Engine edge cases: round with no capture at all (bug B5), match tie above target continuing, starting-player rotation across >4 rounds, leftover-cards-to-last-capturer when the last capturer is not the last mover.
- Action canonicalization (bug B3).
- Rule tests mixing direct capture with *other* cards that only have combo options; capture options for 10s with large tables.
- Property/invariant tests at scale (every step: 40-card conservation, legal actions non-empty while round active, scores monotone).
- Everything for the future env: `pettingzoo.test.api_test`, mask correctness, observation leak tests, seeding tests.

Note: the dead branch `Card(Suit.DIAMONDS, Rank.NINE) if hasattr(Rank, "NINE") …` in `test_rules.py:82-84` always resolves to `Rank.JACK` (value 9).

### Q14. What prevents us from implementing MAPPO correctly?

In dependency order:
1. **No environment** — no AEC/parallel env, no agent names, no spaces, no termination/truncation signals.
2. **No rewards** — no per-step or per-round reward signal; no decision on episode = round vs. match.
3. **No numeric observation encoding / action mask** — `Observation` holds Python objects; MAPPO needs fixed-size tensors and a mask.
4. **No action space definition** — legal actions are variable-length (1–19 observed) and an `Action`'s identity depends on capture subsets; bug B3 makes naive reconstruction fail.
5. **No global state** for the centralized critic (all four hands, remaining deck composition, captured piles).
6. **Observation only for the acting agent** — cannot produce terminal observations or observations for all agents.
7. **Turn-based structure** — only one agent acts per step; MAPPO/IPPO rollout storage must handle per-agent trajectories with rewards that arrive between an agent's own turns.
8. **No ML dependencies** — PyTorch is not installed nor in `requirements.txt`.
9. **No baselines or evaluation harness** — no way to measure whether a trained policy is good (only `RandomAgent`).
10. **Reseeding hazard (B4)** — naive `env.reset()` would replay identical deals.

---

## 4. Potential bugs and risks

| ID | Severity | Location | Finding |
|---|---|---|---|
| B1 | High (env-dev blocker) | `.venv` + machine env | `PYTHONPATH` on this machine contains `C:\Program Files (x86)\Eclipse\Sumo\tools\`, which ships a `game` namespace package. Plain `pytest` fails with 5 collection errors (`No module named 'game.deck'`); only `python -m pytest` works (it puts the CWD first on `sys.path`). Scripts run from other directories also break. The package name `game` is collision-prone. |
| B2 | Medium | `requirements.txt` | Encoded as UTF-16 LE with BOM + CRLF (produced by PowerShell `pip freeze >`). pip tolerates the BOM, but git treats it as binary (no diffs), and many tools (Dependabot, grep, editors) mis-handle it. `torch` absent. |
| B3 | Medium | `game/action.py:7-11`, `rules.py:34-41`, `game_engine.py:178` | `Action` equality is sensitive to `captured` tuple order, which depends on table list order. Reproduced: a reordered but valid capture is rejected as illegal. |
| B4 | Medium | `game_engine.py:57` | `start_match()` re-creates `Deck(seed=self.seed)`, so calling `start_match()` again on the same engine replays exactly the same deal sequence (reproduced). An env that reuses one engine across `reset()` calls without a new seed would train on one game forever. `seed=None` gives non-reproducible games. |
| B5 | Low | `game_engine.py:286-291` | `_finish_round` raises `RuntimeError("No player has captured cards")` if the table is non-empty and nobody captured all round. Never observed in ~18k random rounds, but legal in principle; it would crash a training run. The rule for this case should be decided (e.g., cards go to nobody). |
| B6 | Low | `agents/observation.py:34-41` | Observation only for the current player; raises after round end (blocks terminal observations / per-agent `observe`). |
| B7 | Low | `game_engine.py:100` | `history` is cleared every round; no match-level event log exists for replays/UI. |
| B8 | Low | `evaluation/simulator.py:45-133` | No seat swapping; player 0 always opens round 1. On truncation `winner=None` is reported, not distinguished from "no winner" semantics by anything but `truncated`. |
| B9 | Low | `game_engine.py:341-416` | `render()` / `print_round_results()` print to stdout; no string/structured render for UIs or logs. |
| B10 | Info | `README.md:35,46` | "Random agents" listed as not done though `RandomAgent` exists; clone URL is `YOUR_USERNAME`. |
| B11 | Info | `card.py:37` | `Card.id` computes `list(Suit).index(...)` on every call — cheap now, but it is in the hot path once encodings use it. |

### Rule-convention points to confirm (not bugs)

These are implemented consistently; they are listed because published Chkobba rules vary:
- Face-card values `QUEEN=8, JACK=9, KING=10` (`card.py:21-23`).
- No re-deal when the initial table contains duplicate ranks/many equal cards.
- Chkobba on the last move of a round does not count (`rules.py:85-89`) — standard.
- Tie at/above target → match continues (`scoring.py:164-165`).
- Round 1 always starts with player 0; deal order starts at the round starter (`game_engine.py:134-142`).

---

## 5. Performance baseline (this machine, Python 3.12.4, single process)

- 2,000 random matches with extra capture-option analysis: 71 s.
- Engine steps with `Observation` construction: ≈ 6,400 steps/s. A full match ≈ 322 steps ≈ 50 ms.
- Sufficient for early PPO experiments; vectorised/multiprocess rollout or a faster observation encoder will matter for multi-seed studies (see ALGORITHM_DESIGN.md §8).

---

## 6. PettingZoo environment (added in Phase 2)

| File | Content |
|---|---|
| `environment/encoding.py` | `OBS_LAYOUT`/`OBS_SLICES` (seat-relative, `OBS_DIM` = 5,337), `STATE_LAYOUT` (`STATE_DIM` = 422), `canonical_legal_actions`, `action_mask`, `encode_observation`, `encode_state`, `MAX_ACTIONS = 64` |
| `environment/chkobba_env.py` | `ChkobbaEnv(AECEnv)`, `env()`, `raw_env()` |

- **Agents and order.** The agents are `player_0..3`, and `agent_selection` always equals `player_{engine.current_player_id}`. The opener of the first round is drawn from the env RNG unless `randomize_starting_player=False`.
- **Observation.** `{"observation": float32[5337], "action_mask": int8[64]}`, built only from public information plus the agent's own hand. A non-acting agent gets an all-zero mask and no candidate features.
- **Actions.** `Discrete(64)`: an index into `canonical_legal_actions` (sorted by played-card id, then captured ids). An invalid index raises `ValueError` and leaves the state unchanged. More than 64 legal actions raises `RuntimeError`; the observed maximum is 19.
- **Rewards and endings.**
  - Round mode: terminal reward `±(P_team − P_opp)/reward_scale`.
  - Match mode: ±1 on win/loss. Reaching `max_rounds` ends the episode by truncation, with reward 0.
  - Rewards appear only at the end of the episode and are zero-sum between teams; partners always get the same reward.
- **Global state.** `state()` gives the full global state, including hidden cards. It is meant only for centralized critics.
- **Tests not applicable as written.** PettingZoo's `test_state` (unmasked random actions) is replaced by the same checks under masked play. `max_cycles_test`, `parallel_api_test` and `bombardment_test` don't apply: the env is turn-based, has no `max_cycles`, and bombardment needs unmasked actions.

