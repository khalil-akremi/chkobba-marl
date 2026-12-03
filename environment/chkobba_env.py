"""PettingZoo AEC environment for Chkobba.

A thin wrapper around `game.game_engine.GameEngine`: the engine decides
everything about the rules; the environment only translates between
engine objects and PettingZoo's arrays, and turns scores into rewards.

Agents: ``player_0`` .. ``player_3``. Team = seat % 2, so ``player_0`` and
``player_2`` are partners against ``player_1`` and ``player_3``.

Episode modes
-------------
``"round"`` (default)
    One round (36 moves) per episode. At the end every player receives
    ``(own team points - opponent points) / reward_scale``; partners get the
    same reward and the two teams' rewards sum to zero.
``"match"``
    Rounds continue until a team wins (``target_score``, default 21). The
    winning team's players receive +1, the losers -1, at the end. If
    ``max_rounds`` rounds pass without a winner, the episode is *truncated*
    with reward 0.

Actions
-------
``Discrete(MAX_ACTIONS)``: index ``k`` is the k-th action of
``encoding.canonical_legal_actions(engine)``. ``observation["action_mask"]``
marks the valid indices. An invalid index raises ``ValueError`` and leaves
the game unchanged.
"""

from __future__ import annotations

import numpy as np
from gymnasium import logger, spaces
from pettingzoo import AECEnv

from game.action import Action
from game.game_engine import GameEngine
from environment.encoding import (
    MAX_ACTIONS,
    OBS_DIM,
    OBS_VERSION,
    STATE_DIM,
    action_mask,
    canonical_key,
    canonical_legal_actions,
    encode_observation,
    encode_state,
)


EPISODE_MODES = ("round", "match")


def agent_name(player_id: int) -> str:
    return f"player_{player_id}"


def agent_id(agent: str) -> int:
    return int(agent.rsplit("_", 1)[1])


class ChkobbaEnv(AECEnv):

    metadata = {
        "name": "chkobba_v0",
        "render_modes": ["ansi"],
        "is_parallelizable": False,
        "obs_version": OBS_VERSION,
    }

    def __init__(
        self,
        episode_mode: str = "round",
        target_score: int = 21,
        max_rounds: int = 200,
        reward_scale: float = 5.0,
        randomize_starting_player: bool = True,
        render_mode: str | None = None,
    ):
        super().__init__()

        if episode_mode not in EPISODE_MODES:
            raise ValueError(f"episode_mode must be one of {EPISODE_MODES}")
        if target_score <= 0 or max_rounds <= 0 or reward_scale <= 0:
            raise ValueError("target_score, max_rounds and reward_scale must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")

        self.episode_mode = episode_mode
        self.target_score = target_score
        self.max_rounds = max_rounds
        self.reward_scale = float(reward_scale)
        self.randomize_starting_player = randomize_starting_player
        self.render_mode = render_mode

        self.possible_agents = [agent_name(i) for i in range(4)]

        # Spaces are created once so every call returns the same object.
        self._observation_spaces = {
            agent: spaces.Dict({
                "observation": spaces.Box(0.0, 1.0, (OBS_DIM,), np.float32),
                "action_mask": spaces.Box(0, 1, (MAX_ACTIONS,), np.int8),
            })
            for agent in self.possible_agents
        }
        self._action_spaces = {
            agent: spaces.Discrete(MAX_ACTIONS) for agent in self.possible_agents
        }
        self.state_space = spaces.Box(0.0, 1.0, (STATE_DIM,), np.float32)

        self._rng = np.random.default_rng()
        self.engine: GameEngine | None = None

    # ------------------------------------------------------------------ spaces

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_spaces[agent]

    # ------------------------------------------------------------------- reset

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        # A seed re-creates the environment RNG; without one, the RNG keeps
        # going, so consecutive resets give new (but reproducible) deals.
        # A brand-new engine is built every time, so a previous match can
        # never be replayed by accident.
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        engine_seed = int(self._rng.integers(0, 2**31 - 1))
        starting_player = (
            int(self._rng.integers(0, 4)) if self.randomize_starting_player else 0
        )

        self.engine = GameEngine(seed=engine_seed, target_score=self.target_score)
        self.engine.start_match(starting_player_id=starting_player)

        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: self._base_info(agent) for agent in self.agents}

        self.agent_selection = agent_name(self.engine.current_player_id)

    # -------------------------------------------------------------------- step

    def step(self, action) -> None:
        agent = self.agent_selection

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        legal = self.legal_actions()
        index = self._validate_action_index(action, len(legal))

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()

        event = self.engine.step(legal[index])

        if event["round_over"]:
            self._handle_round_over()

        done = any(self.terminations.values()) or any(self.truncations.values())
        if not done:
            self.agent_selection = agent_name(self.engine.current_player_id)

        self._accumulate_rewards()

    def _validate_action_index(self, action, num_legal: int) -> int:
        if action is None:
            raise ValueError("A live agent must take an action, not None")
        try:
            index = int(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Action must be an integer index, got {action!r}") from exc
        if index != action:
            raise ValueError(f"Action must be an integer index, got {action!r}")
        if not 0 <= index < num_legal:
            raise ValueError(
                f"Illegal action index {index}: {num_legal} legal action(s)"
            )
        return index

    def _handle_round_over(self) -> None:
        engine = self.engine
        round_points = (engine.round_scores[0].total, engine.round_scores[1].total)

        for agent in self.agents:
            info = self.infos[agent]
            info["round_points"] = round_points
            info["match_scores"] = (engine.match_scores[0], engine.match_scores[1])

        if self.episode_mode == "round":
            diff = round_points[0] - round_points[1]
            for agent in self.agents:
                sign = 1 if agent_id(agent) % 2 == 0 else -1
                self.rewards[agent] = sign * diff / self.reward_scale
            self.terminations = {agent: True for agent in self.agents}
            return

        if engine.match_over:
            for agent in self.agents:
                won = agent_id(agent) % 2 == engine.winner
                self.rewards[agent] = 1.0 if won else -1.0
                self.infos[agent]["winner"] = engine.winner
            self.terminations = {agent: True for agent in self.agents}
        elif engine.round_number >= self.max_rounds:
            self.truncations = {agent: True for agent in self.agents}
        else:
            engine.start_round()

    # ---------------------------------------------------------- observations

    def observe(self, agent: str) -> dict:
        player_id = agent_id(agent)
        return {
            "observation": encode_observation(self.engine, player_id),
            "action_mask": action_mask(self.engine, player_id),
        }

    def state(self) -> np.ndarray:
        return encode_state(self.engine)

    def _base_info(self, agent: str) -> dict:
        return {"team": agent_id(agent) % 2}

    # --------------------------------------------------------------- helpers

    def legal_actions(self) -> list[Action]:
        """Legal engine actions for the agent to move, in index order."""
        return canonical_legal_actions(self.engine)

    def action_to_index(self, action: Action) -> int:
        key = canonical_key(action)
        for index, legal in enumerate(self.legal_actions()):
            if canonical_key(legal) == key:
                return index
        raise ValueError(f"{action} is not legal now")

    # ----------------------------------------------------------------- render

    def render(self) -> str | None:
        if self.render_mode is None:
            logger.warn("render() called without a render_mode")
            return None

        engine = self.engine
        lines = [
            f"Round {engine.round_number} | Deal {engine.deal_number} | "
            f"Move {engine.move_number} | Deck {len(engine.deck)}",
            f"Match score: team 0 = {engine.match_scores[0]}, "
            f"team 1 = {engine.match_scores[1]}",
            "Table: [" + ", ".join(str(c) for c in engine.table) + "]",
        ]
        for p in engine.players:
            lines.append(
                f"{agent_name(p.player_id)} (team {p.team_id}): "
                f"[{', '.join(str(c) for c in p.hand)}] "
                f"captured={len(p.captured)} chkobbas={p.chkobbas}"
            )
        if not engine.round_over:
            lines.append(f"To play: {agent_name(engine.current_player_id)}")
        return "\n".join(lines)

    def close(self) -> None:
        pass


def raw_env(**kwargs) -> ChkobbaEnv:
    return ChkobbaEnv(**kwargs)


def env(**kwargs) -> ChkobbaEnv:
    return ChkobbaEnv(**kwargs)
