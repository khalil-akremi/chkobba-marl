"""Request bodies (validated by FastAPI/pydantic). Responses are plain JSON
documented in docs/API.md."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AgentSpec(BaseModel):
    type: str = Field(description='"random" | "greedy" | "heuristic" | "checkpoint"')
    checkpoint: str | None = Field(None, description="Checkpoint id from GET /checkpoints (type=checkpoint)")
    deterministic: bool = Field(True, description="Trained policies: argmax (true) or sample (false)")
    seed: int | None = Field(None, description="Agent RNG seed; default game_seed * 10 + seat")
    label: str | None = Field(None, max_length=80, description="Display name")


class CreateGameRequest(BaseModel):
    agents: list[AgentSpec] = Field(description="Exactly four agents, seats 0-3 (teams {0,2} vs {1,3})")
    seed: int | None = Field(None, ge=0, description="Deal seed; random (and reported) when omitted")
    starting_player: int = Field(0, ge=0, le=3)
    target_score: int = Field(21, ge=1, le=1000)
    allow_omniscient: bool = Field(True, description="Allow the all-hands 'omniscient' observer view")

    @field_validator("agents")
    @classmethod
    def four_agents(cls, v):
        if len(v) != 4:
            raise ValueError("exactly four agents are required (seats 0-3)")
        return v


class ResumeRequest(BaseModel):
    delay_ms: int = Field(500, ge=0, le=60_000, description="Pause between autoplay steps")
