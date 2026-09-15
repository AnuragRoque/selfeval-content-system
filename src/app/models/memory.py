"""Memory-layer models: failure statistics and the guidance derived from them."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FailurePattern(BaseModel):
    """How often a criterion has failed historically."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    total_failures: int
    same_topic_failures: int
    cross_topic_failures: int
    runs_affected: int
    #: Times this criterion failed on attempt N and passed on attempt N+1 of the
    #: same run. Evidence that feedback for this criterion actually works.
    successful_corrections: int = 0
    last_seen_at: str | None = None
    weight: float = 0.0


class GuidanceNote(BaseModel):
    """One actionable instruction derived from history.

    Every note carries provenance. A reviewer can ask "why is the generator
    being told this?" and get run ids and counts, not vibes.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    criterion_id: str
    text: str
    occurrences: int
    weight: float
    source_run_ids: list[str] = Field(default_factory=list)
    evidence_excerpt: str | None = None


class GuidanceBlock(BaseModel):
    """The compact historical-guidance payload handed to the generator."""

    model_config = ConfigDict(extra="forbid")

    notes: list[GuidanceNote] = Field(default_factory=list)
    derived_at: str = ""
    runs_considered: int = 0
    #: Set when memory was unreachable. The generator is then told nothing at
    #: all. It is never told a fabricated history.
    degraded: bool = False
    degraded_reason: str | None = None

    def is_empty(self) -> bool:
        return not self.notes
