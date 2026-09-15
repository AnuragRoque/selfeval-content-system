"""Run-level records and the LangGraph state object."""

from __future__ import annotations

from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.models.evaluation import Decision, EvaluationReport
from app.models.lesson import Lesson


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    #: A lesson passed every mandatory criterion.
    SHIPPED = "SHIPPED"
    #: The retry budget was spent and no lesson passed.
    REJECTED_MAX_RETRIES = "REJECTED_MAX_RETRIES"
    #: The generator could not produce a schema-valid lesson at all.
    REJECTED_GENERATOR_FAILURE = "REJECTED_GENERATOR_FAILURE"
    #: The quality gate itself was unavailable. We fail closed: unjudged
    #: content is never shipped.
    REJECTED_EVALUATOR_UNAVAILABLE = "REJECTED_EVALUATOR_UNAVAILABLE"

    @property
    def is_terminal(self) -> bool:
        return self is not RunStatus.RUNNING

    @property
    def shipped(self) -> bool:
        return self is RunStatus.SHIPPED


class RegenerationFeedback(BaseModel):
    """Delta-based instructions for the next generation attempt.

    Deliberately *not* "the previous lesson was bad, try again". The generator
    is told what to fix, what to leave alone, and where a naive fix would break
    something that currently works.
    """

    model_config = ConfigDict(extra="forbid")

    target_attempt: int
    must_fix: list[dict[str, str]] = Field(
        default_factory=list,
        description="One entry per failed criterion: id, name, reason, evidence, remediation.",
    )
    preserve: list[dict[str, str]] = Field(
        default_factory=list,
        description="Criteria that currently pass and must keep passing.",
    )
    regression_warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.must_fix


class AttemptRecord(BaseModel):
    """One full generate then evaluate then decide cycle."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int
    lesson: Lesson | None = None
    lesson_hash: str | None = None
    report: EvaluationReport | None = None
    decision: Decision | None = None
    generator_model: str = ""
    generator_prompt_version: str = ""
    generation_ms: int = 0
    generation_llm_calls: int = 0
    fault_injected: str | None = None
    generator_error: str | None = None
    feedback_used: RegenerationFeedback | None = None


class RunRecord(BaseModel):
    """Everything about one execution of the workflow."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    topic: str
    learner_profile_id: str
    status: RunStatus
    attempts: list[AttemptRecord] = Field(default_factory=list)
    final_attempt_number: int | None = None
    started_at: str = ""
    finished_at: str = ""
    duration_ms: int = 0

    app_version: str = ""
    rubric_version: str = ""
    generator_prompt_version: str = ""
    evaluator_prompt_version: str = ""
    regeneration_prompt_version: str = ""
    knowledge_brief_version: str = ""
    generator_model: str = ""
    evaluator_model: str = ""
    model_settings: dict[str, Any] = Field(default_factory=dict)

    total_llm_calls: int = 0
    guidance_note_ids: list[str] = Field(default_factory=list)
    termination_reason: str = ""


class WorkflowState(TypedDict, total=False):
    """LangGraph state.

    A TypedDict (LangGraph's native state shape) holding validated Pydantic
    objects. Nothing untyped is passed between nodes.
    """

    run_id: str
    topic: str
    profile: Any  # LearnerProfile
    settings: Any  # Settings
    deps: Any  # Dependencies (providers, repository, rubric)

    attempt_number: int
    retry_count: int
    max_retries: int

    guidance: Any  # GuidanceBlock | None
    lesson: Lesson | None
    report: EvaluationReport | None
    decision: Decision | None
    feedback: Any  # RegenerationFeedback | None
    history: list[AttemptRecord]

    status: RunStatus
    termination_reason: str
    generator_error: str | None
    fault: str | None
    total_llm_calls: int
    started_monotonic: float

    # Scratch values handed from `generate` to `persist_attempt`. Declared here
    # because LangGraph rejects state keys that the schema does not know about.
    _generation_ms: int
    _generation_calls: int
    _fault_injected: str | None
