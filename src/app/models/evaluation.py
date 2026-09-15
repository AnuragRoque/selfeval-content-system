"""Rubric, criterion results, evaluation reports and the decision record.

Two rules are encoded structurally here rather than left to discipline:

1. A criterion result is binary. There is no score field to fall back on.
2. The *report* carries raw judgements only. Whether the lesson ships is
   computed by :mod:`app.evaluation.decision` and lives in :class:`Decision`.
   The evaluator has no way to express "ship it".
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CriterionStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class Severity(str, Enum):
    """Does this criterion block shipping?"""

    MANDATORY = "MANDATORY"
    #: Recorded and reported, but never blocks shipping and never triggers a
    #: retry. Optional signals exist so we can watch subjective properties
    #: without letting taste destabilise the retry loop.
    OPTIONAL = "OPTIONAL"


class CheckKind(str, Enum):
    """Who produced the judgement?"""

    DETERMINISTIC = "DETERMINISTIC"
    LLM = "LLM"


class Category(str, Enum):
    ACCURACY = "accuracy"
    ACCESSIBILITY = "accessibility"
    TEACHING = "teaching"
    COMPLETENESS = "completeness"
    SELF_CONTAINMENT = "self_containment"


class RubricCriterion(BaseModel):
    """One testable property of a good lesson."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    category: Category
    severity: Severity
    kind: CheckKind
    definition: str = Field(
        description="What the criterion means, for humans and for the judge."
    )
    pass_condition: str = Field(description="The exact condition that must hold to PASS.")
    fail_examples: tuple[str, ...] = Field(
        default=(),
        description="Concrete FAIL cases. Few-shot anchors that reduce judge drift.",
    )
    #: Is a PASS a claim that the lesson *contains* something?
    #:
    #: True  -- "the lesson explains retrieval". A quotation exists, so a judge
    #:          that passes without one has not looked.
    #: False -- "no statement is factually wrong". This is an absence claim;
    #:          there is nothing to quote, and demanding a quotation punishes a
    #:          judge for being right.
    #:
    #: Learned the hard way: requiring evidence on every PASS made
    #: `factual_accuracy` permanently unevaluable on a real run, and an
    #: unevaluated mandatory criterion blocks shipping -- so the system could
    #: not ship anything at all. See docs/design-decisions.md #11.
    quotable_on_pass: bool = True


class CriterionResult(BaseModel):
    """A single binary judgement."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    status: CriterionStatus
    reason: str = Field(description="Why this status. Must be specific enough to act on.")
    evidence: str | None = Field(
        default=None,
        description="Quoted excerpt from the lesson supporting the judgement.",
    )
    remediation: str | None = Field(
        default=None,
        description="What to change. Required in practice for FAIL.",
    )
    kind: CheckKind = CheckKind.LLM

    @property
    def passed(self) -> bool:
        return self.status is CriterionStatus.PASS


class UnevaluatedCriterion(BaseModel):
    """A criterion we could not judge, and why.

    This exists so "we never checked" can never be silently confused with
    "we checked and it passed". A mandatory criterion that was not evaluated
    blocks shipping exactly like a FAIL.
    """

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    reason: str


class EvaluationReport(BaseModel):
    """Everything the evaluation layer produced for one lesson version."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int
    results: list[CriterionResult] = Field(default_factory=list)
    unevaluated: list[UnevaluatedCriterion] = Field(default_factory=list)

    rubric_version: str
    evaluator_prompt_version: str
    evaluator_model: str
    llm_calls: int = 0
    duration_ms: int = 0
    notes: list[str] = Field(default_factory=list)

    def by_id(self) -> dict[str, CriterionResult]:
        return {r.criterion_id: r for r in self.results}

    def failures(self) -> list[CriterionResult]:
        return [r for r in self.results if not r.passed]

    def passes(self) -> list[CriterionResult]:
        return [r for r in self.results if r.passed]


class Regression(BaseModel):
    """A criterion that passed on an earlier attempt and fails now."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    passed_on_attempt: int
    failed_on_attempt: int
    reason: str


class Decision(BaseModel):
    """The deterministic verdict. Computed by code, never by a model."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int
    passed: bool
    mandatory_failures: list[str] = Field(default_factory=list)
    optional_failures: list[str] = Field(default_factory=list)
    unevaluated_mandatory: list[str] = Field(default_factory=list)
    newly_fixed: list[str] = Field(default_factory=list)
    regressions: list[Regression] = Field(default_factory=list)
    unchanged_content: bool = Field(
        default=False,
        description="True when the regenerated lesson is identical to the previous one.",
    )
    explanation: str = ""
