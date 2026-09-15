"""The decision engine and retry policy.

These are the system's safety properties. They are pure functions, so they can
be tested exhaustively rather than sampled -- which is the whole reason the
shipping decision was kept out of the model in the first place.
"""

from __future__ import annotations

import pytest

from app.evaluation.decision import (
    MAX_CONSECUTIVE_UNCHANGED,
    NextStep,
    aggregate,
    decide_next_step,
    rejected_decision,
)
from app.evaluation.rubric import RUBRIC_VERSION, mandatory_ids
from app.models.evaluation import (
    CheckKind,
    CriterionResult,
    CriterionStatus,
    EvaluationReport,
    UnevaluatedCriterion,
)
from app.models.workflow import AttemptRecord


def make_report(
    attempt: int,
    statuses: dict[str, str],
    unevaluated: dict[str, str] | None = None,
) -> EvaluationReport:
    return EvaluationReport(
        attempt_number=attempt,
        results=[
            CriterionResult(
                criterion_id=criterion_id,
                status=CriterionStatus(status),
                reason=f"{criterion_id} -> {status}",
                remediation=None if status == "PASS" else "fix it",
                kind=CheckKind.LLM,
            )
            for criterion_id, status in statuses.items()
        ],
        unevaluated=[
            UnevaluatedCriterion(criterion_id=cid, reason=reason)
            for cid, reason in (unevaluated or {}).items()
        ],
        rubric_version=RUBRIC_VERSION,
        evaluator_prompt_version="test",
        evaluator_model="test",
    )


def all_pass() -> dict[str, str]:
    return dict.fromkeys(sorted(mandatory_ids()), "PASS")


def attempt_record(
    number: int, report: EvaluationReport, lesson_hash: str = "h"
) -> AttemptRecord:
    return AttemptRecord(
        attempt_number=number,
        lesson_hash=lesson_hash,
        report=report,
        decision=None,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_all_mandatory_pass_means_passed():
    decision = aggregate(
        make_report(1, all_pass()), attempt_number=1, history=[], lesson_hash="h1"
    )
    assert decision.passed


def test_one_mandatory_failure_blocks_shipping():
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h1"
    )
    assert not decision.passed
    assert decision.mandatory_failures == ["factual_accuracy"]


def test_optional_failure_does_not_block_shipping():
    statuses = all_pass()
    statuses["relatable_framing"] = "FAIL"
    statuses["vocabulary_simplicity"] = "FAIL"
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h1"
    )
    assert decision.passed
    assert sorted(decision.optional_failures) == [
        "relatable_framing",
        "vocabulary_simplicity",
    ]


def test_unevaluated_mandatory_criterion_blocks_shipping():
    """Fail closed. 'We could not check' must never behave like 'it passed'."""
    statuses = all_pass()
    del statuses["factual_accuracy"]
    decision = aggregate(
        make_report(1, statuses, unevaluated={"factual_accuracy": "judge timed out"}),
        attempt_number=1,
        history=[],
        lesson_hash="h1",
    )
    assert not decision.passed
    assert decision.unevaluated_mandatory == ["factual_accuracy"]
    assert not decision.mandatory_failures


def test_silently_missing_criterion_blocks_shipping():
    """A judge that just drops a criterion must not buy a pass by omission."""
    statuses = all_pass()
    del statuses["internal_coherence"]
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h1"
    )
    assert not decision.passed
    assert "internal_coherence" in decision.unevaluated_mandatory


def test_generator_failure_produces_a_blocking_decision():
    decision = rejected_decision(attempt_number=1, reason="generator exploded")
    assert not decision.passed
    assert set(decision.unevaluated_mandatory) == mandatory_ids()
    assert "generator exploded" in decision.explanation


# ---------------------------------------------------------------------------
# Regression detection
# ---------------------------------------------------------------------------


def test_regression_is_detected_when_a_fix_breaks_something_else():
    """The scenario from the brief: jargon fixed, accuracy broken."""
    first = all_pass()
    first["jargon_explained_before_use"] = "FAIL"
    history = [attempt_record(1, make_report(1, first), "hash-1")]

    second = all_pass()
    second["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(2, second), attempt_number=2, history=history, lesson_hash="hash-2"
    )

    assert not decision.passed
    assert decision.newly_fixed == ["jargon_explained_before_use"]
    assert [r.criterion_id for r in decision.regressions] == ["factual_accuracy"]
    assert decision.regressions[0].passed_on_attempt == 1
    assert decision.regressions[0].failed_on_attempt == 2


def test_a_criterion_that_never_passed_is_not_a_regression():
    first = all_pass()
    first["factual_accuracy"] = "FAIL"
    history = [attempt_record(1, make_report(1, first), "hash-1")]

    second = all_pass()
    second["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(2, second), attempt_number=2, history=history, lesson_hash="hash-2"
    )
    assert decision.regressions == []


def test_skipped_criterion_does_not_create_a_phantom_regression():
    """Attempt 2 skipped the judge; attempt 3 must compare against attempt 1."""
    history = [
        attempt_record(1, make_report(1, all_pass()), "h1"),
        attempt_record(
            2,
            make_report(
                2,
                {"structure_complete": "FAIL"},
                unevaluated={"factual_accuracy": "skipped: ..."},
            ),
            "h2",
        ),
    ]
    third = all_pass()
    third["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(3, third), attempt_number=3, history=history, lesson_hash="h3"
    )
    assert [r.criterion_id for r in decision.regressions] == ["factual_accuracy"]
    assert decision.regressions[0].passed_on_attempt == 1


def test_identical_regenerated_content_is_flagged():
    history = [attempt_record(1, make_report(1, all_pass()), "same-hash")]
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(2, statuses),
        attempt_number=2,
        history=history,
        lesson_hash="same-hash",
    )
    assert decision.unchanged_content


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------


def test_pass_ships_regardless_of_budget():
    decision = aggregate(
        make_report(1, all_pass()), attempt_number=1, history=[], lesson_hash="h"
    )
    step, _ = decide_next_step(decision, retry_count=0, max_retries=2)
    assert step is NextStep.SHIP


@pytest.mark.parametrize("retry_count", [0, 1])
def test_retry_while_budget_remains(retry_count):
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h"
    )
    step, _ = decide_next_step(decision, retry_count=retry_count, max_retries=2)
    assert step is NextStep.RETRY


def test_stop_when_budget_is_spent():
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(3, statuses), attempt_number=3, history=[], lesson_hash="h"
    )
    step, reason = decide_next_step(decision, retry_count=2, max_retries=2)
    assert step is NextStep.STOP
    assert "budget exhausted" in reason


def test_zero_retries_stops_immediately_on_failure():
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h"
    )
    step, _ = decide_next_step(decision, retry_count=0, max_retries=0)
    assert step is NextStep.STOP


def test_none_decision_is_treated_as_failure():
    step, _ = decide_next_step(None, retry_count=0, max_retries=2)
    assert step is NextStep.RETRY
    step, _ = decide_next_step(None, retry_count=2, max_retries=2)
    assert step is NextStep.STOP


def test_stagnation_stops_early():
    """A generator that ignores feedback will not start obeying it on attempt 3."""
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(2, statuses), attempt_number=2, history=[], lesson_hash="h"
    )
    step, reason = decide_next_step(
        decision,
        retry_count=0,
        max_retries=5,
        consecutive_unchanged=MAX_CONSECUTIVE_UNCHANGED,
    )
    assert step is NextStep.STOP
    assert "identical content" in reason


@pytest.mark.parametrize("max_retries", [0, 1, 2, 5])
@pytest.mark.parametrize("corrupted_retry_count", [-5, 0, 3, 999])
def test_policy_terminates_for_any_counter_value(max_retries, corrupted_retry_count):
    """Invariant #1: the workflow always terminates.

    Even with a corrupted counter, the policy returns one of three values and
    only one of them continues the loop -- and that one requires
    `retry_count < max_retries`, which cannot hold forever because the counter
    only increases.
    """
    statuses = all_pass()
    statuses["factual_accuracy"] = "FAIL"
    decision = aggregate(
        make_report(1, statuses), attempt_number=1, history=[], lesson_hash="h"
    )
    step, _ = decide_next_step(
        decision, retry_count=corrupted_retry_count, max_retries=max_retries
    )
    assert step in {NextStep.RETRY, NextStep.STOP}
    if corrupted_retry_count >= max_retries:
        assert step is NextStep.STOP
