"""The decision engine.

This module is the reason the system can be trusted. Everything upstream is
probabilistic; everything here is a pure function over recorded facts.

Three rules, enforced in code rather than in a prompt:

1. **The model never decides.** The evaluator emits per-criterion judgements.
   Whether a lesson ships is `all(mandatory criteria passed)`, computed here.
2. **Silence is not consent.** A mandatory criterion that was not evaluated
   blocks shipping exactly like a FAIL. A judge that crashes cannot ship content
   by omission.
3. **The loop always ends.** The next step is a function of the retry counter
   and the decision, and the counter only ever increases.
"""

from __future__ import annotations

from enum import Enum

from app.evaluation.rubric import CRITERIA_BY_ID, criterion_name, mandatory_ids
from app.models.evaluation import Decision, EvaluationReport, Regression, Severity
from app.models.workflow import AttemptRecord

#: Stop retrying if the generator returns identical content this many times in a
#: row. A generator that ignores feedback will not start obeying it on attempt 3,
#: and burning the budget to prove that wastes the reviewer's time and tokens.
MAX_CONSECUTIVE_UNCHANGED = 2


class NextStep(str, Enum):
    SHIP = "SHIP"
    RETRY = "RETRY"
    STOP = "STOP"


def aggregate(
    report: EvaluationReport,
    *,
    attempt_number: int,
    history: list[AttemptRecord],
    lesson_hash: str | None,
) -> Decision:
    """Turn a raw evaluation report into a verdict.

    Args:
        report: raw per-criterion judgements for this attempt.
        attempt_number: 1-based; attempt 1 is the initial generation.
        history: previously completed attempts, oldest first.
        lesson_hash: content hash of the lesson just evaluated.
    """
    results = report.by_id()
    mandatory = mandatory_ids()

    mandatory_failures = sorted(
        cid for cid, result in results.items() if cid in mandatory and not result.passed
    )
    optional_failures = sorted(
        cid for cid, result in results.items() if cid not in mandatory and not result.passed
    )

    # Explicitly unevaluated, plus anything the evaluator silently dropped.
    declared_unevaluated = {u.criterion_id for u in report.unevaluated}
    silently_missing = {
        cid for cid in mandatory if cid not in results and cid not in declared_unevaluated
    }
    unevaluated_mandatory = sorted((declared_unevaluated & mandatory) | silently_missing)

    passed = not mandatory_failures and not unevaluated_mandatory

    regressions = _detect_regressions(
        failing_now=set(mandatory_failures) | set(optional_failures),
        attempt_number=attempt_number,
        history=history,
        results=results,
    )
    newly_fixed = _detect_fixes(results=results, history=history)

    previous_hash = history[-1].lesson_hash if history else None
    unchanged = bool(lesson_hash and previous_hash and lesson_hash == previous_hash)

    return Decision(
        attempt_number=attempt_number,
        passed=passed,
        mandatory_failures=mandatory_failures,
        optional_failures=optional_failures,
        unevaluated_mandatory=unevaluated_mandatory,
        newly_fixed=newly_fixed,
        regressions=regressions,
        unchanged_content=unchanged,
        explanation=_explain(
            passed, mandatory_failures, unevaluated_mandatory, optional_failures
        ),
    )


def rejected_decision(
    *, attempt_number: int, reason: str, criterion_ids: list[str] | None = None
) -> Decision:
    """A verdict for an attempt that never produced an evaluable lesson."""
    blocked = criterion_ids if criterion_ids is not None else sorted(mandatory_ids())
    return Decision(
        attempt_number=attempt_number,
        passed=False,
        mandatory_failures=[],
        unevaluated_mandatory=blocked,
        explanation=reason,
    )


def decide_next_step(
    decision: Decision | None,
    *,
    retry_count: int,
    max_retries: int,
    consecutive_unchanged: int = 0,
) -> tuple[NextStep, str]:
    """Pure retry policy. Returns (step, human-readable reason).

    Termination argument: `retry_count` is incremented exactly once per
    regeneration and never reset, so after at most `max_retries` retries the
    first branch below is unreachable and STOP is returned. The workflow
    therefore performs at most `max_retries + 1` generations.
    """
    if decision is not None and decision.passed:
        return NextStep.SHIP, "all mandatory criteria passed"

    if consecutive_unchanged >= MAX_CONSECUTIVE_UNCHANGED:
        return (
            NextStep.STOP,
            f"generator returned identical content {consecutive_unchanged} times; "
            "further retries cannot help",
        )

    if retry_count >= max_retries:
        return (
            NextStep.STOP,
            f"retry budget exhausted ({retry_count}/{max_retries})",
        )

    return (
        NextStep.RETRY,
        f"retry {retry_count + 1} of {max_retries}",
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _detect_regressions(
    *,
    failing_now: set[str],
    attempt_number: int,
    history: list[AttemptRecord],
    results: dict,
) -> list[Regression]:
    """Find criteria that passed on an earlier attempt and fail now.

    Compared against the most recent *earlier attempt in which the criterion was
    actually evaluated*, not blindly against attempt 1 -- otherwise a criterion
    skipped on attempt 2 would produce a phantom regression on attempt 3.
    """
    regressions: list[Regression] = []
    for criterion_id in sorted(failing_now):
        for earlier in reversed(history):
            if earlier.report is None:
                continue
            previous = earlier.report.by_id().get(criterion_id)
            if previous is None:
                continue
            if previous.passed:
                current = results.get(criterion_id)
                regressions.append(
                    Regression(
                        criterion_id=criterion_id,
                        passed_on_attempt=earlier.attempt_number,
                        failed_on_attempt=attempt_number,
                        reason=current.reason if current else "failed after regeneration",
                    )
                )
            break  # only the most recent evaluated attempt matters
    return regressions


def _detect_fixes(*, results: dict, history: list[AttemptRecord]) -> list[str]:
    """Criteria that failed on the previous evaluated attempt and pass now."""
    for earlier in reversed(history):
        if earlier.report is None:
            continue
        previous = earlier.report.by_id()
        return sorted(
            cid
            for cid, result in results.items()
            if result.passed and cid in previous and not previous[cid].passed
        )
    return []


def _explain(
    passed: bool,
    mandatory_failures: list[str],
    unevaluated_mandatory: list[str],
    optional_failures: list[str],
) -> str:
    if passed:
        note = ""
        if optional_failures:
            note = (
                " Optional signals not met (non-blocking): "
                + ", ".join(criterion_name(c) for c in optional_failures)
                + "."
            )
        return "Every mandatory criterion passed." + note

    parts: list[str] = []
    if mandatory_failures:
        parts.append(
            f"{len(mandatory_failures)} mandatory criterion/criteria failed: "
            + ", ".join(criterion_name(c) for c in mandatory_failures)
        )
    if unevaluated_mandatory:
        parts.append(
            f"{len(unevaluated_mandatory)} mandatory criterion/criteria could not be "
            "evaluated (treated as blocking): "
            + ", ".join(criterion_name(c) for c in unevaluated_mandatory)
        )
    return ". ".join(parts) + "."


def severity_of(criterion_id: str) -> Severity:
    criterion = CRITERIA_BY_ID.get(criterion_id)
    return criterion.severity if criterion else Severity.OPTIONAL
