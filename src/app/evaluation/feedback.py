"""Builds the regeneration brief.

"Your lesson failed, try again" throws away everything the evaluator learned and
invites the generator to rewrite from scratch -- which is how a fix for one
criterion breaks three others.

The brief here is a *delta*:

* **FIX** -- each failed criterion with the judge's reason, the offending
  excerpt, and a concrete remediation.
* **PRESERVE** -- criteria that already pass, named explicitly, so the generator
  knows what it is being graded on keeping.
* **REGRESSION RISKS** -- criteria that a previous regeneration already broke.
  Repeating a mistake the system has already observed is the failure mode this
  section exists to prevent.
"""

from __future__ import annotations

from app.evaluation.rubric import CRITERIA_BY_ID, criterion_name
from app.models.evaluation import Decision, EvaluationReport
from app.models.workflow import RegenerationFeedback

MAX_EVIDENCE_CHARS = 280


def build_feedback(
    *,
    report: EvaluationReport,
    decision: Decision,
    target_attempt: int,
) -> RegenerationFeedback:
    """Turn a rejection into actionable instructions for the next attempt."""
    results = report.by_id()

    must_fix: list[dict[str, str]] = []
    # Mandatory failures first: they are the only thing blocking shipment.
    for criterion_id in decision.mandatory_failures:
        result = results.get(criterion_id)
        if result is None:
            continue
        criterion = CRITERIA_BY_ID.get(criterion_id)
        must_fix.append(
            {
                "criterion_id": criterion_id,
                "name": criterion_name(criterion_id),
                "requirement": criterion.pass_condition if criterion else "",
                "reason": result.reason,
                "evidence": (result.evidence or "")[:MAX_EVIDENCE_CHARS],
                "remediation": result.remediation or "",
            }
        )

    for criterion_id in decision.unevaluated_mandatory:
        criterion = CRITERIA_BY_ID.get(criterion_id)
        must_fix.append(
            {
                "criterion_id": criterion_id,
                "name": criterion_name(criterion_id),
                "requirement": criterion.pass_condition if criterion else "",
                "reason": (
                    "This criterion could not be evaluated on the previous attempt, "
                    "so it is treated as unmet."
                ),
                "evidence": "",
                "remediation": (
                    criterion.definition
                    if criterion
                    else "Satisfy this criterion explicitly."
                ),
            }
        )

    preserve = [
        {"criterion_id": r.criterion_id, "name": criterion_name(r.criterion_id)}
        for r in report.passes()
    ]

    warnings = [
        (
            f"'{criterion_name(reg.criterion_id)}' passed on attempt "
            f"{reg.passed_on_attempt} and broke on attempt {reg.failed_on_attempt} "
            f"({reg.reason}). Do not let it break again."
        )
        for reg in decision.regressions
    ]

    notes: list[str] = []
    if decision.optional_failures:
        notes.append(
            "Optional signals (improve if easy, but never at the cost of a "
            "mandatory criterion): "
            + ", ".join(criterion_name(c) for c in decision.optional_failures)
            + "."
        )
    if decision.unchanged_content:
        notes.append(
            "WARNING: your previous attempt was identical to the one before it. "
            "You must actually change the content this time."
        )

    return RegenerationFeedback(
        target_attempt=target_attempt,
        must_fix=must_fix,
        preserve=preserve,
        regression_warnings=warnings,
        notes=notes,
    )


def render_feedback_block(feedback: RegenerationFeedback) -> str:
    """Render the brief for inclusion in the regeneration prompt."""
    lines: list[str] = []

    lines.append("## MUST FIX (the lesson was rejected for these)")
    if not feedback.must_fix:
        lines.append("(none)")
    for index, item in enumerate(feedback.must_fix, 1):
        lines.append(f"\n{index}. {item['name']}  [id: {item['criterion_id']}]")
        if item.get("requirement"):
            lines.append(f"   REQUIREMENT: {item['requirement']}")
        lines.append(f"   WHY IT FAILED: {item['reason']}")
        if item.get("evidence"):
            lines.append(f'   OFFENDING TEXT: "{item["evidence"]}"')
        if item.get("remediation"):
            lines.append(f"   HOW TO FIX: {item['remediation']}")

    lines.append("\n## PRESERVE (these already pass; keep them passing)")
    if feedback.preserve:
        for item in feedback.preserve:
            lines.append(f"- {item['name']}")
    else:
        lines.append("(nothing passed yet)")

    if feedback.regression_warnings:
        lines.append("\n## REGRESSION RISKS (already broken once by a rewrite)")
        for warning in feedback.regression_warnings:
            lines.append(f"- {warning}")

    if feedback.notes:
        lines.append("\n## NOTES")
        for note in feedback.notes:
            lines.append(f"- {note}")

    return "\n".join(lines)
