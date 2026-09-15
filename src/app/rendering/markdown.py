"""Structured objects to Markdown.

Rendering lives here and nowhere else, so the same lesson text is shown to the
judge, written to the artifact and printed to the console. If the judge saw a
different rendering from the reviewer, the evidence quotes in an evaluation
report would not be findable in the shipped lesson.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.evaluation.rubric import CRITERIA_BY_ID, criterion_name
from app.models.evaluation import CheckKind, EvaluationReport, Severity
from app.models.lesson import Lesson
from app.models.memory import GuidanceBlock
from app.models.workflow import AttemptRecord, RunRecord, RunStatus


def lesson_to_markdown(lesson: Lesson, *, include_metadata: bool = True) -> str:
    """Render a lesson the way a learner would read it."""
    out: list[str] = [f"# {lesson.title}", ""]

    for section in lesson.sections:
        out.append(f"## {section.heading}")
        out.append("")
        out.append(section.body.strip())
        out.append("")

    example = lesson.worked_example
    out.append("## Worked example")
    out.append("")
    out.append(example.scenario.strip())
    out.append("")
    for index, step in enumerate(example.steps, 1):
        out.append(f"{index}. {step.strip()}")
    out.append("")
    out.append(f"**Result:** {example.outcome.strip()}")
    out.append("")

    if lesson.glossary:
        out.append("## Words explained")
        out.append("")
        for entry in lesson.glossary:
            out.append(f"- **{entry.term}** - {entry.plain_meaning.strip()}")
        out.append("")

    if lesson.limitations:
        out.append("## What RAG cannot do")
        out.append("")
        for limitation in lesson.limitations:
            out.append(f"- {limitation.strip()}")
        out.append("")

    if lesson.key_takeaways:
        out.append("## Recap")
        out.append("")
        for takeaway in lesson.key_takeaways:
            out.append(f"- {takeaway.strip()}")
        out.append("")

    if include_metadata:
        out.append("---")
        out.append("")
        out.append(
            f"*{lesson.word_count()} words - {len(lesson.sections)} sections - "
            f"content hash `{lesson.content_hash()}`*"
        )
        out.append("")

    return "\n".join(out).rstrip() + "\n"


def report_to_markdown(report: EvaluationReport) -> str:
    """Render one evaluation report as a table plus failure detail."""
    out: list[str] = []
    out.append("| Criterion | Severity | Checked by | Result |\n|---|---|---|---|")
    for result in report.results:
        criterion = CRITERIA_BY_ID.get(result.criterion_id)
        severity = criterion.severity.value if criterion else "?"
        kind = "code" if result.kind is CheckKind.DETERMINISTIC else "LLM"
        mark = "PASS" if result.passed else "**FAIL**"
        out.append(
            f"| {criterion_name(result.criterion_id)} | {severity} | {kind} | {mark} |"
        )
    for entry in report.unevaluated:
        out.append(
            f"| {criterion_name(entry.criterion_id)} | "
            f"{_severity_of(entry.criterion_id)} | - | *not evaluated* |"
        )
    out.append("")

    failures = report.failures()
    if failures:
        out.append("**Failure detail**")
        out.append("")
        for result in failures:
            out.append(f"- **{criterion_name(result.criterion_id)}**")
            out.append(f"  - Reason: {result.reason}")
            if result.evidence:
                out.append(f"  - Evidence: `{_one_line(result.evidence)}`")
            if result.remediation:
                out.append(f"  - Required change: {result.remediation}")
        out.append("")

    if report.unevaluated:
        out.append("**Not evaluated**")
        out.append("")
        for entry in report.unevaluated:
            out.append(f"- {criterion_name(entry.criterion_id)}: {entry.reason}")
        out.append("")

    return "\n".join(out)


def run_to_markdown(
    run: RunRecord,
    *,
    guidance: GuidanceBlock | None = None,
) -> str:
    """The full human-readable artifact for one run."""
    out: list[str] = []
    shipped = run.status.shipped
    headline = "READY TO SHIP" if shipped else f"REJECTED ({run.status.value})"

    out.append(f"# Lesson run `{run.run_id}` - {headline}")
    out.append("")
    out.append(f"**Topic:** {run.topic}  ")
    out.append(f"**Learner profile:** `{run.learner_profile_id}`  ")
    out.append(f"**Final status:** `{run.status.value}`  ")
    out.append(f"**Termination reason:** {run.termination_reason or '-'}  ")
    out.append(
        f"**Attempts:** {len(run.attempts)} of {len(run.attempts)} used - "
        f"**LLM calls:** {run.total_llm_calls} - "
        f"**Duration:** {run.duration_ms / 1000:.1f}s"
    )
    out.append("")

    out.append("## Run metadata")
    out.append("")
    out.append("| Field | Value |")
    out.append("|---|---|")
    for label, value in (
        ("Started (UTC)", run.started_at),
        ("Finished (UTC)", run.finished_at),
        ("App version", run.app_version),
        ("Rubric version", run.rubric_version),
        ("Generator prompt", run.generator_prompt_version),
        ("Evaluator prompt", run.evaluator_prompt_version),
        ("Regeneration prompt", run.regeneration_prompt_version),
        ("Knowledge brief", run.knowledge_brief_version),
        ("Generator model", run.generator_model),
        ("Evaluator model", run.evaluator_model),
    ):
        out.append(f"| {label} | `{value}` |")
    for key, value in sorted(run.model_settings.items()):
        out.append(f"| {key} | `{value}` |")
    out.append("")

    out.append("## Historical guidance used")
    out.append("")
    if guidance is None or guidance.is_empty():
        detail = "none"
        if guidance is not None and guidance.degraded:
            detail = f"unavailable ({guidance.degraded_reason})"
        out.append(f"No guidance applied ({detail}).")
    else:
        out.append(
            f"Derived from {guidance.runs_considered} previous run(s) at "
            f"{guidance.derived_at}:"
        )
        out.append("")
        for note in guidance.notes:
            out.append(
                f"- **{criterion_name(note.criterion_id)}** (seen {note.occurrences}x, "
                f"weight {note.weight:.1f}): {note.text}"
            )
            if note.source_run_ids:
                out.append(
                    f"  - Source runs: {', '.join(f'`{r}`' for r in note.source_run_ids[:5])}"
                )
    out.append("")

    out.append("## Attempt history")
    out.append("")
    for attempt in run.attempts:
        out.append(_attempt_section(attempt))

    final = _final_attempt(run)
    out.append("## Final lesson")
    out.append("")
    if shipped and final is not None and final.lesson is not None:
        out.append(lesson_to_markdown(final.lesson))
    elif final is not None and final.lesson is not None:
        out.append(
            "> **This lesson was NOT approved.** It is included only so the "
            "rejection can be audited."
        )
        out.append("")
        out.append(lesson_to_markdown(final.lesson))
    else:
        out.append("No lesson was produced.")
    out.append("")

    return "\n".join(out).rstrip() + "\n"


def _attempt_section(attempt: AttemptRecord) -> str:
    out: list[str] = []
    label = (
        "initial generation"
        if attempt.attempt_number == 1
        else (f"retry {attempt.attempt_number - 1}")
    )
    out.append(f"### Attempt {attempt.attempt_number} ({label})")
    out.append("")

    if attempt.fault_injected:
        out.append(
            f"> Fault injected for this attempt: `{attempt.fault_injected}` "
            "(deliberate, deterministic; see docs/design-decisions.md)."
        )
        out.append("")

    if attempt.generator_error:
        out.append(f"**Generation failed:** {attempt.generator_error}")
        out.append("")
        return "\n".join(out)

    decision = attempt.decision
    verdict = "PASSED" if decision and decision.passed else "REJECTED"
    out.append(f"**Verdict:** {verdict}  ")
    if attempt.lesson is not None:
        out.append(
            f"**Lesson:** {attempt.lesson.word_count()} words, "
            f"hash `{attempt.lesson_hash}`  "
        )
    if attempt.report is not None:
        out.append(
            f"**Cost:** {attempt.generation_llm_calls} generation call(s), "
            f"{attempt.report.llm_calls} evaluation call(s), "
            f"{(attempt.generation_ms + attempt.report.duration_ms) / 1000:.1f}s"
        )
    out.append("")

    if attempt.feedback_used is not None and attempt.feedback_used.must_fix:
        out.append("**Feedback this attempt was asked to act on:**")
        out.append("")
        for item in attempt.feedback_used.must_fix:
            out.append(f"- {item['name']}: {item['remediation'] or item['reason']}")
        out.append("")

    if attempt.report is not None:
        out.append(report_to_markdown(attempt.report))

    if decision is not None:
        if decision.newly_fixed:
            out.append(
                "**Fixed since previous attempt:** "
                + ", ".join(criterion_name(c) for c in decision.newly_fixed)
            )
            out.append("")
        if decision.regressions:
            out.append("**REGRESSIONS introduced by this rewrite:**")
            out.append("")
            for regression in decision.regressions:
                out.append(
                    f"- `{criterion_name(regression.criterion_id)}` passed on attempt "
                    f"{regression.passed_on_attempt}, fails now: {regression.reason}"
                )
            out.append("")
        if decision.unchanged_content:
            out.append("> The regenerated lesson was identical to the previous one.")
            out.append("")

    return "\n".join(out)


def _final_attempt(run: RunRecord) -> AttemptRecord | None:
    if run.final_attempt_number is not None:
        for attempt in run.attempts:
            if attempt.attempt_number == run.final_attempt_number:
                return attempt
    for attempt in reversed(run.attempts):
        if attempt.lesson is not None:
            return attempt
    return None


def _severity_of(criterion_id: str) -> str:
    criterion = CRITERIA_BY_ID.get(criterion_id)
    return criterion.severity.value if criterion else Severity.OPTIONAL.value


def _one_line(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit] + ("..." if len(collapsed) > limit else "")


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def status_headline(status: RunStatus) -> str:
    return {
        RunStatus.SHIPPED: "READY TO SHIP",
        RunStatus.REJECTED_MAX_RETRIES: "FINAL REJECTED - retry budget exhausted",
        RunStatus.REJECTED_GENERATOR_FAILURE: "FINAL REJECTED - generator failure",
        RunStatus.REJECTED_EVALUATOR_UNAVAILABLE: "FINAL REJECTED - evaluator unavailable",
        RunStatus.RUNNING: "RUNNING",
    }[status]
