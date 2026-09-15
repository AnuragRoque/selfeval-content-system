"""Turning run history into generation guidance.

What this is
------------
Feedback-driven prompt adaptation. The system counts which rubric criteria fail
most often, ranks them, and prepends a short advisory block to the generator
prompt. Guidance text comes from curated templates keyed by criterion id, not
from a model, so the same history always yields the same guidance.

What this is not
----------------
Machine learning. No weights are updated, nothing is trained, and the system
does not discover new failure modes on its own -- it can only surface criteria
that already exist in the rubric. Calling it "self-learning" would be dishonest.
"Self-evolution" here means: what the generator is told changes, measurably, as
a function of recorded outcomes.

Ranking
-------
    weight = 3.0 * same-topic failures
           + 1.0 * cross-topic failures
           + 0.5 * demonstrated corrections

Same-topic failures dominate because they are the most transferable evidence.
The corrections term is a small tie-break toward advice that has *historically
produced a fix*, which is the closest thing available to a measure of whether a
note is useful rather than merely frequent.

A criterion needs `guidance_min_occurrences` failures before it becomes
guidance, so one unlucky run cannot rewrite the generator prompt.
"""

from __future__ import annotations

import hashlib

from app.evaluation.rubric import CRITERIA_BY_ID
from app.memory.repository import MemoryUnavailable, Repository
from app.memory.sanitize import sanitize_excerpt
from app.models.memory import FailurePattern, GuidanceBlock, GuidanceNote
from app.rendering.markdown import utc_now_iso
from app.utils.logging import get_logger

logger = get_logger(__name__)

SAME_TOPIC_WEIGHT = 3.0
CROSS_TOPIC_WEIGHT = 1.0
CORRECTION_WEIGHT = 0.5

#: Curated instruction per criterion. Deterministic and reviewable: a human can
#: read exactly what the system will say before it says it. The fallback derives
#: from the criterion's own pass condition, so a newly added criterion still
#: produces sane guidance without a code change.
GUIDANCE_TEMPLATES: dict[str, str] = {
    "structure_complete": (
        "Thin lessons have been rejected before. Write every section as full "
        "explanation, not a heading with one line under it."
    ),
    "has_worked_example": (
        "Missing or token worked examples are a repeat cause of rejection. "
        "Include one specific situation walked through step by step."
    ),
    "states_limitations": (
        "Lessons have been rejected for not saying where RAG fails. State at "
        "least three real limitations in full sentences."
    ),
    "has_recap": (
        "Lessons have been rejected for ending without a recap. Close with at "
        "least four short takeaway points."
    ),
    "covers_core_concepts": (
        "Required concepts have been missed before. Make sure retrieval, "
        "augmentation, generation, documents, chunks and embeddings each get "
        "explicit explanation."
    ),
    "no_forbidden_claims": (
        "False claims about RAG have been caught before. RAG never retrains, "
        "fine-tunes or updates the model, and the acronym is always "
        "Retrieval-Augmented Generation."
    ),
    "jargon_has_glossary": (
        "Unexplained jargon is a frequent cause of rejection. Every technical "
        "word you use anywhere, headings included, needs a glossary entry in "
        "everyday words."
    ),
    "sentence_length": (
        "Long sentences have caused rejections. Keep sentences under 18 words "
        "and put one idea in each."
    ),
    "factual_accuracy": (
        "Factual errors have been caught before. Every fact must come from the "
        "fact sheet, with no additions from memory."
    ),
    "retrieval_explained": (
        "The retrieval step has been judged too vague before. Say explicitly "
        "that the question is compared against stored pieces of text to find "
        "the closest matches."
    ),
    "generation_explained": (
        "The generation step has been judged incomplete before. Say explicitly "
        "that the found text is placed next to the question and that the model "
        "writes its answer from that text."
    ),
    "jargon_explained_before_use": (
        "Terms have been used before being explained. Introduce each term with "
        "a plain-word explanation at its first appearance, not later."
    ),
    "no_hidden_prerequisites": (
        "Hidden prerequisites have caused rejections. Assume no knowledge of "
        "programming, APIs, databases or mathematics."
    ),
    "motivation_clear": (
        "Lessons have been rejected for presenting the solution before the "
        "problem. Establish why a model cannot answer from private or recent "
        "information first."
    ),
    "example_quality": (
        "Examples have been judged too vague. Use a specific believable "
        "situation whose steps match the pipeline described earlier."
    ),
    "internal_coherence": (
        "Contradictions between sections have caused rejections. Check that "
        "later sections never contradict earlier ones."
    ),
}


def failure_patterns(
    repository: Repository, *, topic: str, exclude_run_id: str | None = None
) -> list[FailurePattern]:
    """Aggregate failure statistics. Raises :class:`MemoryUnavailable` on error."""
    rows = repository.failure_rows(topic=topic, exclude_run_id=exclude_run_id)
    corrections = repository.correction_counts()

    patterns: list[FailurePattern] = []
    for row in rows:
        criterion_id = row["criterion_id"]
        same = int(row["same_topic"] or 0)
        cross = int(row["cross_topic"] or 0)
        fixed = corrections.get(criterion_id, 0)
        patterns.append(
            FailurePattern(
                criterion_id=criterion_id,
                total_failures=int(row["total_failures"] or 0),
                same_topic_failures=same,
                cross_topic_failures=cross,
                runs_affected=int(row["runs_affected"] or 0),
                successful_corrections=fixed,
                last_seen_at=row["last_seen"],
                weight=(
                    SAME_TOPIC_WEIGHT * same
                    + CROSS_TOPIC_WEIGHT * cross
                    + CORRECTION_WEIGHT * fixed
                ),
            )
        )
    patterns.sort(key=lambda p: (-p.weight, p.criterion_id))
    return patterns


def derive_guidance(
    repository: Repository,
    *,
    topic: str,
    max_notes: int = 3,
    min_occurrences: int = 2,
    exclude_run_id: str | None = None,
) -> GuidanceBlock:
    """Build the advisory block for the generator.

    Never raises. A memory failure produces a *degraded* block, which the
    generator prompt renders as an explicit "history unavailable" statement
    rather than as an empty history.
    """
    try:
        runs_considered = repository.count_runs(exclude_run_id=exclude_run_id)
        patterns = failure_patterns(
            repository, topic=topic, exclude_run_id=exclude_run_id
        )
    except (MemoryUnavailable, Exception) as exc:
        logger.warning("memory unavailable, continuing without guidance: %s", exc)
        return GuidanceBlock(
            derived_at=utc_now_iso(),
            degraded=True,
            degraded_reason=f"{type(exc).__name__}: {exc}",
        )

    notes: list[GuidanceNote] = []
    for pattern in patterns:
        if len(notes) >= max_notes:
            break
        if pattern.total_failures < min_occurrences:
            continue
        if pattern.criterion_id not in CRITERIA_BY_ID:
            # A criterion from an older rubric version. Stale history must not
            # become a requirement under the current rubric.
            logger.debug(
                "ignoring historical failures for retired criterion %s",
                pattern.criterion_id,
            )
            continue

        source_runs, excerpt = _provenance(repository, pattern.criterion_id)
        notes.append(
            GuidanceNote(
                id=_note_id(pattern.criterion_id, pattern.total_failures),
                criterion_id=pattern.criterion_id,
                text=_template_for(pattern.criterion_id),
                occurrences=pattern.total_failures,
                weight=pattern.weight,
                source_run_ids=source_runs,
                evidence_excerpt=excerpt,
            )
        )

    return GuidanceBlock(
        notes=notes,
        derived_at=utc_now_iso(),
        runs_considered=runs_considered,
    )


def _provenance(repository: Repository, criterion_id: str) -> tuple[list[str], str | None]:
    try:
        rows = repository.recent_failure_examples(criterion_id=criterion_id, limit=3)
    except Exception:
        return [], None
    run_ids = [row["run_id"] for row in rows]
    excerpt = None
    for row in rows:
        excerpt = sanitize_excerpt(row["evidence"])
        if excerpt:
            break
    return run_ids, excerpt


def _template_for(criterion_id: str) -> str:
    template = GUIDANCE_TEMPLATES.get(criterion_id)
    if template:
        return template
    criterion = CRITERIA_BY_ID.get(criterion_id)
    if criterion is None:
        return f"Criterion {criterion_id} has failed before. Satisfy it explicitly."
    return f"'{criterion.name}' has failed before. Requirement: {criterion.pass_condition}"


def _note_id(criterion_id: str, occurrences: int) -> str:
    digest = hashlib.sha256(f"{criterion_id}:{occurrences}".encode()).hexdigest()[:8]
    return f"gn-{criterion_id}-{digest}"
