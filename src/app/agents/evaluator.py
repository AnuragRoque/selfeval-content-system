"""The evaluator: an independent quality gate.

Independence is structural, not aspirational:

* different model from the generator (self-preference bias is measurable);
* it never sees the generator's prompt, the feedback history or the retry count
  -- only the lesson, the profile, the fact sheet and one criterion;
* one call per criterion, so a strong opinion about one property cannot leak
  into the judgement of another;
* it has no vocabulary for "ship it". Its output schema contains PASS/FAIL for
  one criterion and nothing else.

Hybrid order of operations, for cost as much as for reliability:

    deterministic checks  ->  (if a mandatory one failed, stop)  ->  LLM judge

A structurally broken lesson is rejected for zero judge calls.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.evaluation.deterministic_checks import run_deterministic_checks
from app.evaluation.evidence import evidence_is_grounded
from app.evaluation.rubric import (
    RUBRIC_VERSION,
    deterministic_criteria,
    llm_criteria,
    mandatory_ids,
)
from app.llm.base import LLMError, LLMProvider
from app.models.evaluation import (
    Category,
    CheckKind,
    CriterionResult,
    CriterionStatus,
    EvaluationReport,
    RubricCriterion,
    UnevaluatedCriterion,
)
from app.models.learner import LearnerProfile
from app.models.lesson import Lesson
from app.prompts import load_prompt
from app.rendering.markdown import lesson_to_markdown
from app.utils.logging import get_logger

logger = get_logger(__name__)

#: One judgement. Note what is absent: any notion of score, confidence, or
#: overall verdict.
_JUDGEMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["PASS", "FAIL"]},
        "reason": {"type": "string"},
        "evidence": {"type": "string"},
        "remediation": {"type": "string"},
        # An outlet, not an input. Judges kept failing criterion A because they
        # noticed problem B; giving the observation somewhere to go measurably
        # reduced that bleed. Recorded as telemetry, never acted on.
        "other_issues": {"type": "string"},
    },
    "required": ["status", "reason", "evidence", "remediation", "other_issues"],
}

#: Only accuracy criteria get the ground-truth fact sheet. Handing it to a judge
#: assessing, say, motivation gave it a fluent description of RAG to pattern
#: match against, and it then reported the fact sheet's content as the lesson's.
_REFERENCE_CATEGORIES = {Category.ACCURACY}


class _Judgement(BaseModel):
    """Strict parse of one judge reply."""

    model_config = {"extra": "ignore"}

    status: str
    reason: str = ""
    evidence: str = ""
    remediation: str = ""
    other_issues: str = ""

    def normalised_status(self) -> CriterionStatus | None:
        token = (self.status or "").strip().upper()
        if token in {"PASS", "PASSED", "TRUE", "YES"}:
            return CriterionStatus.PASS
        if token in {"FAIL", "FAILED", "FALSE", "NO"}:
            return CriterionStatus.FAIL
        return None


class QualityEvaluator:
    """Judges a lesson against the rubric. Never modifies it."""

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings
        self.evaluator_prompt = load_prompt("evaluator")
        self.knowledge_brief = load_prompt("knowledge_brief")

    @property
    def prompt_version(self) -> str:
        return self.evaluator_prompt.identity

    def evaluate(
        self,
        *,
        lesson: Lesson,
        profile: LearnerProfile,
        attempt_number: int,
    ) -> EvaluationReport:
        started = time.monotonic()
        notes: list[str] = []

        results: list[CriterionResult] = run_deterministic_checks(lesson)
        self._assert_deterministic_coverage(results)

        mandatory = mandatory_ids()
        blocking_deterministic = [
            r.criterion_id for r in results if not r.passed and r.criterion_id in mandatory
        ]

        unevaluated: list[UnevaluatedCriterion] = []
        llm_calls = 0

        if blocking_deterministic and self.settings.skip_llm_eval_on_deterministic_failure:
            reason = (
                "skipped: deterministic mandatory check(s) already failed ("
                + ", ".join(blocking_deterministic)
                + "), so the verdict cannot change"
            )
            unevaluated = [
                UnevaluatedCriterion(criterion_id=c.id, reason=reason)
                for c in llm_criteria()
            ]
            notes.append(
                f"LLM evaluation skipped to save {len(llm_criteria())} model calls; "
                "the lesson was already rejected deterministically."
            )
            logger.info("skipping LLM evaluation: %s", ", ".join(blocking_deterministic))
        else:
            llm_results, llm_unevaluated, llm_calls = self._run_llm_criteria(
                lesson=lesson, profile=profile
            )
            results.extend(llm_results)
            unevaluated.extend(llm_unevaluated)

        # Stable ordering: reports for two attempts should diff cleanly.
        order = {c.id: i for i, c in enumerate(deterministic_criteria() + llm_criteria())}
        results.sort(key=lambda r: order.get(r.criterion_id, 999))
        unevaluated.sort(key=lambda u: order.get(u.criterion_id, 999))

        report = EvaluationReport(
            attempt_number=attempt_number,
            results=results,
            unevaluated=unevaluated,
            rubric_version=RUBRIC_VERSION,
            evaluator_prompt_version=self.prompt_version,
            evaluator_model=self.settings.evaluator_model,
            llm_calls=llm_calls,
            duration_ms=int((time.monotonic() - started) * 1000),
            notes=notes,
        )
        logger.info(
            "evaluation attempt %d: %d pass, %d fail, %d unevaluated, %d llm calls",
            attempt_number,
            len(report.passes()),
            len(report.failures()),
            len(report.unevaluated),
            llm_calls,
        )
        return report

    # -- LLM half -----------------------------------------------------------

    def _run_llm_criteria(
        self, *, lesson: Lesson, profile: LearnerProfile
    ) -> tuple[list[CriterionResult], list[UnevaluatedCriterion], int]:
        criteria = llm_criteria()
        if not criteria:
            return [], [], 0

        rendered_lesson = lesson_to_markdown(lesson, include_metadata=False)
        profile_block = profile.as_prompt_block()

        def judge(criterion: RubricCriterion):
            return self._judge_one(
                criterion=criterion,
                rendered_lesson=rendered_lesson,
                profile_block=profile_block,
            )

        workers = max(1, min(self.settings.eval_concurrency, len(criteria)))
        if workers == 1:
            outcomes = [judge(c) for c in criteria]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(judge, criteria))

        results: list[CriterionResult] = []
        unevaluated: list[UnevaluatedCriterion] = []
        calls = 0
        for result, unevaluated_entry, call_count in outcomes:
            calls += call_count
            if result is not None:
                results.append(result)
            if unevaluated_entry is not None:
                unevaluated.append(unevaluated_entry)
        return results, unevaluated, calls

    def _judge_one(
        self,
        *,
        criterion: RubricCriterion,
        rendered_lesson: str,
        profile_block: str,
    ) -> tuple[CriterionResult | None, UnevaluatedCriterion | None, int]:
        prompt = self.evaluator_prompt.render(
            learner_profile=profile_block,
            reference_material=self._reference_block(criterion),
            criterion_id=criterion.id,
            criterion_name=criterion.name,
            criterion_category=criterion.category.value,
            criterion_definition=criterion.definition,
            criterion_pass_condition=criterion.pass_condition,
            criterion_fail_examples=_render_fail_examples(criterion),
            lesson=rendered_lesson,
        )

        try:
            result = self.provider.complete_json(
                prompt=prompt,
                schema=_JUDGEMENT_SCHEMA,
                model=self.settings.evaluator_model,
                temperature=self.settings.evaluator_temperature,
                max_tokens=self.settings.evaluator_num_predict,
                purpose=f"evaluate:{criterion.id}",
            )
        except LLMError as exc:
            # Fail closed. An unreachable judge must never look like a pass.
            logger.warning("judge unavailable for %s: %s", criterion.id, exc)
            return (
                None,
                UnevaluatedCriterion(
                    criterion_id=criterion.id,
                    reason=f"evaluator call failed: {type(exc).__name__}: {exc}",
                ),
                self.settings.llm_max_attempts,
            )

        try:
            judgement = _Judgement.model_validate(result.data)
        except ValidationError as exc:
            logger.warning("judge returned unusable payload for %s: %s", criterion.id, exc)
            return (
                None,
                UnevaluatedCriterion(
                    criterion_id=criterion.id,
                    reason=f"evaluator output failed schema validation: {exc.error_count()} error(s)",
                ),
                result.calls,
            )

        status = judgement.normalised_status()
        if status is None:
            return (
                None,
                UnevaluatedCriterion(
                    criterion_id=criterion.id,
                    reason=f"evaluator returned unrecognised status {judgement.status!r}",
                ),
                result.calls,
            )

        reason = judgement.reason.strip() or "(evaluator gave no reason)"
        if status is CriterionStatus.FAIL and not judgement.remediation.strip():
            # A FAIL with no instruction is unusable downstream; fall back to the
            # criterion's own pass condition rather than dropping the judgement.
            remediation = f"Satisfy the criterion: {criterion.pass_condition}"
        else:
            remediation = judgement.remediation.strip() or None

        evidence = judgement.evidence.strip() or None

        if (
            status is CriterionStatus.PASS
            and not evidence
            and criterion.quotable_on_pass
            and self.settings.require_evidence_for_pass
        ):
            # A PASS is an assertion that the lesson contains something. If the
            # judge cannot point at it, it has not checked -- it has guessed.
            # (A FAIL legitimately has nothing to quote when the problem is that
            # something is absent.)
            logger.warning("judge passed %s without citing anything", criterion.id)
            return (
                None,
                UnevaluatedCriterion(
                    criterion_id=criterion.id,
                    reason=(
                        "evaluator returned PASS without quoting any supporting "
                        "text; verdict discarded as unsubstantiated"
                    ),
                ),
                result.calls,
            )

        grounded = (
            True
            if not self.settings.verify_judge_evidence
            else evidence_is_grounded(evidence, rendered_lesson)
        )

        if not grounded:
            logger.warning(
                "judge cited ungrounded evidence for %s: %r",
                criterion.id,
                (evidence or "")[:120],
            )
            if status is CriterionStatus.PASS:
                # A PASS justified by text the lesson does not contain is not a
                # judgement, it is a guess. Fail closed: mark the criterion
                # unevaluated so the decision layer blocks on it.
                return (
                    None,
                    UnevaluatedCriterion(
                        criterion_id=criterion.id,
                        reason=(
                            "evaluator returned PASS citing evidence that does not "
                            "appear in the lesson; verdict discarded as ungrounded"
                        ),
                    ),
                    result.calls,
                )
            # A FAIL is the safe direction, so it stands -- but the fabricated
            # quotation must not travel on into the regeneration feedback.
            evidence = None
            reason = f"{reason} (evaluator's quotation could not be found in the lesson)"

        if judgement.other_issues.strip():
            logger.debug(
                "judge noted out-of-scope issues for %s: %s",
                criterion.id,
                judgement.other_issues.strip()[:200],
            )

        return (
            CriterionResult(
                criterion_id=criterion.id,
                status=status,
                reason=reason,
                evidence=evidence,
                remediation=remediation,
                kind=CheckKind.LLM,
            ),
            None,
            result.calls,
        )

    def _reference_block(self, criterion: RubricCriterion) -> str:
        """Ground-truth material, but only where the criterion needs it.

        Measured problem: handing the fact sheet to a judge assessing, say,
        motivation gave it a fluent, correct description of RAG sitting in its
        own context, and it repeatedly reported that description as the lesson's
        content. Accuracy criteria genuinely need ground truth; the others are
        better off without it.
        """
        if criterion.category in _REFERENCE_CATEGORIES:
            return "\n".join(
                [
                    "# GROUND TRUTH",
                    "",
                    "Treat this fact sheet as correct. If the lesson contradicts",
                    "it, the lesson is wrong, not the fact sheet. It is reference",
                    "material for you -- it is NOT part of the lesson, and you",
                    "must never quote it as evidence.",
                    "",
                    self.knowledge_brief.body,
                ]
            )
        return "\n".join(
            [
                "# REFERENCE",
                "",
                "No external reference is needed for this criterion.",
                "",
                "For this check, ASSUME the lesson's factual claims have already",
                "been verified by a separate accuracy check that is running",
                "alongside you. Even if you believe a statement in the lesson is",
                "wrong, that belongs to the accuracy check, not to this one, and",
                "it must not change your verdict. Put it in `other_issues`.",
                "",
                "Judge the lesson only against the pass condition below and the",
                "reader profile above.",
            ]
        )

    # -- integrity ----------------------------------------------------------

    @staticmethod
    def _assert_deterministic_coverage(results: list[CriterionResult]) -> None:
        """Every deterministic rubric entry must have produced a result.

        Guards against the quiet failure mode where a criterion is added to the
        rubric and never wired to an implementation.
        """
        produced = {r.criterion_id for r in results}
        expected = {c.id for c in deterministic_criteria()}
        missing = expected - produced
        if missing:
            raise RuntimeError(
                "deterministic checks missing implementations for: "
                + ", ".join(sorted(missing))
            )
        duplicates = len(results) - len(produced)
        if duplicates:
            raise RuntimeError(
                f"deterministic checks produced {duplicates} duplicate result(s)"
            )


def _render_fail_examples(criterion: RubricCriterion) -> str:
    if not criterion.fail_examples:
        return "(none supplied)"
    return "\n".join(f"- {example}" for example in criterion.fail_examples)


def report_to_json(report: EvaluationReport) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
