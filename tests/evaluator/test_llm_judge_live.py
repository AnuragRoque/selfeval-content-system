"""The LLM judge against a real model. Deselected by default.

    pytest -m live

Why these are marked `live` and not part of the normal suite:

* they need a running Ollama daemon and a pulled model, which no reviewer should
  have to arrange to run `pytest`;
* they take minutes, not milliseconds;
* the thing under test is nondeterministic, so a tight assertion here would be a
  flaky test rather than a quality gate.

What they *are* good for: catching a judge that has become grossly broken -- a
model change, a prompt edit that confuses it, an output schema it cannot follow.
The thresholds are deliberately loose for that reason. For the actual
measurement, run `scripts/judge_benchmark.py`, which reports every disagreement
with the judge's own stated reason.
"""

from __future__ import annotations

import pytest

from app.agents.evaluator import QualityEvaluator
from app.config import load_settings
from app.demo.fault_injection import build_faulty_lesson
from app.demo.fixtures import clone_good_lesson
from app.evaluation.rubric import CRITERIA_BY_ID
from app.llm.ollama import OllamaProvider
from app.models.learner import INDIAN_12TH_BEGINNER
from app.rendering.markdown import lesson_to_markdown

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_settings():
    return load_settings(eval_concurrency=3)


@pytest.fixture(scope="module")
def live_provider(live_settings):
    provider = OllamaProvider(
        base_url=live_settings.ollama_base_url,
        seed=live_settings.seed,
        num_ctx=live_settings.num_ctx,
        timeout_seconds=live_settings.request_timeout_seconds,
        max_attempts=live_settings.llm_max_attempts,
        backoff_seconds=0.5,
    )
    healthy, detail = provider.health_check()
    if not healthy:
        pytest.skip(f"Ollama unreachable: {detail}")
    if live_settings.evaluator_model not in provider.available_models():
        pytest.skip(f"model {live_settings.evaluator_model} not pulled")
    return provider


def judge(provider, settings, lesson, criterion_id):
    evaluator = QualityEvaluator(provider, settings)
    result, unevaluated, _calls = evaluator._judge_one(
        criterion=CRITERIA_BY_ID[criterion_id],
        rendered_lesson=lesson_to_markdown(lesson, include_metadata=False),
        profile_block=INDIAN_12TH_BEGINNER.as_prompt_block(),
    )
    return result, unevaluated


def test_judge_produces_a_usable_verdict(live_provider, live_settings):
    """The schema contract holds against a real model.

    This is the test that actually earns its place: if the judge stops returning
    parseable, grounded judgements, every mandatory criterion becomes
    UNEVALUATED and the system can no longer ship anything. That is a silent,
    total failure, and this catches it.
    """
    result, unevaluated = judge(
        live_provider, live_settings, clone_good_lesson(), "factual_accuracy"
    )
    assert unevaluated is None, f"judge output was unusable: {unevaluated}"
    assert result is not None
    assert result.status.value in {"PASS", "FAIL"}
    assert len(result.reason.split()) >= 4, "a one-word reason is not actionable"


def test_judge_catches_the_headline_factual_error(live_provider, live_settings):
    """The fault the demo is built around must be caught semantically too.

    `no_forbidden_claims` already catches it deterministically, so this is
    defence in depth: it checks the judge has not gone blind to the single error
    this system exists to prevent.
    """
    lesson = build_faulty_lesson("factual_rag_retraining")
    result, unevaluated = judge(
        live_provider, live_settings, lesson, "factual_accuracy"
    )
    assert unevaluated is None
    assert result is not None
    assert result.status.value == "FAIL", (
        f"judge missed the retraining claim; it said: {result.reason}"
    )
    assert result.remediation


def test_judge_does_not_reject_the_reference_lesson_wholesale(
    live_provider, live_settings
):
    """A judge that fails everything is as useless as one that passes everything.

    Loose on purpose: two false alarms out of five is tolerated, because the
    point is to catch gross breakage, not to pin a nondeterministic model to an
    exact score. The real number lives in docs/evaluation.md.
    """
    lesson = clone_good_lesson()
    criteria = [
        "factual_accuracy",
        "retrieval_explained",
        "generation_explained",
        "motivation_clear",
        "example_quality",
    ]
    verdicts = {}
    for criterion_id in criteria:
        result, unevaluated = judge(live_provider, live_settings, lesson, criterion_id)
        verdicts[criterion_id] = (
            result.status.value if result is not None else "UNEVALUATED"
        )

    passes = sum(1 for v in verdicts.values() if v == "PASS")
    assert passes >= 3, f"judge rejected a known-good lesson wholesale: {verdicts}"


def test_judge_evidence_is_grounded_in_the_lesson(live_provider, live_settings):
    """Fabricated evidence is a measured failure mode, not a hypothetical one.

    The evaluator discards an ungrounded PASS, so this asserts on the observable
    consequence: the verdict must either be usable, or explicitly marked
    unevaluated for the grounding reason. What it must never be is a PASS
    carrying a quotation the lesson does not contain.
    """
    lesson = clone_good_lesson()
    rendered = lesson_to_markdown(lesson, include_metadata=False)
    result, unevaluated = judge(
        live_provider, live_settings, lesson, "retrieval_explained"
    )

    if result is not None and result.evidence:
        from app.evaluation.evidence import evidence_is_grounded

        assert evidence_is_grounded(result.evidence, rendered), (
            f"judge quoted text absent from the lesson: {result.evidence!r}"
        )
    elif unevaluated is not None:
        assert "ungrounded" in unevaluated.reason or "unsubstantiated" in unevaluated.reason
