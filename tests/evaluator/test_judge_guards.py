"""Guards placed around the LLM judge.

The judge is the least trustworthy component in the system, so it is wrapped in
deterministic checks the same way the lesson is. Everything here was added in
response to a behaviour observed on the golden set, not in anticipation of one.
"""

from __future__ import annotations

import pytest

from app.agents.evaluator import QualityEvaluator
from app.evaluation.evidence import evidence_is_grounded
from app.evaluation.rubric import CRITERIA_BY_ID, llm_criteria
from app.llm.mock import MockProvider
from app.models.evaluation import Category
from app.models.learner import INDIAN_12TH_BEGINNER
from app.rendering.markdown import lesson_to_markdown

# ---------------------------------------------------------------------------
# Evidence grounding
# ---------------------------------------------------------------------------


def test_verbatim_quotation_is_grounded(good_lesson):
    text = lesson_to_markdown(good_lesson, include_metadata=False)
    assert evidence_is_grounded("RAG stands for Retrieval-Augmented Generation.", text)


def test_requoted_with_different_whitespace_is_grounded(good_lesson):
    text = lesson_to_markdown(good_lesson, include_metadata=False)
    assert evidence_is_grounded("rag   stands for\nretrieval-augmented generation", text)


def test_partial_quotation_is_grounded(good_lesson):
    """Models trim quotations. A real span inside the lesson still counts."""
    text = lesson_to_markdown(good_lesson, include_metadata=False)
    assert evidence_is_grounded(
        "the model's inside settings stay exactly the same, more or less", text
    )


def test_invented_quotation_is_not_grounded(good_lesson):
    text = lesson_to_markdown(good_lesson, include_metadata=False)
    assert not evidence_is_grounded(
        "The lesson clearly explains that transformers use attention heads.", text
    )


@pytest.mark.parametrize("evidence", ["", None, "too short"])
def test_unverifiable_evidence_is_not_treated_as_fabrication(evidence, good_lesson):
    text = lesson_to_markdown(good_lesson, include_metadata=False)
    assert evidence_is_grounded(evidence, text)


# ---------------------------------------------------------------------------
# What the evaluator does with an ungrounded verdict
# ---------------------------------------------------------------------------


def _provider(status: str, evidence: str) -> MockProvider:
    return MockProvider(
        fallback=lambda purpose, ctx: {
            "status": status,
            "reason": "because I say so",
            "evidence": evidence,
            "remediation": "do better" if status == "FAIL" else "",
            "other_issues": "",
        }
    )


def test_pass_with_invented_evidence_is_discarded(settings, good_lesson):
    """The important one. A hallucinated PASS must not ship content."""
    provider = _provider("PASS", "The lesson explains gradient descent in detail here.")
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )

    llm_ids = {criterion.id for criterion in llm_criteria()}
    unevaluated = {u.criterion_id for u in report.unevaluated}
    assert llm_ids <= unevaluated
    assert all("ungrounded" in u.reason for u in report.unevaluated)
    assert not any(r.criterion_id in llm_ids for r in report.passes())


def test_fail_with_invented_evidence_stands_but_loses_the_quote(settings, good_lesson):
    """FAIL is the safe direction, so it survives -- the fabrication does not.

    Letting an invented quotation through would put text in the regeneration
    feedback that the generator cannot find in its own previous lesson.
    """
    provider = _provider("FAIL", "The lesson says transformers use attention heads.")
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )

    llm_failures = [r for r in report.failures() if r.kind.value == "LLM"]
    assert llm_failures
    assert all(r.evidence is None for r in llm_failures)
    assert all("could not be found" in r.reason for r in llm_failures)


def test_pass_with_real_evidence_is_kept(settings, good_lesson):
    quote = good_lesson.key_takeaways[0]
    provider = _provider("PASS", quote)
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    llm_ids = {criterion.id for criterion in llm_criteria()}
    assert {r.criterion_id for r in report.passes()} >= llm_ids


def test_verification_can_be_disabled(settings, good_lesson):
    settings.verify_judge_evidence = False
    provider = _provider("PASS", "Entirely invented supporting quotation goes here.")
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    assert not report.unevaluated


# ---------------------------------------------------------------------------
# Prompt scoping
# ---------------------------------------------------------------------------


def test_fact_sheet_only_reaches_accuracy_criteria(settings, good_lesson):
    evaluator = QualityEvaluator(MockProvider(), settings)
    for criterion in llm_criteria():
        block = evaluator._reference_block(criterion)
        if criterion.category is Category.ACCURACY:
            assert "GROUND TRUTH" in block
            assert "Retrieval-Augmented Generation" in block
        else:
            assert "GROUND TRUTH" not in block
            assert "pipeline, in order" not in block


def test_judge_prompt_names_only_its_own_criterion(settings, good_lesson):
    """Criterion bleed starts with a prompt that mentions other criteria."""
    provider = MockProvider(
        fallback=lambda purpose, ctx: {
            "status": "PASS",
            "reason": "ok",
            "evidence": "",
            "remediation": "",
            "other_issues": "",
        }
    )
    QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )

    for purpose, _model, prompt in provider.calls:
        criterion_id = purpose.split(":", 1)[1]
        others = {c.id for c in llm_criteria()} - {criterion_id}
        assert criterion_id in prompt
        assert not (others & set(prompt.split())), "another criterion id leaked in"
        assert CRITERIA_BY_ID[criterion_id].name in prompt


def test_other_issues_field_never_becomes_a_verdict(settings, good_lesson):
    """The outlet must stay an outlet."""
    provider = MockProvider(
        fallback=lambda purpose, ctx: {
            "status": "PASS",
            "reason": "meets this criterion",
            "evidence": "",
            "remediation": "",
            "other_issues": "The lesson is also riddled with factual errors!!",
        }
    )
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    assert all(r.passed for r in report.results if r.kind.value == "LLM")


# ---------------------------------------------------------------------------
# Presence claims vs absence claims
# ---------------------------------------------------------------------------


def _silent_pass_provider() -> MockProvider:
    """A judge that passes everything and quotes nothing."""
    return MockProvider(
        fallback=lambda purpose, ctx: {
            "status": "PASS",
            "reason": "nothing wrong here",
            "evidence": "",
            "remediation": "",
            "other_issues": "",
        }
    )


def test_absence_claim_criteria_may_pass_without_a_quotation(settings, good_lesson):
    """Regression test for a guard that made the system unable to ship.

    A PASS on `factual_accuracy` means "no statement is wrong". There is nothing
    to quote. Demanding a quotation marked it UNEVALUATED on every attempt of a
    real run -- and an unevaluated mandatory criterion blocks shipping, so no
    lesson could ever pass. The judge was behaving correctly; the guard was
    wrong.
    """
    report = QualityEvaluator(_silent_pass_provider(), settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    absence_ids = {c.id for c in llm_criteria() if not c.quotable_on_pass}
    passed_ids = {r.criterion_id for r in report.passes()}

    assert absence_ids <= passed_ids, (
        "absence-claim criteria must not need a quotation to pass: "
        f"missing {sorted(absence_ids - passed_ids)}"
    )


def test_presence_claim_criteria_still_need_a_quotation(settings, good_lesson):
    """The guard survives where it makes sense.

    "The lesson explains retrieval" asserts the lesson *contains* something. A
    judge that passes it without quoting has not looked.
    """
    report = QualityEvaluator(_silent_pass_provider(), settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    presence_ids = {c.id for c in llm_criteria() if c.quotable_on_pass}
    unevaluated_ids = {u.criterion_id for u in report.unevaluated}

    assert presence_ids <= unevaluated_ids
    assert all("unsubstantiated" in u.reason for u in report.unevaluated)


def test_every_llm_criterion_declares_its_evidence_expectation():
    """Adding a criterion forces the author to decide which kind it is."""
    for criterion in llm_criteria():
        assert isinstance(criterion.quotable_on_pass, bool), criterion.id


def test_grounding_is_checked_even_for_absence_claims(settings, good_lesson):
    """Not needing a quotation is not licence to invent one."""
    provider = _provider("PASS", "The lesson explains gradient descent in detail here.")
    report = QualityEvaluator(provider, settings).evaluate(
        lesson=good_lesson, profile=INDIAN_12TH_BEGINNER, attempt_number=1
    )
    absence_ids = {c.id for c in llm_criteria() if not c.quotable_on_pass}
    unevaluated_ids = {u.criterion_id for u in report.unevaluated}
    assert absence_ids <= unevaluated_ids
