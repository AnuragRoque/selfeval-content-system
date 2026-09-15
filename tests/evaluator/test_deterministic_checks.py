"""The evaluator's own test suite: known-good and known-bad content.

This is the file that makes the quality gate auditable rather than magical.
Every deterministic check is exercised against content built to pass it and
content built to fail it, so the check has a measured behaviour rather than an
assumed one.

The most important test here is the first one. A checker that rejects correct
content is worse than no checker at all, and the forbidden-claim regex did
exactly that during development: it read "RAG never retrains the model" -- the
correct statement a good lesson makes -- as the error it was written to catch.
"""

from __future__ import annotations

import pytest

from app.demo.fault_injection import FAULTS, FaultKind, build_faulty_lesson
from app.demo.fixtures import clone_good_lesson
from app.demo.offline import build_weak_lesson
from app.evaluation.deterministic_checks import (
    DETERMINISTIC_CHECKS,
    check_covers_core_concepts,
    check_has_recap,
    check_has_worked_example,
    check_jargon_has_glossary,
    check_no_forbidden_claims,
    check_sentence_length,
    check_states_limitations,
    check_structure_complete,
    run_deterministic_checks,
)
from app.evaluation.rubric import Severity, deterministic_criteria
from app.models.lesson import GlossaryEntry, LessonSection

# ---------------------------------------------------------------------------
# No false positives on correct content
# ---------------------------------------------------------------------------


def test_reference_lesson_passes_every_mandatory_deterministic_check(good_lesson):
    """The regression test for the bug described in this module's docstring."""
    mandatory = {
        criterion.id
        for criterion in deterministic_criteria()
        if criterion.severity is Severity.MANDATORY
    }
    failures = [
        (result.criterion_id, result.reason)
        for result in run_deterministic_checks(good_lesson)
        if not result.passed and result.criterion_id in mandatory
    ]
    assert failures == [], f"reference lesson rejected by its own rubric: {failures}"


def test_weak_lesson_passes_deterministic_gate():
    """Structure alone is not quality.

    The weak lesson is complete and well-formed but teaches badly. It must get
    through the cheap gate, because catching it is the LLM judge's job -- that
    split is the entire argument for hybrid evaluation.
    """
    failures = [
        r.criterion_id
        for r in run_deterministic_checks(build_weak_lesson())
        if not r.passed
    ]
    assert failures == []


@pytest.mark.parametrize(
    "sentence",
    [
        "RAG never retrains the model.",
        "RAG does not retrain the model.",
        "RAG does not change the model in any way.",
        "It is not true that RAG fine-tunes the model.",
        "Unlike fine-tuning, RAG does not update the weights.",
        "RAG cannot retrain the model on your documents.",
    ],
)
def test_negated_claims_are_not_flagged(good_lesson, sentence):
    good_lesson.sections[0].body = sentence + " " + good_lesson.sections[0].body
    assert check_no_forbidden_claims(good_lesson).passed


def test_correct_acronym_expansion_is_not_flagged(good_lesson):
    good_lesson.sections[0].body = (
        "RAG stands for Retrieval-Augmented Generation. " + good_lesson.sections[0].body
    )
    assert check_no_forbidden_claims(good_lesson).passed


# ---------------------------------------------------------------------------
# True positives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence,expected_claim",
    [
        ("RAG retrains the language model every time you ask.", "rag_retrains_model"),
        ("RAG fine-tunes the model on your documents.", "rag_retrains_model"),
        ("RAG updates the model weights with your files.", "rag_retrains_model"),
        ("RAG stands for Rapid Application Generator.", "wrong_acronym"),
        ("RAG means Really Awesome Generation.", "wrong_acronym"),
        (
            "The model permanently remembers your documents from now on.",
            "model_permanently_learns",
        ),
        ("With RAG the answer is never wrong.", "rag_eliminates_hallucination"),
        ("Embeddings store the original words of each chunk.", "embeddings_store_words"),
    ],
)
def test_false_claims_are_flagged(good_lesson, sentence, expected_claim):
    good_lesson.sections[0].body = sentence + " " + good_lesson.sections[0].body
    result = check_no_forbidden_claims(good_lesson)
    assert not result.passed
    assert expected_claim in result.reason
    assert result.evidence, "a FAIL must quote the offending text"
    assert result.remediation, "a FAIL must say what to change"


def test_structure_rejects_thin_sections(good_lesson):
    good_lesson.sections = [
        LessonSection(heading=f"Section {i}", body="Too short.") for i in range(6)
    ]
    result = check_structure_complete(good_lesson)
    assert not result.passed
    assert "under" in result.reason


def test_structure_rejects_too_few_sections(good_lesson):
    good_lesson.sections = good_lesson.sections[:2]
    assert not check_structure_complete(good_lesson).passed


def test_worked_example_rejects_placeholder(good_lesson):
    good_lesson.worked_example.scenario = "A company uses RAG."
    good_lesson.worked_example.steps = ["It works."]
    good_lesson.worked_example.outcome = "Good."
    result = check_has_worked_example(good_lesson)
    assert not result.passed
    assert "steps" in result.reason


def test_worked_example_accepts_real_example(good_lesson):
    assert check_has_worked_example(good_lesson).passed


def test_limitations_require_substance(good_lesson):
    good_lesson.limitations = ["It has limits.", "Sometimes bad."]
    assert not check_states_limitations(good_lesson).passed


def test_recap_requires_three_takeaways(good_lesson):
    good_lesson.key_takeaways = ["RAG is good.", "Use it."]
    assert not check_has_recap(good_lesson).passed


def test_missing_core_concept_is_detected(good_lesson):
    """Removing embeddings everywhere must be noticed."""
    for section in good_lesson.sections:
        section.body = section.body.replace("embedding", "thing").replace(
            "list of numbers", "label"
        )
    good_lesson.glossary = [
        entry for entry in good_lesson.glossary if entry.term != "embedding"
    ]
    good_lesson.worked_example.steps = [
        step.replace("list of numbers", "label")
        for step in good_lesson.worked_example.steps
    ]
    for entry in good_lesson.glossary:
        entry.plain_meaning = entry.plain_meaning.replace("lists of numbers", "labels")
    result = check_covers_core_concepts(good_lesson)
    assert not result.passed
    assert "embeddings" in result.reason


def test_jargon_in_heading_is_not_a_hiding_place(good_lesson):
    """Headings are searched too. Jargon in a heading is still jargon."""
    good_lesson.sections[0].heading = "Understanding the vector database"
    result = check_jargon_has_glossary(good_lesson)
    assert not result.passed
    assert "vector database" in result.reason


def test_glossary_defined_with_more_jargon_fails(good_lesson):
    good_lesson.glossary = [
        entry for entry in good_lesson.glossary if entry.term != "embedding"
    ] + [
        GlossaryEntry(
            term="embedding",
            plain_meaning="A dense vector representation in a latent semantic space.",
        )
    ]
    result = check_jargon_has_glossary(good_lesson)
    assert not result.passed
    assert "unexplained term" in result.reason


def test_long_sentences_are_rejected(good_lesson):
    run_on = " ".join(["word"] * 60) + "."
    for section in good_lesson.sections:
        section.body = run_on
    result = check_sentence_length(good_lesson)
    assert not result.passed
    assert "mean sentence length" in result.reason


def test_short_sentences_pass(good_lesson):
    assert check_sentence_length(good_lesson).passed


# ---------------------------------------------------------------------------
# Injected faults must actually be caught
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fault_name",
    sorted(name for name, f in FAULTS.items() if f.kind is FaultKind.CONTENT),
)
def test_injected_content_faults_are_detected(fault_name):
    """Each fault declares what must catch it. Verify the claim."""
    fault = FAULTS[fault_name]
    lesson = build_faulty_lesson(fault_name)
    failed = {r.criterion_id for r in run_deterministic_checks(lesson) if not r.passed}
    missing = set(fault.expected_deterministic_failures) - failed
    assert not missing, (
        f"fault {fault_name!r} was NOT caught by {sorted(missing)}; "
        f"actual failures: {sorted(failed)}"
    )


def test_fault_injection_is_deterministic():
    """Same fault, same bytes, every time. A demo cannot depend on luck."""
    first = build_faulty_lesson("factual_rag_retraining")
    second = build_faulty_lesson("factual_rag_retraining")
    assert first.content_hash() == second.content_hash()
    assert first.content_hash() != clone_good_lesson().content_hash()


def test_fault_injection_does_not_mutate_the_shared_fixture():
    before = clone_good_lesson().content_hash()
    build_faulty_lesson("factual_rag_retraining")
    build_faulty_lesson("missing_retrieval")
    assert clone_good_lesson().content_hash() == before


# ---------------------------------------------------------------------------
# Rubric / implementation coupling
# ---------------------------------------------------------------------------


def test_every_deterministic_criterion_has_an_implementation():
    """A rubric entry with no code behind it would silently never be checked."""
    declared = {criterion.id for criterion in deterministic_criteria()}
    implemented = set(DETERMINISTIC_CHECKS)
    assert declared == implemented, (
        f"declared but not implemented: {sorted(declared - implemented)}; "
        f"implemented but not declared: {sorted(implemented - declared)}"
    )


def test_every_check_returns_its_own_criterion_id(good_lesson):
    for criterion_id, check in DETERMINISTIC_CHECKS.items():
        assert check(good_lesson).criterion_id == criterion_id
