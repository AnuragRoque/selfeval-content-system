"""End-to-end workflow behaviour, driven entirely by scripted LLM output.

Covers the four shapes the brief names -- pass first time, fail then pass,
fail-fail-pass, fail everything -- plus the invariants that make those shapes
trustworthy: the loop terminates, the counter is bounded, failed attempts are
persisted before any retry, and feedback actually reaches the next prompt.
"""

from __future__ import annotations

from app.graph import run_workflow
from app.models.learner import INDIAN_12TH_BEGINNER
from app.models.workflow import RunStatus
from tests.conftest import scripted_provider


def _variant(lesson, index: int):
    """A distinct-but-equivalent lesson, so content hashes differ."""
    clone = lesson.model_copy(deep=True)
    clone.sections[0].body = f"Variant {index}. " + clone.sections[0].body
    return clone


def run(deps, *, fault=None, topic="Introduction to RAG"):
    return run_workflow(topic=topic, profile=INDIAN_12TH_BEGINNER, deps=deps, fault=fault)


# ---------------------------------------------------------------------------
# The four canonical shapes
# ---------------------------------------------------------------------------


def test_pass_on_first_attempt(make_deps, good_lesson):
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run_record, _ = run(make_deps(provider))

    assert run_record.status is RunStatus.SHIPPED
    assert len(run_record.attempts) == 1
    assert run_record.attempts[0].decision.passed
    assert provider.call_count("generate") == 1


def test_fail_then_pass(make_deps, good_lesson):
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"factual_accuracy": "FAIL"}, {}],
    )
    run_record, _ = run(make_deps(provider))

    assert run_record.status is RunStatus.SHIPPED
    assert len(run_record.attempts) == 2
    assert not run_record.attempts[0].decision.passed
    assert run_record.attempts[1].decision.passed
    assert run_record.attempts[1].decision.newly_fixed == ["factual_accuracy"]


def test_fail_fail_pass_uses_the_whole_budget(make_deps, good_lesson):
    provider = scripted_provider(
        lessons=[good_lesson] * 3,
        verdicts=[
            {"factual_accuracy": "FAIL"},
            {"example_quality": "FAIL"},
            {},
        ],
    )
    run_record, _ = run(make_deps(provider))

    assert run_record.status is RunStatus.SHIPPED
    assert len(run_record.attempts) == 3
    assert [a.decision.passed for a in run_record.attempts] == [False, False, True]


def test_all_attempts_fail_terminates_with_explicit_rejection(make_deps, good_lesson):
    # Distinct content each time, so this exercises budget exhaustion rather
    # than the separate stagnation guard.
    provider = scripted_provider(
        lessons=[_variant(good_lesson, i) for i in range(5)],
        verdicts=[{"factual_accuracy": "FAIL"}] * 5,
    )
    run_record, _ = run(make_deps(provider))

    assert run_record.status is RunStatus.REJECTED_MAX_RETRIES
    assert "budget exhausted" in run_record.termination_reason
    # attempt 1 + 2 retries = 3 lesson versions, never more.
    assert len(run_record.attempts) == 3
    assert all(not a.decision.passed for a in run_record.attempts)


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def test_retry_count_never_exceeds_max_retries(make_deps, settings, good_lesson):
    settings.max_retries = 1
    provider = scripted_provider(
        lessons=[good_lesson] * 5, verdicts=[{"factual_accuracy": "FAIL"}] * 5
    )
    run_record, _ = run(make_deps(provider))
    assert len(run_record.attempts) == settings.max_retries + 1


def test_zero_retries_means_one_attempt(make_deps, settings, good_lesson):
    settings.max_retries = 0
    provider = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"factual_accuracy": "FAIL"}] * 3
    )
    run_record, _ = run(make_deps(provider))
    assert len(run_record.attempts) == 1
    assert run_record.status is RunStatus.REJECTED_MAX_RETRIES


def test_terminal_status_is_always_set(make_deps, good_lesson):
    provider = scripted_provider(lessons=[good_lesson] * 3, verdicts=[{}])
    run_record, _ = run(make_deps(provider))
    assert run_record.status.is_terminal
    assert run_record.termination_reason
    assert run_record.finished_at


def test_failed_attempt_is_persisted_before_the_retry(make_deps, repository, good_lesson):
    """Invariant #4. If the process died mid-retry, the rejection survives."""
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"factual_accuracy": "FAIL"}, {}],
    )
    run_record, _ = run(make_deps(provider))

    stored = repository.load_run(run_record.run_id)
    assert stored is not None
    assert len(stored["attempts"]) == 2
    failing = [
        row
        for row in stored["criterion_results"]
        if row["attempt_number"] == 1 and row["status"] == "FAIL"
    ]
    assert [row["criterion_id"] for row in failing] == ["factual_accuracy"]


def test_rejected_run_is_never_marked_shipped(make_deps, good_lesson):
    """Invariant #9. Generation code cannot promote its own output."""
    provider = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"factual_accuracy": "FAIL"}] * 3
    )
    run_record, _ = run(make_deps(provider))
    assert not run_record.status.shipped
    assert all(not a.decision.passed for a in run_record.attempts)


# ---------------------------------------------------------------------------
# Feedback really drives regeneration
# ---------------------------------------------------------------------------


def test_regeneration_prompt_contains_the_failure_and_the_previous_lesson(
    make_deps, good_lesson
):
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"example_quality": "FAIL"}, {}],
    )
    run(make_deps(provider))

    prompts = provider.prompts_for("regenerate")
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "MUST FIX" in prompt
    assert "The example is concrete and correct" in prompt
    assert "PRESERVE" in prompt
    assert "YOUR PREVIOUS LESSON" in prompt
    assert good_lesson.title in prompt


def test_first_prompt_has_no_feedback_section(make_deps, good_lesson):
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run(make_deps(provider))
    assert "MUST FIX" not in provider.prompts_for("generate")[0]


def test_regression_warning_reaches_the_next_prompt(make_deps, good_lesson):
    """Attempt 2 fixes one criterion and breaks another; attempt 3 is warned."""
    provider = scripted_provider(
        lessons=[good_lesson] * 3,
        verdicts=[
            {"jargon_explained_before_use": "FAIL"},
            {"factual_accuracy": "FAIL"},
            {},
        ],
    )
    run_record, _ = run(make_deps(provider))

    second = run_record.attempts[1].decision
    assert second.newly_fixed == ["jargon_explained_before_use"]
    assert [r.criterion_id for r in second.regressions] == ["factual_accuracy"]

    third_prompt = provider.prompts_for("regenerate")[1]
    assert "REGRESSION RISKS" in third_prompt
    assert "Factually correct about RAG" in third_prompt


# ---------------------------------------------------------------------------
# Cost behaviour
# ---------------------------------------------------------------------------


def test_deterministic_failure_skips_the_judge(make_deps, settings):
    """A structurally broken lesson must cost zero judge calls."""
    from app.demo.fault_injection import build_faulty_lesson

    broken = build_faulty_lesson("missing_example")
    provider = scripted_provider(lessons=[broken] * 3, verdicts=[{}] * 3)
    run_record, _ = run(make_deps(provider))

    assert provider.call_count("evaluate") == 0
    first = run_record.attempts[0]
    assert first.report.llm_calls == 0
    assert "has_worked_example" in first.decision.mandatory_failures
    assert first.report.notes and "skipped" in first.report.notes[0]


def test_disabling_the_skip_evaluates_everything(make_deps, settings):
    from app.demo.fault_injection import build_faulty_lesson

    settings.skip_llm_eval_on_deterministic_failure = False
    broken = build_faulty_lesson("missing_example")
    provider = scripted_provider(lessons=[broken] * 3, verdicts=[{}] * 3)
    run(make_deps(provider))
    assert provider.call_count("evaluate") > 0


def test_llm_call_count_is_recorded(make_deps, good_lesson, llm_criterion_ids):
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run_record, _ = run(make_deps(provider))
    # one generation + one judge call per LLM criterion
    assert run_record.total_llm_calls == 1 + len(llm_criterion_ids)


# ---------------------------------------------------------------------------
# Versioning / reproducibility
# ---------------------------------------------------------------------------


def test_run_record_captures_every_version(make_deps, good_lesson):
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run_record, _ = run(make_deps(provider))

    assert run_record.app_version
    assert run_record.rubric_version
    assert run_record.generator_prompt_version
    assert run_record.evaluator_prompt_version
    assert run_record.regeneration_prompt_version
    assert run_record.knowledge_brief_version
    assert run_record.model_settings["seed"] is not None


def test_generator_and_evaluator_are_different_models(make_deps, settings, good_lesson):
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run(make_deps(provider))

    generator_models = {
        model for purpose, model, _ in provider.calls if purpose.startswith("generate")
    }
    judge_models = {
        model for purpose, model, _ in provider.calls if purpose.startswith("evaluate")
    }
    assert generator_models == {settings.generator_model}
    assert judge_models == {settings.evaluator_model}
    assert generator_models != judge_models


def test_evaluator_never_sees_the_generator_prompt_or_retry_state(make_deps, good_lesson):
    """Independence is structural. Check it rather than asserting it in prose."""
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"factual_accuracy": "FAIL"}, {}],
    )
    run(make_deps(provider))

    for prompt in provider.prompts_for("evaluate"):
        assert "MUST FIX" not in prompt
        assert "PRESERVE" not in prompt
        assert "REVISION TASK" not in prompt
        assert "REGRESSION RISKS" not in prompt
        assert "HISTORICAL QUALITY GUIDANCE" not in prompt
        assert "YOUR PREVIOUS LESSON" not in prompt
        # No attempt or retry counter: the judge must not know whether it is
        # looking at a first draft or a last chance.
        assert "attempt 1" not in prompt.lower()
        assert "attempt 2" not in prompt.lower()
        assert "retry 1" not in prompt.lower()
