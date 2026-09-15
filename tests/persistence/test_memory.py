"""Persistence and memory.

The claim under test is the one most take-home submissions get away with
asserting: that memory *does something*. Writing logs nobody reads is not
memory. These tests require history to (a) survive a process boundary, (b)
change the text of a later generator prompt, and (c) fail safe when the store
is broken.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.agents.generator import LessonGenerator
from app.config import Settings
from app.graph import run_workflow
from app.memory.analytics import derive_guidance, failure_patterns
from app.memory.repository import Repository
from app.models.learner import INDIAN_12TH_BEGINNER
from app.models.workflow import RunStatus
from tests.conftest import scripted_provider


def run(deps, topic="Introduction to RAG"):
    return run_workflow(topic=topic, profile=INDIAN_12TH_BEGINNER, deps=deps)


# ---------------------------------------------------------------------------
# Durability
# ---------------------------------------------------------------------------


def test_run_survives_write_close_reopen(make_deps, settings, good_lesson):
    """write -> close -> reopen -> retrieve, through a fresh connection."""
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"factual_accuracy": "FAIL"}, {}],
    )
    run_record, _ = run(make_deps(provider))

    reopened = Repository(settings.resolved_db_path())
    stored = reopened.load_run(run_record.run_id)

    assert stored is not None
    assert stored["run"]["status"] == RunStatus.SHIPPED.value
    assert stored["run"]["rubric_version"] == run_record.rubric_version
    assert len(stored["attempts"]) == 2
    assert stored["attempts"][0]["passed"] == 0
    assert stored["attempts"][1]["passed"] == 1


def test_lesson_versions_are_all_retained(make_deps, settings, good_lesson):
    """Not just the winner. Every version, so the path can be reconstructed."""
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"factual_accuracy": "FAIL"}, {}],
    )
    run_record, _ = run(make_deps(provider))

    stored = Repository(settings.resolved_db_path()).load_run(run_record.run_id)
    assert all(attempt["lesson_json"] for attempt in stored["attempts"])
    assert all(attempt["decision_json"] for attempt in stored["attempts"])


def test_unevaluated_criteria_are_stored_distinctly(make_deps, settings):
    """UNEVALUATED must never be recorded as FAIL: it would skew the statistics."""
    from app.demo.fault_injection import build_faulty_lesson

    broken = build_faulty_lesson("missing_example")
    provider = scripted_provider(lessons=[broken] * 3, verdicts=[{}] * 3)
    run_record, _ = run(make_deps(provider))

    stored = Repository(settings.resolved_db_path()).load_run(run_record.run_id)
    statuses = {row["status"] for row in stored["criterion_results"]}
    assert "UNEVALUATED" in statuses

    patterns = {
        p.criterion_id
        for p in failure_patterns(
            Repository(settings.resolved_db_path()), topic=run_record.topic
        )
    }
    # Skipped LLM criteria must not appear as historical failures.
    assert "factual_accuracy" not in patterns
    assert "has_worked_example" in patterns


def test_schema_initialisation_is_idempotent(settings: Settings):
    repo = Repository(settings.resolved_db_path())
    repo.initialise()
    repo.initialise()
    with sqlite3.connect(settings.resolved_db_path()) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"runs", "attempts", "evaluations", "criterion_results"} <= tables


# ---------------------------------------------------------------------------
# Memory changes future behaviour
# ---------------------------------------------------------------------------


def test_failure_statistics_accumulate_across_separate_runs(
    make_deps, settings, good_lesson
):
    for _ in range(2):
        provider = scripted_provider(
            lessons=[good_lesson] * 3,
            verdicts=[{"jargon_explained_before_use": "FAIL"}] * 3,
        )
        run(make_deps(provider))

    repo = Repository(settings.resolved_db_path())
    patterns = {
        p.criterion_id: p for p in failure_patterns(repo, topic="Introduction to RAG")
    }

    assert "jargon_explained_before_use" in patterns
    pattern = patterns["jargon_explained_before_use"]
    assert pattern.total_failures >= 4
    assert pattern.runs_affected == 2
    assert pattern.same_topic_failures == pattern.total_failures


def test_guidance_requires_repeated_failures(make_deps, settings, good_lesson):
    """One unlucky run must not rewrite the generator prompt."""
    repo = Repository(settings.resolved_db_path())
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"example_quality": "FAIL"}, {}],
    )
    run(make_deps(provider))

    strict = derive_guidance(repo, topic="Introduction to RAG", min_occurrences=5)
    assert strict.is_empty()

    lenient = derive_guidance(repo, topic="Introduction to RAG", min_occurrences=1)
    assert [n.criterion_id for n in lenient.notes] == ["example_quality"]


def test_history_changes_the_next_generator_prompt(make_deps, settings, good_lesson):
    """The load-bearing memory test.

    Run 1 fails a criterion repeatedly. Run 2's generator prompt must differ,
    and must differ *specifically* by mentioning that failure.
    """
    provider_one = scripted_provider(
        lessons=[good_lesson] * 3,
        verdicts=[{"jargon_explained_before_use": "FAIL"}] * 3,
    )
    run(make_deps(provider_one))
    baseline_prompt = provider_one.prompts_for("generate")[0]

    provider_two = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run(make_deps(provider_two))
    informed_prompt = provider_two.prompts_for("generate")[0]

    assert informed_prompt != baseline_prompt
    assert "No recurring failures recorded yet" in baseline_prompt
    assert "Derived from" in informed_prompt
    assert "Introduce each term with" in informed_prompt
    assert "seen 3x" in informed_prompt


def test_guidance_is_recorded_with_provenance(make_deps, settings, good_lesson):
    provider_one = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"motivation_clear": "FAIL"}] * 3
    )
    first_run, _ = run(make_deps(provider_one))

    provider_two = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    second_run, guidance = run(make_deps(provider_two))

    assert guidance is not None and guidance.notes
    note = guidance.notes[0]
    assert note.criterion_id == "motivation_clear"
    assert first_run.run_id in note.source_run_ids
    assert second_run.guidance_note_ids == [note.id]

    stored = Repository(settings.resolved_db_path()).load_run(second_run.run_id)
    assert stored["guidance"], "guidance shown to a run must itself be persisted"
    assert stored["guidance"][0]["criterion_id"] == "motivation_clear"


def test_same_topic_failures_outrank_cross_topic(make_deps, settings, good_lesson):
    provider = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"example_quality": "FAIL"}] * 3
    )
    run(make_deps(provider), topic="Other Topic")

    provider = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"motivation_clear": "FAIL"}] * 3
    )
    run(make_deps(provider), topic="Introduction to RAG")

    repo = Repository(settings.resolved_db_path())
    patterns = failure_patterns(repo, topic="Introduction to RAG")
    assert patterns[0].criterion_id == "motivation_clear"
    assert patterns[0].weight > patterns[1].weight


def test_successful_corrections_are_counted(make_deps, settings, good_lesson):
    """Evidence that feedback for a criterion has historically worked."""
    provider = scripted_provider(
        lessons=[good_lesson, good_lesson],
        verdicts=[{"example_quality": "FAIL"}, {}],
    )
    run(make_deps(provider))

    repo = Repository(settings.resolved_db_path())
    assert repo.correction_counts().get("example_quality") == 1


def test_retired_criteria_never_become_requirements(make_deps, settings, good_lesson):
    """Invariant #10 against stale history: an old rubric cannot gate today."""
    provider = scripted_provider(
        lessons=[good_lesson] * 3, verdicts=[{"motivation_clear": "FAIL"}] * 3
    )
    run(make_deps(provider))

    # Simulate a criterion that existed under an older rubric version.
    with sqlite3.connect(settings.resolved_db_path()) as conn:
        conn.execute(
            """
            UPDATE criterion_results SET criterion_id = 'retired_criterion_v0'
             WHERE criterion_id = 'motivation_clear'
            """
        )

    guidance = derive_guidance(
        Repository(settings.resolved_db_path()),
        topic="Introduction to RAG",
        min_occurrences=1,
    )
    assert all(note.criterion_id != "retired_criterion_v0" for note in guidance.notes)


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_memory_failure_degrades_and_never_fabricates(tmp_path: Path):
    """Invariant #6. A broken store must not look like a clean history."""

    class BrokenRepository(Repository):
        def count_runs(self, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

        def failure_rows(self, **_kwargs):
            raise sqlite3.OperationalError("database is locked")

    guidance = derive_guidance(
        BrokenRepository(tmp_path / "broken.sqlite3"), topic="Introduction to RAG"
    )
    assert guidance.degraded
    assert guidance.is_empty()
    assert "OperationalError" in (guidance.degraded_reason or "")


def test_degraded_memory_is_declared_in_the_prompt(settings: Settings):
    """The generator is told history is unavailable, not given a fake one."""
    from app.models.memory import GuidanceBlock

    generator = LessonGenerator(scripted_provider(), settings)
    prompt = generator.build_prompt(
        topic="Introduction to RAG",
        profile=INDIAN_12TH_BEGINNER,
        guidance=GuidanceBlock(degraded=True, degraded_reason="disk on fire"),
    )
    assert "History could not be read" in prompt
    assert "disk on fire" in prompt


def test_run_completes_with_no_repository(make_deps, good_lesson):
    """Memory is an enhancement, never a dependency."""
    provider = scripted_provider(lessons=[good_lesson], verdicts=[{}])
    run_record, guidance = run(make_deps(provider, use_repository=False))
    assert run_record.status is RunStatus.SHIPPED
    assert guidance is not None and guidance.is_empty()


def test_persist_failure_does_not_kill_the_run(make_deps, good_lesson, monkeypatch):
    deps = make_deps(scripted_provider(lessons=[good_lesson], verdicts=[{}]))

    def explode(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(deps.repository, "save_attempt", explode)
    run_record, _ = run(deps)
    assert run_record.status is RunStatus.SHIPPED
