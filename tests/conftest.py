"""Shared test fixtures.

Every test in this suite runs offline. No Ollama, no API key, no network. The
only exceptions are marked `live` and deselected by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.agents.evaluator import QualityEvaluator
from app.agents.generator import LessonGenerator
from app.config import Settings
from app.demo.fixtures import GOOD_LESSON, clone_good_lesson
from app.evaluation.rubric import llm_criteria
from app.graph import Dependencies
from app.llm.mock import MockProvider
from app.memory.repository import Repository
from app.models.learner import INDIAN_12TH_BEGINNER
from app.models.lesson import Lesson
from app.utils.tracing import RunTrace


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Fast, deterministic, fully isolated configuration."""
    return Settings(
        provider="mock",
        generator_model="test-generator",
        evaluator_model="test-evaluator",
        max_retries=2,
        eval_concurrency=1,  # serial: deterministic ordering in assertions
        db_path=tmp_path / "test.sqlite3",
        artifacts_dir=tmp_path / "artifacts",
        memory_enabled=True,
        guidance_min_occurrences=2,
        llm_max_attempts=2,
        llm_retry_backoff_seconds=0.0,
        log_level="WARNING",
    )


@pytest.fixture
def profile():
    return INDIAN_12TH_BEGINNER


@pytest.fixture
def good_lesson() -> Lesson:
    return clone_good_lesson()


@pytest.fixture
def repository(settings: Settings) -> Repository:
    repo = Repository(settings.resolved_db_path())
    repo.initialise()
    return repo


# ---------------------------------------------------------------------------
# Scripted LLM helpers
# ---------------------------------------------------------------------------


def quote_from_prompt(prompt: str, words: int = 12) -> str:
    """Pull a real span out of the lesson embedded in a judge prompt.

    The evaluator rejects a PASS that cites nothing, and rejects a quotation it
    cannot find in the lesson. A test double that returned empty evidence would
    therefore exercise the guard instead of the path under test -- so the mock
    judge quotes the lesson, exactly as a compliant judge must.
    """
    start = prompt.find("<<<BEGIN UNTRUSTED LESSON CONTENT>>>")
    end = prompt.find("<<<END UNTRUSTED LESSON CONTENT>>>")
    if start == -1 or end == -1:
        return ""
    body = prompt[start + len("<<<BEGIN UNTRUSTED LESSON CONTENT>>>") : end]
    for line in body.splitlines():
        stripped = line.strip().lstrip("#-* ").strip()
        if len(stripped.split()) >= words:
            return " ".join(stripped.split()[:words])
    return ""


def judge_all(status: str, reason: str = "scripted", evidence: str = "") -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "evidence": evidence,
        "remediation": "" if status == "PASS" else "scripted remediation",
        "other_issues": "",
    }


def scripted_provider(
    *,
    lessons: list[Lesson | BaseException | str] | None = None,
    verdicts: list[dict[str, str]] | None = None,
) -> MockProvider:
    """Build a provider that returns lessons then per-criterion verdicts.

    `verdicts` is one dict per evaluation round, mapping criterion id to
    "PASS"/"FAIL". Criteria absent from the dict default to PASS.
    """
    provider = MockProvider()

    for item in lessons or []:
        if isinstance(item, Lesson):
            provider.queue("generate", item.model_dump())
            provider.queue("regenerate", item.model_dump())
        else:
            provider.queue("generate", item)
            provider.queue("regenerate", item)

    rounds = list(verdicts or [])
    counters: dict[str, int] = {}

    def fallback(purpose: str, context: dict[str, Any]) -> dict[str, Any]:
        head, _, criterion_id = purpose.partition(":")
        if head != "evaluate":
            raise AssertionError(f"unscripted call for purpose {purpose!r}")
        index = counters.get(criterion_id, 0)
        counters[criterion_id] = index + 1
        status = rounds[index].get(criterion_id, "PASS") if index < len(rounds) else "PASS"
        return judge_all(
            status,
            f"round {index + 1} verdict for {criterion_id}",
            evidence=quote_from_prompt(context["prompt"]),
        )

    provider.fallback = fallback
    return provider


@pytest.fixture
def make_deps(settings: Settings, repository: Repository):
    """Factory: provider -> Dependencies wired for the graph."""

    def _make(provider: MockProvider, *, use_repository: bool = True) -> Dependencies:
        return Dependencies(
            settings=settings,
            generator=LessonGenerator(provider, settings),
            evaluator=QualityEvaluator(provider, settings),
            repository=repository if use_repository else None,
            trace=RunTrace("test-run"),
        )

    return _make


@pytest.fixture
def llm_criterion_ids() -> list[str]:
    return [criterion.id for criterion in llm_criteria()]


def lesson_json(lesson: Lesson) -> str:
    return json.dumps(lesson.model_dump(), ensure_ascii=False)


__all__ = [
    "GOOD_LESSON",
    "judge_all",
    "lesson_json",
    "quote_from_prompt",
    "scripted_provider",
]
