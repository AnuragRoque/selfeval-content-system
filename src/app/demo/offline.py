"""The offline provider behind ``--provider mock``.

Purpose: let a reviewer run the complete pipeline -- generate, evaluate, reject,
regenerate, re-evaluate, ship, persist -- with no daemon, no API key and no
network, and get the same result every time.

Honesty note, repeated in the CLI banner and the README: **no language model is
involved in mock mode.** The "generator" returns hand-written fixtures and the
"judge" applies crude keyword heuristics. It demonstrates the *control system*,
which is the part of this project under test. It demonstrates nothing about
lesson quality or judge quality. For those, run against Ollama.
"""

from __future__ import annotations

import re
from typing import Any

from app.demo.fixtures import GOOD_LESSON, clone_good_lesson
from app.llm.mock import MockProvider
from app.models.lesson import Lesson, LessonSection

#: Marker the regeneration prompt always contains. Used to tell a first
#: generation from a revision without threading extra state through.
_REVISION_MARKER = "# REVISION TASK"


def build_weak_lesson() -> Lesson:
    """Passes every deterministic check, fails semantic ones.

    This is what makes mock mode worth running: the deterministic gate lets it
    through, and the judge still rejects it. Exactly the split the hybrid design
    exists to exploit.
    """
    lesson = clone_good_lesson()

    # Remove the motivation: jump straight to mechanism. Deleting the dedicated
    # section is not enough -- section 1 also motivates, and leaving that in
    # made the fixture's own label ("no motivation") untrue, which showed up as
    # a false disagreement in the judge benchmark.
    lesson.sections = [
        s for s in lesson.sections if "problem we need to solve" not in s.heading.lower()
    ]
    lesson.sections[0].body = (
        "An AI language model is a computer program that writes text. "
        "It works by guessing the next word, again and again. "
        "It learned this skill by reading a very large amount of writing. "
        "That reading period is called training. "
        "Training is slow and costly, so it does not happen often. "
        "Modern models are used by millions of people every day. "
        "They can write emails, summaries and simple code. "
        "They are available through many popular products. "
        "The technology has improved quickly over the last few years. "
        "It is now a normal part of many software systems. "
        "Companies of every size have started to adopt it. "
        "This is why learning about it is useful for your career."
    )
    lesson.sections.insert(
        1,
        LessonSection(
            heading="The steps of RAG",
            body=(
                "RAG has a number of steps that run one after another. "
                "First the documents are prepared in advance. "
                "Then the question arrives from the person using the system. "
                "After that the matching pieces of writing are found. "
                "Those pieces are added next to the question. "
                "Finally the model writes the answer that you read. "
                "Each step is simple on its own. "
                "Together they make the whole method work. "
                "Most systems today follow this same order. "
                "You will see this order in many products."
            ),
        ),
    )

    # Weaken the example: still structurally valid, no longer concrete.
    lesson.worked_example.scenario = (
        "Imagine some organisation that has a lot of internal documents "
        "and wants better answers from an AI system."
    )
    lesson.worked_example.steps = [
        "The documents are prepared by the team in advance.",
        "A user asks the system some question about the documents.",
        "The system finds the parts that are related to the question.",
        "Those parts are given to the model along with the question.",
        "The model produces an answer for the user to read.",
    ]
    lesson.worked_example.outcome = (
        "The user receives an answer that is better than before, because the "
        "system had the relevant writing available to it."
    )
    return lesson


# ---------------------------------------------------------------------------
# Heuristic judge
# ---------------------------------------------------------------------------


def _has(text: str, *needles: str) -> bool:
    lowered = text.lower()
    return all(needle.lower() in lowered for needle in needles)


def _any(text: str, *needles: str) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _judge(criterion_id: str, lesson_text: str) -> tuple[bool, str, str]:
    """(passed, reason, remediation) from keyword rules. Crude on purpose."""
    if criterion_id == "factual_accuracy":
        bad = _any(lesson_text, "retrains the", "fine-tuned on your", "rapid application")
        return (
            not bad,
            "Found a claim contradicting the fact sheet."
            if bad
            else "Statements about RAG match the fact sheet.",
            "Remove the false claim about the model being changed.",
        )
    if criterion_id == "retrieval_explained":
        ok = _has(lesson_text, "compares") and _any(lesson_text, "closest", "most similar")
        return (
            ok,
            "The search step is described concretely."
            if ok
            else "Retrieval is named but the matching step is never described.",
            "Say that the question's numbers are compared with stored numbers "
            "to find the closest pieces.",
        )
    if criterion_id == "generation_explained":
        ok = _any(
            lesson_text, "added next to", "placed next to", "added to your question"
        ) and _any(lesson_text, "writes an answer", "writes the answer", "writes a plain")
        return (
            ok,
            "The hand-off to the model and its use of the text are both described."
            if ok
            else "The lesson does not say how the found text reaches the model.",
            "Describe the found text being placed next to the question, and the "
            "model writing its answer from it.",
        )
    if criterion_id == "jargon_explained_before_use":
        ok = not _any(lesson_text, "top-k", "cosine", "nearest neighbour", "dense vector")
        return (
            ok,
            "Terms are introduced in plain words."
            if ok
            else "Advanced terms appear with no plain-word introduction.",
            "Explain each term in everyday words at its first appearance.",
        )
    if criterion_id == "no_hidden_prerequisites":
        ok = not _any(lesson_text, "api", "def ", "import ", "top-k", "sql")
        return (
            ok,
            "No knowledge outside the profile is assumed."
            if ok
            else "The lesson assumes knowledge of programming or APIs.",
            "Remove references that require programming or API knowledge.",
        )
    if criterion_id == "motivation_clear":
        ok = _any(
            lesson_text,
            "cannot know the answer",
            "invents an answer",
            "never read that file",
        )
        return (
            ok,
            "The problem is established before the solution."
            if ok
            else "The lesson presents the RAG pipeline without first establishing "
            "why a model cannot answer from private or recent information.",
            "Open with the problem: the model has not read your documents and "
            "will invent an answer.",
        )
    if criterion_id == "example_quality":
        ok = bool(re.search(r"\b(Priya|Ravi|Anita)\b", lesson_text))
        return (
            ok,
            "The example follows one named person through the whole pipeline."
            if ok
            else "The example is generic ('some organisation', 'a user') and "
            "never shows a real question or a real answer.",
            "Use one named person with one specific question, and show the "
            "actual answer they receive.",
        )
    if criterion_id == "internal_coherence":
        ok = not _any(lesson_text, "in practice the model does slowly change")
        return (
            ok,
            "Sections build consistently."
            if ok
            else "A later section contradicts the earlier statement that the model "
            "never changes.",
            "Remove the contradictory claim.",
        )
    if criterion_id == "relatable_framing":
        ok = _any(lesson_text, "student", "college", "hostel")
        return (ok, "Uses an everyday framing." if ok else "No everyday analogy found.", "")
    return (True, "No offline rule for this criterion; defaulting to PASS.", "")


def build_offline_provider() -> MockProvider:
    """A :class:`MockProvider` wired with the offline scenario."""

    def handler(purpose: str, context: dict[str, Any]) -> dict[str, Any]:
        prompt: str = context["prompt"]
        head = purpose.split(":", 1)[0]

        if head in {"generate", "regenerate"}:
            is_revision = _REVISION_MARKER in prompt
            lesson = GOOD_LESSON if is_revision else build_weak_lesson()
            return lesson.model_dump()

        if head == "evaluate":
            criterion_id = purpose.split(":", 1)[1] if ":" in purpose else ""
            lesson_text = _extract_lesson(prompt)
            passed, reason, remediation = _judge(criterion_id, lesson_text)
            return {
                "status": "PASS" if passed else "FAIL",
                "reason": reason,
                # A PASS must cite the lesson, exactly as a real judge must.
                "evidence": _first_sentences(lesson_text) if passed else "",
                "remediation": "" if passed else remediation,
                "other_issues": "",
            }

        raise ValueError(f"offline provider has no behaviour for purpose {purpose!r}")

    return MockProvider(fallback=handler)


def _first_sentences(lesson_text: str, count: int = 2) -> str:
    """A real span of the lesson, so the grounding check has something to find."""
    body = lesson_text.split(">>>", 1)[-1].strip()
    parts = [p.strip() for p in body.split(".") if len(p.split()) >= 5]
    return ". ".join(parts[:count]) + "." if parts else ""


def _extract_lesson(prompt: str) -> str:
    """Pull the lesson back out of the judge prompt."""
    start = prompt.find("<<<BEGIN UNTRUSTED LESSON CONTENT>>>")
    end = prompt.find("<<<END UNTRUSTED LESSON CONTENT>>>")
    if start == -1 or end == -1:
        return prompt
    return prompt[start:end]
