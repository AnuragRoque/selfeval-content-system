"""The generator.

Writes lessons. That is all it does.

It cannot evaluate, cannot decide, and has no access to the rubric's pass/fail
machinery -- it only ever sees a rendered feedback brief. Treating the generator
as untrusted is not a stylistic preference: if generation and evaluation share
state, the evaluator drifts toward grading intent rather than output.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.evaluation.feedback import render_feedback_block
from app.llm.base import LLMError, LLMProvider
from app.models.learner import LearnerProfile
from app.models.lesson import MAX_LESSON_CHARS, Lesson
from app.models.memory import GuidanceBlock
from app.models.workflow import RegenerationFeedback
from app.prompts import load_prompt
from app.utils.logging import get_logger

logger = get_logger(__name__)

#: JSON Schema handed to the provider for grammar-constrained decoding. Derived
#: from the Pydantic model, then trimmed: providers vary in how much of JSON
#: Schema they support, and `minItems` on nested arrays is widely ignored.
_LESSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["heading", "body"],
            },
        },
        "worked_example": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string"},
                "steps": {"type": "array", "items": {"type": "string"}},
                "outcome": {"type": "string"},
            },
            "required": ["scenario", "steps", "outcome"],
        },
        "glossary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "plain_meaning": {"type": "string"},
                },
                "required": ["term", "plain_meaning"],
            },
        },
        "limitations": {"type": "array", "items": {"type": "string"}},
        "key_takeaways": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "title",
        "sections",
        "worked_example",
        "glossary",
        "limitations",
        "key_takeaways",
    ],
}


class GenerationError(RuntimeError):
    """The generator could not produce a schema-valid lesson."""


@dataclass(slots=True)
class GenerationOutput:
    lesson: Lesson
    prompt: str
    llm_calls: int
    duration_ms: int
    model: str
    prompt_version: str
    fault_injected: str | None = None


class LessonGenerator:
    """Turns a topic plus a brief into a validated :class:`Lesson`."""

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings
        self.generator_prompt = load_prompt("generator")
        self.regeneration_prompt = load_prompt("regeneration")
        self.knowledge_brief = load_prompt("knowledge_brief")

    @property
    def prompt_version(self) -> str:
        return self.generator_prompt.identity

    def build_prompt(
        self,
        *,
        topic: str,
        profile: LearnerProfile,
        guidance: GuidanceBlock | None = None,
        feedback: RegenerationFeedback | None = None,
        previous_lesson: Lesson | None = None,
    ) -> str:
        """Render the full prompt.

        Exposed separately from :meth:`generate` so tests can assert on prompt
        content -- in particular that historical guidance actually reaches the
        model, and that it is subordinate to the current rubric.
        """
        feedback_section = ""
        if feedback is not None and previous_lesson is not None:
            feedback_section = self.regeneration_prompt.render(
                feedback_block=render_feedback_block(feedback),
                previous_lesson=json.dumps(
                    previous_lesson.model_dump(), indent=2, ensure_ascii=False
                ),
            )

        return self.generator_prompt.render(
            learner_profile=profile.as_prompt_block(),
            topic=topic,
            knowledge_brief=self.knowledge_brief.body,
            historical_guidance=_render_guidance(guidance),
            feedback_section=feedback_section,
        )

    def generate(
        self,
        *,
        topic: str,
        profile: LearnerProfile,
        guidance: GuidanceBlock | None = None,
        feedback: RegenerationFeedback | None = None,
        previous_lesson: Lesson | None = None,
    ) -> GenerationOutput:
        """Produce a validated lesson or raise :class:`GenerationError`."""
        prompt = self.build_prompt(
            topic=topic,
            profile=profile,
            guidance=guidance,
            feedback=feedback,
            previous_lesson=previous_lesson,
        )
        started = time.monotonic()
        purpose = "regenerate" if feedback is not None else "generate"

        try:
            result = self.provider.complete_json(
                prompt=prompt,
                schema=_LESSON_SCHEMA,
                model=self.settings.generator_model,
                temperature=self.settings.generator_temperature,
                max_tokens=self.settings.generator_num_predict,
                purpose=purpose,
            )
        except LLMError as exc:
            raise GenerationError(f"{type(exc).__name__}: {exc}") from exc

        try:
            lesson = Lesson.model_validate(result.data)
        except ValidationError as exc:
            # Schema-constrained decoding still lets through things Pydantic
            # rejects: empty strings, missing nested keys, wrong element types.
            raise GenerationError(
                f"generated lesson failed schema validation: "
                f"{_summarise_validation_error(exc)}"
            ) from exc

        if lesson.char_count() > MAX_LESSON_CHARS:
            raise GenerationError(
                f"generated lesson is {lesson.char_count()} characters, over the "
                f"{MAX_LESSON_CHARS} limit"
            )

        logger.info(
            "generated lesson: %d sections, %d words, hash=%s",
            len(lesson.sections),
            lesson.word_count(),
            lesson.content_hash(),
        )
        return GenerationOutput(
            lesson=lesson,
            prompt=prompt,
            llm_calls=result.calls,
            duration_ms=int((time.monotonic() - started) * 1000),
            model=self.settings.generator_model,
            prompt_version=self.prompt_version,
        )


def _render_guidance(guidance: GuidanceBlock | None) -> str:
    """Render historical guidance, or say plainly that there is none.

    Two invariants are enforced by this function rather than by hoping the model
    behaves:

    * guidance is explicitly labelled advisory and subordinate to the rules
      above it, so old failures can never become hidden requirements;
    * when memory is unavailable the block says so. It never fabricates a
      history, and it never silently omits the fact that it is degraded.
    """
    header = "# HISTORICAL QUALITY GUIDANCE (ADVISORY)"
    precedence = (
        "These notes come from criteria that have failed on previous runs. They\n"
        "are hints about likely mistakes, nothing more. The reader profile, the\n"
        "fact sheet and the writing rules above OUTRANK everything in this\n"
        "section. If a note conflicts with them, ignore the note."
    )

    if guidance is None:
        return f"{header}\n\nNo history available (memory disabled for this run)."

    if guidance.degraded:
        return (
            f"{header}\n\nHistory could not be read for this run "
            f"({guidance.degraded_reason or 'unknown reason'}). "
            "Proceed using only the rules above."
        )

    if guidance.is_empty():
        return (
            f"{header}\n\nNo recurring failures recorded yet "
            f"({guidance.runs_considered} previous run(s) examined)."
        )

    lines = [
        header,
        "",
        precedence,
        "",
        f"Derived from {guidance.runs_considered} previous run(s):",
        "",
    ]
    for note in guidance.notes:
        lines.append(f"- {note.text}  [seen {note.occurrences}x]")
    return "\n".join(lines)


def _summarise_validation_error(exc: ValidationError, limit: int = 3) -> str:
    parts = []
    for error in exc.errors()[:limit]:
        location = ".".join(str(p) for p in error["loc"])
        parts.append(f"{location}: {error['msg']}")
    extra = len(exc.errors()) - limit
    if extra > 0:
        parts.append(f"(+{extra} more)")
    return "; ".join(parts)
