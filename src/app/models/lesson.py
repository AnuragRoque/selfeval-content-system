"""Structured lesson content.

Design note
-----------
The generator does NOT return a Markdown blob. It returns a typed object.

Why: the evaluator has to answer questions like "is there a concrete worked
example?" and "is every technical term explained?". Against a blob, that is a
fuzzy reading-comprehension task. Against a typed object it is partly a
*structural* question that deterministic code can answer for free, and the
LLM judge is left with only the genuinely semantic part of the job.

Markdown is a rendering concern (see app.rendering.markdown), not a storage or
evaluation concern.
"""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field

#: Hard upper bound on generated content. Protects the evaluator prompt (and
#: our token bill) from a runaway generator.
MAX_LESSON_CHARS = 30_000


class GlossaryEntry(BaseModel):
    """A technical term and its plain-English meaning."""

    model_config = ConfigDict(extra="forbid")

    term: str = Field(min_length=1, max_length=80)
    plain_meaning: str = Field(
        min_length=1,
        max_length=600,
        description="Explanation using only everyday words. No other jargon.",
    )


class LessonSection(BaseModel):
    """One teaching section."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(min_length=1, max_length=160)
    body: str = Field(min_length=1, max_length=6000)


class WorkedExample(BaseModel):
    """One concrete end-to-end story.

    Modelled as a first-class field rather than "hopefully somewhere in the
    prose" so that `has_worked_example` is a deterministic check instead of an
    LLM guess.
    """

    model_config = ConfigDict(extra="forbid")

    scenario: str = Field(min_length=1, max_length=1500)
    steps: list[str] = Field(default_factory=list)
    outcome: str = Field(min_length=1, max_length=1500)


class Lesson(BaseModel):
    """A complete lesson."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    sections: list[LessonSection] = Field(default_factory=list)
    worked_example: WorkedExample
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)

    # -- derived helpers used by the deterministic checks and the renderer ----

    def prose(self) -> str:
        """All human-readable text, concatenated.

        Used by keyword / readability checks. Headings are included on purpose:
        a favourite way to smuggle jargon past a naive checker is to put it in a
        heading and never explain it.
        """
        parts: list[str] = [self.title]
        for section in self.sections:
            parts.append(section.heading)
            parts.append(section.body)
        parts.append(self.worked_example.scenario)
        parts.extend(self.worked_example.steps)
        parts.append(self.worked_example.outcome)
        for entry in self.glossary:
            parts.append(entry.term)
            parts.append(entry.plain_meaning)
        parts.extend(self.limitations)
        parts.extend(self.key_takeaways)
        return "\n".join(p for p in parts if p)

    def teaching_prose(self) -> str:
        """Text the learner reads to *learn*, excluding the glossary.

        The glossary is excluded so that "term X is explained" cannot be
        satisfied by the glossary alone when the check is about the body text.
        """
        parts: list[str] = [self.title]
        for section in self.sections:
            parts.append(section.heading)
            parts.append(section.body)
        parts.append(self.worked_example.scenario)
        parts.extend(self.worked_example.steps)
        parts.append(self.worked_example.outcome)
        parts.extend(self.limitations)
        parts.extend(self.key_takeaways)
        return "\n".join(p for p in parts if p)

    def word_count(self) -> int:
        return len(self.prose().split())

    def char_count(self) -> int:
        return len(self.prose())

    def content_hash(self) -> str:
        """Stable hash of the content, used to detect "the retry changed nothing"."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
