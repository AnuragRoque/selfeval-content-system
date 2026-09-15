"""The learner the content is written for.

The profile is data, not prose buried in a prompt string. It is injected into
the generator prompt *and* the evaluator prompt so both sides judge against the
same audience definition -- a common failure mode is an evaluator that grades
"is this good writing?" instead of "is this good writing *for this reader*".
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class LearnerProfile(BaseModel):
    """Who the lesson is for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Stable identifier, persisted with every run.")
    label: str = Field(description="One-line label for CLI output.")
    education_level: str
    english_proficiency: str
    prior_knowledge: str
    goal: str
    constraints: tuple[str, ...] = Field(
        default=(),
        description="Hard writing constraints derived from the profile.",
    )

    def as_prompt_block(self) -> str:
        """Render the profile for inclusion in a prompt."""
        lines = [
            f"- Education level: {self.education_level}",
            f"- English proficiency: {self.english_proficiency}",
            f"- Prior AI/ML knowledge: {self.prior_knowledge}",
            f"- Goal: {self.goal}",
        ]
        if self.constraints:
            lines.append("- Hard constraints:")
            lines.extend(f"    * {c}" for c in self.constraints)
        return "\n".join(lines)


#: The profile specified by the assignment. Declared as a constant so that runs
#: are comparable: two runs that used a different audience are not comparable,
#: so the profile id is persisted on every run record.
INDIAN_12TH_BEGINNER = LearnerProfile(
    id="in-12th-beginner-v1",
    label="12th-grade India beginner, limited English, no AI background",
    education_level="Completed 12th grade (higher secondary) in India",
    english_proficiency=(
        "Limited. Studied in a non-English-medium school. Reads English slowly. "
        "Struggles with long sentences, idioms and academic vocabulary."
    ),
    prior_knowledge=(
        "Little or none. Does not know what an AI model, an API, a database, "
        "a vector or a programming language is."
    ),
    goal="Wants to start a career in AI and needs a trustworthy first lesson.",
    constraints=(
        "Use short sentences. Aim for under 18 words per sentence.",
        "Use common everyday English words. Avoid academic or business jargon.",
        "Explain every technical term in plain words BEFORE using it.",
        "Do not assume knowledge of Python, APIs, databases or vectors.",
        "Do not use mathematical notation or formulas.",
        "Use examples from ordinary Indian daily life where natural.",
    ),
)
