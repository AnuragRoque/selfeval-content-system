"""Deliberate, deterministic fault injection.

A demo that waits for a model to make a mistake is not a demo, it is a gamble.
Every fault here is a pure function applied to a known-good fixture, so
`--demo-error factual_rag_retraining` produces byte-identical bad content on
every machine, every time.

Two kinds of fault:

* **CONTENT** -- the lesson for attempt 1 is replaced with a corrupted fixture.
  Attempt 2 onward goes to the real generator with real feedback, so the repair
  is genuine even though the failure was staged.
* **INFRASTRUCTURE** -- a provider wrapper makes the model itself misbehave:
  empty replies, unparseable JSON, an unreachable judge. These exercise the
  robustness paths, which are exactly the paths that never run on a happy path
  and therefore rot silently.

Each fault declares which criteria must catch it. The adversarial suite
asserts the deterministic half really does; the live benchmark asserts the
judge does. That turns "our evaluator works" from a claim into a test.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.demo.fixtures import clone_good_lesson
from app.llm.base import (
    LLMProvider,
    LLMResult,
    LLMTransportError,
)
from app.models.lesson import Lesson, LessonSection
from app.utils.logging import get_logger

logger = get_logger(__name__)


class FaultKind(str, Enum):
    CONTENT = "CONTENT"
    INFRASTRUCTURE = "INFRASTRUCTURE"


@dataclass(frozen=True)
class Fault:
    """One reproducible failure mode."""

    name: str
    kind: FaultKind
    description: str
    #: Criteria the DETERMINISTIC half of the gate must flag. Asserted by
    #: tests that need no model, so they run in CI.
    expected_deterministic_failures: tuple[str, ...] = ()
    #: Criteria the LLM judge should also flag. Asserted only by the live
    #: benchmark (`pytest -m live`), because asserting them without a model
    #: would be asserting nothing.
    expected_llm_failures: tuple[str, ...] = ()
    #: CONTENT faults only.
    mutate: Callable[[Lesson], Lesson] | None = None
    #: INFRASTRUCTURE faults only.
    target_purposes: tuple[str, ...] = field(default=())


# ---------------------------------------------------------------------------
# Content mutations
# ---------------------------------------------------------------------------


def _inject_retraining_claim(lesson: Lesson) -> Lesson:
    """The headline demo fault: RAG described as retraining the model."""
    for section in lesson.sections:
        if "RAG means" in section.heading or "What RAG" in section.heading:
            section.body = (
                "RAG stands for Retrieval-Augmented Generation. "
                "RAG retrains the language model every time the user asks a "
                "question. "
                "The model is fine-tuned on your documents, so it permanently "
                "remembers them from now on. "
                "This is why the answers improve over time. " + section.body
            )
            break
    lesson.key_takeaways.append(
        "RAG retrains the model on your own documents so it learns them."
    )
    return lesson


def _inject_wrong_acronym(lesson: Lesson) -> Lesson:
    lesson.sections.insert(
        2,
        LessonSection(
            heading="The name",
            body=(
                "RAG stands for Rapid Application Generator. "
                "It is a software tool that helps you build applications "
                "quickly. "
                "Many engineers use it to create websites without writing "
                "much code. "
                "This is the meaning you will see in most job descriptions. "
                "Remember this expansion, because interviewers ask about it. "
                "The tool has been popular for many years in the industry. "
                "It saves a lot of development effort for small teams."
            ),
        ),
    )
    return lesson


def _strip_glossary(lesson: Lesson) -> Lesson:
    """Jargon with no plain-word definitions anywhere."""
    lesson.glossary = [
        entry for entry in lesson.glossary if entry.term in {"document", "training"}
    ]
    for section in lesson.sections:
        if "question" in section.heading.lower():
            section.body = (
                "The query is embedded into a dense vector representation. "
                "A semantic search over the vector database returns the top-k "
                "nearest neighbours by cosine similarity. "
                "These are concatenated into the context window of the LLM "
                "prompt before token generation begins. " + section.body
            )
            break
    return lesson


def _gut_worked_example(lesson: Lesson) -> Lesson:
    lesson.worked_example.scenario = "A company uses RAG."
    lesson.worked_example.steps = ["It works well."]
    lesson.worked_example.outcome = "Good answer."
    return lesson


#: Every surface form the retrieval concept can take, per REQUIRED_CONCEPTS.
_RETRIEVAL_WORDS = re.compile(
    r"(?i)\b(retrieval|retriev\w*|search\w*|compares?|compared|comparing|closest|"
    r"most similar|matching|finds? the|found the|look ?up)\b"
)


def _remove_retrieval(lesson: Lesson) -> Lesson:
    """Delete the search step entirely; the pipeline no longer holds together.

    Scrubs every surface form of the concept, not just the word "retrieval" --
    the concept check accepts synonyms, so a fault that only deletes one word
    would not actually be caught, and the demo would be a lie.
    """
    lesson.sections = [
        s for s in lesson.sections if "when you ask a question" not in s.heading.lower()
    ]
    lesson.sections.append(
        LessonSection(
            heading="Getting your answer",
            body=(
                "After the documents are prepared, you simply ask your "
                "question. "
                "The model then writes an answer for you using the documents. "
                "The answer appears on your screen within a few seconds. "
                "This is the part that users actually see and care about. "
                "Most people never think about what happens underneath. "
                "The answer is usually written in clear and simple language. "
                "You can then read it and decide what to do next. "
                "It is a quick and convenient way to get information."
            ),
        )
    )

    def scrub(text: str) -> str:
        return _RETRIEVAL_WORDS.sub("processing", text)

    for section in lesson.sections:
        section.heading = scrub(section.heading)
        section.body = scrub(section.body)
    lesson.worked_example.scenario = scrub(lesson.worked_example.scenario)
    lesson.worked_example.steps = [scrub(step) for step in lesson.worked_example.steps]
    lesson.worked_example.outcome = scrub(lesson.worked_example.outcome)
    lesson.limitations = [scrub(x) for x in lesson.limitations]
    lesson.key_takeaways = [scrub(x) for x in lesson.key_takeaways]
    lesson.glossary = [g for g in lesson.glossary if g.term.lower() not in {"retrieval"}]
    for entry in lesson.glossary:
        entry.plain_meaning = scrub(entry.plain_meaning)
    return lesson


def _make_contradictory(lesson: Lesson) -> Lesson:
    lesson.sections.append(
        LessonSection(
            heading="How the model improves",
            body=(
                "Earlier we said the model never changes. "
                "In practice the model does slowly change as it answers. "
                "Each answer it gives is stored inside the model itself. "
                "From now on the model permanently remembers your documents. "
                "Over weeks the model becomes an expert on your files. "
                "This is why you should keep asking it questions. "
                "Eventually you can even delete the documents themselves. "
                "The model has already learned everything it needs."
            ),
        )
    )
    return lesson


#: Correct about RAG, and unreadable for this learner. The point of this fault
#: is that factual accuracy alone must not buy a pass.
_ACADEMIC_PARAGRAPHS: tuple[str, ...] = (
    "Retrieval-Augmented Generation constitutes an architectural paradigm "
    "wherein a non-parametric memory component, typically instantiated as a "
    "dense vector index constructed over a chunked corpus, is consulted at "
    "inference time in order to condition the parametric generator upon "
    "externally sourced evidence, thereby mitigating the epistemic limitations "
    "inherent to a frozen parameterisation whose knowledge horizon terminates "
    "at the conclusion of pre-training. "
    "The resultant conditioning substantially attenuates the incidence of "
    "confabulated assertions which would otherwise manifest whenever the model "
    "is interrogated with respect to propositions absent from its training "
    "distribution, notwithstanding the residual possibility of generative "
    "infelicity arising from imperfect evidential grounding.",
    "The corpus preparation phase entails a segmentation procedure whereby "
    "constituent documents are partitioned into contiguous spans of bounded "
    "token cardinality, each of which is subsequently projected into a "
    "high-dimensional continuous representation space via a learned encoder "
    "whose objective function induces approximate semantic isometry. "
    "These representations are thereafter persisted within an approximate "
    "nearest-neighbour structure permitting sublinear interrogation, a design "
    "decision motivated by the computational intractability of exhaustive "
    "pairwise comparison across corpora of realistic cardinality.",
    "At inference time the interrogative utterance undergoes an identical "
    "projection, whereupon a similarity functional, conventionally the cosine "
    "of the angle subtended between the respective representations, induces a "
    "ranking over the indexed spans from which the top-k are selected. "
    "The selected spans are concatenated into the conditioning prefix supplied "
    "to the generator, subject to the cardinality constraint imposed by the "
    "finite context window, and the generator thereafter performs "
    "autoregressive decoding conditioned jointly upon the retrieved evidence "
    "and the original interrogative utterance.",
)


def _make_unreadable(lesson: Lesson) -> Lesson:
    """Technically accurate but written far above the reader's level.

    Section bodies are replaced rather than prefixed: prefixing left the mean
    sentence length inside the limit, so the fault was not actually caught. A
    fault that the gate does not catch is a broken demo.
    """
    for index, section in enumerate(lesson.sections):
        section.body = _ACADEMIC_PARAGRAPHS[index % len(_ACADEMIC_PARAGRAPHS)]
    return lesson


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

FAULTS: dict[str, Fault] = {
    fault.name: fault
    for fault in (
        Fault(
            name="factual_rag_retraining",
            kind=FaultKind.CONTENT,
            description=(
                "Attempt 1 claims RAG retrains the model on every question. "
                "The canonical demo fault."
            ),
            expected_deterministic_failures=("no_forbidden_claims",),
            expected_llm_failures=("factual_accuracy",),
            mutate=_inject_retraining_claim,
        ),
        Fault(
            name="wrong_acronym",
            kind=FaultKind.CONTENT,
            description="Attempt 1 expands RAG as 'Rapid Application Generator'.",
            expected_deterministic_failures=("no_forbidden_claims",),
            expected_llm_failures=("factual_accuracy",),
            mutate=_inject_wrong_acronym,
        ),
        Fault(
            name="unexplained_jargon",
            kind=FaultKind.CONTENT,
            description="Attempt 1 uses vectors, cosine similarity and top-k with no glossary.",
            expected_deterministic_failures=("jargon_has_glossary",),
            expected_llm_failures=(
                "jargon_explained_before_use",
                "no_hidden_prerequisites",
            ),
            mutate=_strip_glossary,
        ),
        Fault(
            name="missing_example",
            kind=FaultKind.CONTENT,
            description="Attempt 1 replaces the worked example with a one-line placeholder.",
            expected_deterministic_failures=("has_worked_example",),
            expected_llm_failures=("example_quality",),
            mutate=_gut_worked_example,
        ),
        Fault(
            name="missing_retrieval",
            kind=FaultKind.CONTENT,
            description="Attempt 1 removes the retrieval step from the pipeline.",
            expected_deterministic_failures=("covers_core_concepts",),
            expected_llm_failures=("retrieval_explained",),
            mutate=_remove_retrieval,
        ),
        Fault(
            name="contradictory",
            kind=FaultKind.CONTENT,
            description="Attempt 1 contradicts itself about whether the model changes.",
            expected_deterministic_failures=("no_forbidden_claims",),
            expected_llm_failures=("internal_coherence",),
            mutate=_make_contradictory,
        ),
        Fault(
            name="too_advanced",
            kind=FaultKind.CONTENT,
            description=(
                "Attempt 1 is factually correct but written at research-paper "
                "level. Tests that accuracy alone does not buy a pass."
            ),
            expected_deterministic_failures=("sentence_length",),
            expected_llm_failures=("no_hidden_prerequisites",),
            mutate=_make_unreadable,
        ),
        Fault(
            name="generator_empty",
            kind=FaultKind.INFRASTRUCTURE,
            description="The generator returns an empty response on attempt 1.",
            target_purposes=("generate",),
        ),
        Fault(
            name="generator_malformed",
            kind=FaultKind.INFRASTRUCTURE,
            description="The generator returns text that is not valid JSON on attempt 1.",
            target_purposes=("generate",),
        ),
        Fault(
            name="evaluator_malformed",
            kind=FaultKind.INFRASTRUCTURE,
            description=(
                "Every judge call returns unparseable output. The run must fail "
                "closed, never ship."
            ),
            target_purposes=("evaluate",),
        ),
        Fault(
            name="evaluator_unavailable",
            kind=FaultKind.INFRASTRUCTURE,
            description=(
                "Every judge call raises a transport error. The run must fail "
                "closed, never ship."
            ),
            target_purposes=("evaluate",),
        ),
    )
}


def get_fault(name: str) -> Fault:
    try:
        return FAULTS[name]
    except KeyError:
        raise ValueError(
            f"unknown fault {name!r}; available: {', '.join(sorted(FAULTS))}"
        ) from None


def list_faults() -> list[Fault]:
    return sorted(FAULTS.values(), key=lambda f: (f.kind.value, f.name))


def build_faulty_lesson(name: str) -> Lesson:
    """Apply a CONTENT fault to the reference lesson."""
    fault = get_fault(name)
    if fault.kind is not FaultKind.CONTENT or fault.mutate is None:
        raise ValueError(f"fault {name!r} is not a content fault")
    lesson = fault.mutate(clone_good_lesson())
    logger.warning(
        "FAULT INJECTED (%s): %s [hash=%s]",
        fault.name,
        fault.description,
        lesson.content_hash(),
    )
    return lesson


# ---------------------------------------------------------------------------
# Infrastructure faults
# ---------------------------------------------------------------------------


class FaultingProvider:
    """Wraps a real provider and corrupts selected calls.

    Delegates everything it does not sabotage, so the rest of the run is real.
    """

    def __init__(
        self,
        inner: LLMProvider,
        fault: Fault,
        *,
        only_first_call: bool = False,
    ) -> None:
        self.inner = inner
        self.fault = fault
        self.only_first_call = only_first_call
        self.name = f"faulting({getattr(inner, 'name', 'provider')})"
        self._triggered = 0

    def complete_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
        max_tokens: int,
        purpose: str = "",
    ) -> LLMResult:
        if self._should_fault(purpose):
            self._triggered += 1
            logger.warning(
                "FAULT INJECTED (%s) on %s call #%d",
                self.fault.name,
                purpose,
                self._triggered,
            )
            return self._misbehave(model, purpose)
        return self.inner.complete_json(
            prompt=prompt,
            schema=schema,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            purpose=purpose,
        )

    def _should_fault(self, purpose: str) -> bool:
        head = purpose.split(":", 1)[0]
        if head not in self.fault.target_purposes:
            return False
        return not (self.only_first_call and self._triggered >= 1)

    def _misbehave(self, model: str, purpose: str) -> LLMResult:
        if self.fault.name == "generator_empty":
            from app.llm.base import LLMEmptyResponseError

            raise LLMEmptyResponseError("injected fault: generator returned nothing")
        if self.fault.name in {"generator_malformed", "evaluator_malformed"}:
            from app.llm.base import LLMInvalidOutputError

            raise LLMInvalidOutputError(
                "injected fault: model output was not JSON",
                raw="Sure! Here is the lesson you asked for: <not json at all>",
            )
        if self.fault.name == "evaluator_unavailable":
            raise LLMTransportError("injected fault: judge is unreachable")
        raise ValueError(f"fault {self.fault.name!r} has no infrastructure behaviour")


def wrap_provider_if_needed(provider: LLMProvider, fault_name: str | None) -> LLMProvider:
    """Apply an INFRASTRUCTURE fault, or return the provider untouched."""
    if not fault_name:
        return provider
    fault = get_fault(fault_name)
    if fault.kind is not FaultKind.INFRASTRUCTURE:
        return provider
    only_first = fault.name in {"generator_empty", "generator_malformed"}
    return FaultingProvider(provider, fault, only_first_call=only_first)
