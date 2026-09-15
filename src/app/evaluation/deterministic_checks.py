"""Deterministic half of the hybrid evaluator.

These checks are pure functions of the lesson. No model, no network, no
variance. Every one of them is unit-tested against known-good and known-bad
fixtures, which means this half of the quality gate has a measurable, stable
false-positive rate -- something that cannot be said of an LLM judge.

They run *first*. If a mandatory deterministic check fails, the verdict is
already decided (one FAIL is enough), so the LLM judge can be skipped entirely.
That is the cheapest lever in the whole system: a structurally broken lesson
costs zero judge calls.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.models.evaluation import CheckKind, CriterionResult, CriterionStatus
from app.models.lesson import Lesson

# ---------------------------------------------------------------------------
# Thresholds. Named constants, not literals buried in conditionals, because
# every one of these is a product decision a reviewer may want to argue with.
# ---------------------------------------------------------------------------

MIN_SECTIONS = 5
MIN_SECTION_WORDS = 40
MIN_TOTAL_WORDS = 450
MIN_EXAMPLE_STEPS = 4
MIN_EXAMPLE_SCENARIO_WORDS = 8
MIN_LIMITATIONS = 2
MIN_LIMITATION_WORDS = 5
MIN_TAKEAWAYS = 3
MIN_TAKEAWAY_WORDS = 4
MAX_MEAN_SENTENCE_WORDS = 24.0
MAX_LONG_SENTENCE_RATIO = 0.15
LONG_SENTENCE_WORDS = 35
MAX_LONG_WORD_RATIO = 0.20
LONG_WORD_CHARS = 10


# ---------------------------------------------------------------------------
# Concept coverage
# ---------------------------------------------------------------------------

#: Required concepts, each as a family of acceptable surface forms. Families
#: rather than single keywords so a lesson is not punished for saying "pieces of
#: text" instead of "chunks" -- the concept is what matters.
REQUIRED_CONCEPTS: dict[str, tuple[str, ...]] = {
    "language_model": ("language model", "ai model", "llm", "large language model"),
    "retrieval": ("retriev", "search", "find the", "look up", "lookup", "matching"),
    "augmentation": (
        "augment",
        "add the found",
        "added to the question",
        "added to your question",
        "context",
        "paste",
        "attach",
    ),
    "generation": (
        "generat",
        "writes the answer",
        "write the answer",
        "produces the answer",
    ),
    "documents": ("document", "file", "notes", "book", "pdf"),
    "chunks": ("chunk", "small piece", "smaller piece", "pieces of text", "passage"),
    "embeddings": ("embedding", "list of numbers", "numbers that", "vector"),
}


# ---------------------------------------------------------------------------
# Known false claims
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForbiddenClaim:
    """A specific factual error we refuse to ship, with a human label."""

    id: str
    pattern: re.Pattern[str]
    description: str
    #: Whether a negation in the surrounding clause excuses a match.
    #: True for claims a correct lesson explicitly denies ("RAG never retrains
    #: the model"). False where the negation is *part of* the false claim --
    #: "the answer is never wrong" is an overclaim, not a denial of one. Getting
    #: this per-claim rather than globally is the difference between a checker
    #: that works and one that argues with correct content.
    negation_sensitive: bool = True


#: Curated from errors local models actually made while this system was built --
#: `llama3.2` expanded RAG as "Rapid Application Generator" on the first try.
FORBIDDEN_CLAIMS: tuple[ForbiddenClaim, ...] = (
    ForbiddenClaim(
        id="rag_retrains_model",
        pattern=re.compile(
            r"\b(rag|retrieval[- ]augmented generation)\b[^.!?]{0,120}?"
            r"\b(re-?trains?|re-?training|fine[- ]?tunes?|fine[- ]?tuning|"
            r"updates? the (model|weights)|changes? the (model|weights)|"
            r"trains? the (model|ai|llm))\b",
            re.IGNORECASE,
        ),
        description="Claims RAG retrains, fine-tunes or updates the model.",
    ),
    ForbiddenClaim(
        id="retraining_per_question",
        pattern=re.compile(
            r"\b(re-?trains?|re-?training|fine[- ]?tun\w*)\b[^.!?]{0,80}?"
            r"\b(every|each) (time|question|query|request)\b",
            re.IGNORECASE,
        ),
        description="Claims the model is retrained per question.",
    ),
    ForbiddenClaim(
        id="model_permanently_learns",
        pattern=re.compile(
            r"\bmodel\b[^.!?]{0,80}?\b(permanently|forever|from now on)\b"
            r"[^.!?]{0,40}?\b(remember|learn|know)\w*",
            re.IGNORECASE,
        ),
        description="Claims the model permanently learns or remembers the documents.",
    ),
    ForbiddenClaim(
        id="wrong_acronym",
        # `[ \t]+` rather than `\s*` on both sides, deliberately. With `\s*` the
        # engine backtracks to zero width, the negative lookahead then inspects
        # the space instead of the word, and "RAG stands for Retrieval-Augmented
        # Generation" matches its own blocklist. The mandatory space also stops
        # the heading "What RAG means" from running into the next line.
        pattern=re.compile(
            r"\brag\b[ \t]+(?:stands\s+for|is\s+short\s+for|means)[ \t]+"
            r"(?!retrieval\b)[a-z]",
            re.IGNORECASE,
        ),
        description="Expands the RAG acronym as anything other than Retrieval-Augmented Generation.",
    ),
    ForbiddenClaim(
        id="rag_eliminates_hallucination",
        pattern=re.compile(
            r"\b(rag|retrieval[- ]augmented generation)\b[^.!?]{0,120}?"
            r"\b(never|completely|entirely|always)\b[^.!?]{0,40}?"
            r"\b(wrong|hallucinat\w*|mistake|error)",
            re.IGNORECASE,
        ),
        description="Claims RAG completely eliminates hallucination or errors.",
        negation_sensitive=False,
    ),
    ForbiddenClaim(
        id="embeddings_store_words",
        pattern=re.compile(
            r"\bembeddings?\b[^.!?]{0,60}?\b(store|save|keep|contain)s?\b"
            r"[^.!?]{0,30}?\b(the )?(original |exact )?(words|text|sentences)\b",
            re.IGNORECASE,
        ),
        description="Claims embeddings store the original words rather than a numeric representation.",
    ),
)


# ---------------------------------------------------------------------------
# Jargon watch-list
# ---------------------------------------------------------------------------

#: Terms that need a plain-word definition if they appear at all. The right-hand
#: side is the regex used to find the term in the text (word-boundary anchored to
#: avoid matching inside other words).
WATCHED_TERMS: dict[str, str] = {
    "embedding": r"\bembedding(s)?\b",
    "vector": r"\bvector(s)?\b",
    "chunk": r"\bchunk(s|ing|ed)?\b",
    "index": r"\bindex(es|ing)?\b",
    "token": r"\btoken(s|ization)?\b",
    "api": r"\bAPI(s)?\b",
    "llm": r"\bLLM(s)?\b",
    "fine-tuning": r"\bfine[- ]?tun(e|ed|ing)\b",
    "prompt": r"\bprompt(s|ing)?\b",
    "semantic search": r"\bsemantic search\b",
    "vector database": r"\bvector (database|store|db)\b",
    "context window": r"\bcontext window\b",
    "training data": r"\btraining data\b",
    "hallucination": r"\bhallucinat(e|es|ed|ion|ions)\b",
    "retrieval": r"\bretrieval\b",
    "augmentation": r"\baugmentation\b",
}

#: Jargon that must not appear *inside* a glossary explanation -- defining
#: "embedding" as "a dense vector representation" helps nobody.
JARGON_IN_DEFINITIONS: tuple[str, ...] = (
    "vector",
    "dimension",
    "dimensional",
    "tensor",
    "latent",
    "semantic space",
    "cosine",
    "neural network",
    "transformer",
    "parameter",
    "algorithm",
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z']+")


# ---------------------------------------------------------------------------
# Check implementations
# ---------------------------------------------------------------------------

CheckFn = Callable[[Lesson], CriterionResult]


def _result(
    criterion_id: str,
    ok: bool,
    reason: str,
    evidence: str | None = None,
    remediation: str | None = None,
) -> CriterionResult:
    return CriterionResult(
        criterion_id=criterion_id,
        status=CriterionStatus.PASS if ok else CriterionStatus.FAIL,
        reason=reason,
        evidence=evidence,
        remediation=None if ok else remediation,
        kind=CheckKind.DETERMINISTIC,
    )


def check_structure_complete(lesson: Lesson) -> CriterionResult:
    problems: list[str] = []
    if len(lesson.sections) < MIN_SECTIONS:
        problems.append(f"only {len(lesson.sections)} sections (need {MIN_SECTIONS})")

    thin = [s.heading for s in lesson.sections if len(s.body.split()) < MIN_SECTION_WORDS]
    if thin:
        problems.append(
            f"{len(thin)} section(s) under {MIN_SECTION_WORDS} words: "
            + ", ".join(repr(h) for h in thin[:3])
        )

    words = lesson.word_count()
    if words < MIN_TOTAL_WORDS:
        problems.append(f"lesson is {words} words (need {MIN_TOTAL_WORDS})")

    if problems:
        return _result(
            "structure_complete",
            False,
            "; ".join(problems),
            remediation=(
                f"Write at least {MIN_SECTIONS} sections. Give every section at "
                f"least {MIN_SECTION_WORDS} words of real explanation."
            ),
        )
    return _result(
        "structure_complete",
        True,
        f"{len(lesson.sections)} sections, {words} words, no thin sections.",
    )


def check_has_worked_example(lesson: Lesson) -> CriterionResult:
    example = lesson.worked_example
    problems: list[str] = []
    if len(example.steps) < MIN_EXAMPLE_STEPS:
        problems.append(f"{len(example.steps)} steps (need {MIN_EXAMPLE_STEPS})")
    if len(example.scenario.split()) < MIN_EXAMPLE_SCENARIO_WORDS:
        problems.append("scenario is too short to be concrete")
    if len(example.outcome.split()) < MIN_EXAMPLE_SCENARIO_WORDS:
        problems.append("outcome is too short to be concrete")
    empty_steps = [i for i, s in enumerate(example.steps, 1) if len(s.split()) < 3]
    if empty_steps:
        problems.append(f"step(s) {empty_steps} are effectively empty")

    if problems:
        return _result(
            "has_worked_example",
            False,
            "; ".join(problems),
            evidence=example.scenario[:200] or None,
            remediation=(
                f"Give one specific story with at least {MIN_EXAMPLE_STEPS} numbered "
                "steps that follow the pipeline, and state the final answer."
            ),
        )
    return _result(
        "has_worked_example",
        True,
        f"Worked example has {len(example.steps)} steps with scenario and outcome.",
    )


def check_states_limitations(lesson: Lesson) -> CriterionResult:
    usable = [x for x in lesson.limitations if len(x.split()) >= MIN_LIMITATION_WORDS]
    if len(usable) < MIN_LIMITATIONS:
        return _result(
            "states_limitations",
            False,
            f"{len(usable)} usable limitation(s); need {MIN_LIMITATIONS} "
            f"of at least {MIN_LIMITATION_WORDS} words.",
            remediation=(
                "List at least two real limitations, for example wrong search "
                "results or out-of-date documents."
            ),
        )
    return _result("states_limitations", True, f"{len(usable)} limitations stated.")


def check_has_recap(lesson: Lesson) -> CriterionResult:
    usable = [x for x in lesson.key_takeaways if len(x.split()) >= MIN_TAKEAWAY_WORDS]
    if len(usable) < MIN_TAKEAWAYS:
        return _result(
            "has_recap",
            False,
            f"{len(usable)} usable takeaway(s); need {MIN_TAKEAWAYS}.",
            remediation=f"End with at least {MIN_TAKEAWAYS} short recap points.",
        )
    return _result("has_recap", True, f"{len(usable)} key takeaways.")


def check_covers_core_concepts(lesson: Lesson) -> CriterionResult:
    text = lesson.prose().lower()
    missing = [
        concept
        for concept, forms in REQUIRED_CONCEPTS.items()
        if not any(form in text for form in forms)
    ]
    if missing:
        return _result(
            "covers_core_concepts",
            False,
            "missing required concept(s): " + ", ".join(missing),
            remediation=(
                "Explicitly teach each missing concept: " + ", ".join(missing) + "."
            ),
        )
    return _result(
        "covers_core_concepts",
        True,
        f"all {len(REQUIRED_CONCEPTS)} required concepts present.",
    )


def check_no_forbidden_claims(lesson: Lesson) -> CriterionResult:
    """Flag false claims, but not correct sentences that *deny* them.

    The first version of this check failed the reference lesson, because a good
    lesson says "RAG never retrains the model" -- and a naive blocklist reads
    that as the very claim it is warning against. A checker that rejects correct
    content is worse than no checker, so every match is tested for negation in
    the clause leading up to it before it is reported.
    """
    text = lesson.prose()
    for claim in FORBIDDEN_CLAIMS:
        for match in claim.pattern.finditer(text):
            if claim.negation_sensitive and _is_negated(text, match.start(), match.end()):
                continue
            return _result(
                "no_forbidden_claims",
                False,
                f"blocklisted claim '{claim.id}': {claim.description}",
                evidence=_excerpt(text, match.start(), match.end()),
                remediation=(
                    "Remove this claim. RAG searches documents at question time "
                    "and adds the found text to the prompt. It never changes the "
                    "model itself."
                ),
            )
    return _result(
        "no_forbidden_claims",
        True,
        f"none of {len(FORBIDDEN_CLAIMS)} blocklisted claim patterns matched "
        "outside a negated clause.",
    )


def check_jargon_has_glossary(lesson: Lesson) -> CriterionResult:
    body = lesson.teaching_prose()
    glossary_terms = {entry.term.strip().lower() for entry in lesson.glossary}

    used = [
        term
        for term, pattern in WATCHED_TERMS.items()
        if re.search(pattern, body, re.IGNORECASE)
    ]
    undefined = [term for term in used if not _glossary_covers(term, glossary_terms)]
    if undefined:
        first = undefined[0]
        match = re.search(WATCHED_TERMS[first], body, re.IGNORECASE)
        return _result(
            "jargon_has_glossary",
            False,
            "technical term(s) used without a glossary entry: "
            + ", ".join(sorted(undefined)),
            evidence=_excerpt(body, match.start(), match.end()) if match else None,
            remediation=(
                "Add a glossary entry in everyday words for: "
                + ", ".join(sorted(undefined))
                + "."
            ),
        )

    # A definition that needs its own definition is not a definition.
    for entry in lesson.glossary:
        meaning = entry.plain_meaning.lower()
        offenders = [j for j in JARGON_IN_DEFINITIONS if re.search(rf"\b{j}\b", meaning)]
        # "vector" is allowed only if the glossary also defines it plainly.
        offenders = [
            j
            for j in offenders
            if not _glossary_covers(j, glossary_terms - {entry.term.lower()})
        ]
        if offenders:
            return _result(
                "jargon_has_glossary",
                False,
                f"glossary entry {entry.term!r} explains one term using another "
                f"unexplained term: {', '.join(offenders)}",
                evidence=entry.plain_meaning[:200],
                remediation=(
                    f"Rewrite the definition of {entry.term!r} using only everyday "
                    "words a 12th-grade student knows."
                ),
            )

    return _result(
        "jargon_has_glossary",
        True,
        f"{len(used)} watched term(s) used, all covered by the glossary.",
    )


def check_sentence_length(lesson: Lesson) -> CriterionResult:
    sentences = _sentences(lesson.teaching_prose())
    if not sentences:
        return _result(
            "sentence_length", False, "no sentences found", remediation="Write the lesson."
        )

    lengths = [len(_WORD.findall(s)) for s in sentences]
    lengths = [n for n in lengths if n > 0]
    if not lengths:
        return _result(
            "sentence_length", False, "no words found", remediation="Write the lesson."
        )

    mean = sum(lengths) / len(lengths)
    long_sentences = [n for n in lengths if n > LONG_SENTENCE_WORDS]
    long_ratio = len(long_sentences) / len(lengths)

    if mean > MAX_MEAN_SENTENCE_WORDS or long_ratio > MAX_LONG_SENTENCE_RATIO:
        worst = max(sentences, key=lambda s: len(_WORD.findall(s)))
        return _result(
            "sentence_length",
            False,
            f"mean sentence length {mean:.1f} words (limit {MAX_MEAN_SENTENCE_WORDS}); "
            f"{long_ratio:.0%} of sentences exceed {LONG_SENTENCE_WORDS} words "
            f"(limit {MAX_LONG_SENTENCE_RATIO:.0%})",
            evidence=worst[:250],
            remediation="Split long sentences. Aim for under 18 words each.",
        )
    return _result(
        "sentence_length",
        True,
        f"mean {mean:.1f} words per sentence; {long_ratio:.0%} long sentences.",
    )


def check_vocabulary_simplicity(lesson: Lesson) -> CriterionResult:
    words = _WORD.findall(lesson.teaching_prose())
    if not words:
        return _result("vocabulary_simplicity", False, "no words found")
    long_words = [w for w in words if len(w) > LONG_WORD_CHARS]
    ratio = len(long_words) / len(words)
    if ratio > MAX_LONG_WORD_RATIO:
        return _result(
            "vocabulary_simplicity",
            False,
            f"{ratio:.0%} of words exceed {LONG_WORD_CHARS} characters "
            f"(limit {MAX_LONG_WORD_RATIO:.0%})",
            evidence=", ".join(sorted(set(long_words))[:10]),
            remediation="Replace long words with shorter everyday words.",
        )
    return _result("vocabulary_simplicity", True, f"{ratio:.0%} long words, within limit.")


#: Registry consumed by the evaluator. Keyed by criterion id so a rubric entry
#: without an implementation is caught by a test rather than silently skipped.
DETERMINISTIC_CHECKS: dict[str, CheckFn] = {
    "structure_complete": check_structure_complete,
    "has_worked_example": check_has_worked_example,
    "states_limitations": check_states_limitations,
    "has_recap": check_has_recap,
    "covers_core_concepts": check_covers_core_concepts,
    "no_forbidden_claims": check_no_forbidden_claims,
    "jargon_has_glossary": check_jargon_has_glossary,
    "sentence_length": check_sentence_length,
    "vocabulary_simplicity": check_vocabulary_simplicity,
}


def run_deterministic_checks(lesson: Lesson) -> list[CriterionResult]:
    """Run every deterministic check. Order is stable for reproducible reports."""
    return [check(lesson) for check in DETERMINISTIC_CHECKS.values()]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _glossary_covers(term: str, glossary_terms: set[str]) -> bool:
    """Is `term` defined in the glossary, allowing for singular/plural wording?"""
    needle = term.lower().rstrip("s")
    for entry in glossary_terms:
        normalised = entry.lower().rstrip("s")
        if needle == normalised or needle in normalised or normalised in needle:
            return True
    return False


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


#: Markers that invert a claim. "RAG never retrains the model" is the *correct*
#: statement, and must not be reported as the error it denies.
_NEGATIONS = re.compile(
    r"\b(not|never|no|n't|cannot|can't|don't|doesn't|didn't|won't|without|"
    r"nor|neither|avoid|unlike|rather than|instead of|does the opposite)\b",
    re.IGNORECASE,
)


def _is_negated(text: str, match_start: int, match_end: int, lookback: int = 220) -> bool:
    """Does a negation govern the claim spanning `match_start`..`match_end`?

    The window is the clause leading up to the match *plus the match itself*.
    Both halves matter: "It is not true that RAG retrains it" puts the negation
    before the match, while "RAG never retrains the model" puts it between the
    subject and the verb, i.e. inside the match. The first version of this check
    only looked backwards and therefore still failed the reference lesson.

    The lookback is bounded and stops at a sentence boundary, so a negation
    three sentences earlier cannot excuse a false claim.
    """
    window_start = max(0, match_start - lookback)
    prefix = text[window_start:match_start]

    boundary = max(
        prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"), prefix.rfind("\n")
    )
    if boundary != -1:
        prefix = prefix[boundary + 1 :]

    return bool(_NEGATIONS.search(prefix + text[match_start:match_end]))


def _excerpt(text: str, start: int, end: int, window: int = 90) -> str:
    left = max(0, start - window)
    right = min(len(text), end + window)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return f"{prefix}{text[left:right].strip()}{suffix}"
