"""The rubric: what "good" means, stated testably.

Three deliberate choices, all of which the README defends:

**Binary, not scored.** A criterion is PASS or FAIL. "7/10" cannot be acted on:
the generator cannot be told to fix 3 points. A FAIL carries a reason, evidence
and a remediation, which *can* be acted on.

**Mandatory vs optional.** Only MANDATORY criteria block shipping. OPTIONAL
criteria are measured and reported but never trigger a retry. Without this split
the loop thrashes on taste -- an LLM judge will happily fail "engaging tone"
forever, and the retry budget gets burned on subjectivity instead of substance.

**Deterministic vs LLM.** A criterion is assigned to the cheapest mechanism that
can actually decide it. Counting sections is not a job for a language model.
Judging whether an analogy teaches is not a job for a regex.

The rubric is versioned. Changing any criterion requires bumping
:data:`RUBRIC_VERSION`, and the version is persisted on every evaluation, so
"this old run passed and the same lesson fails today" is always explainable.
"""

from __future__ import annotations

from app.models.evaluation import (
    Category,
    CheckKind,
    RubricCriterion,
    Severity,
)

#: Bump on ANY change to criteria below. Semver: major = criteria removed or
#: pass conditions tightened; minor = criteria added; patch = wording only.
RUBRIC_VERSION = "1.2.0"


# ---------------------------------------------------------------------------
# Deterministic criteria -- decided by app.evaluation.deterministic_checks
# ---------------------------------------------------------------------------

_DETERMINISTIC: tuple[RubricCriterion, ...] = (
    RubricCriterion(
        id="structure_complete",
        name="Lesson structure is complete",
        category=Category.COMPLETENESS,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "The lesson has enough substantive sections to teach the topic, and "
            "no section is a stub."
        ),
        pass_condition=(
            "At least 5 sections; every section body at least 40 words; "
            "total lesson at least 450 words."
        ),
        fail_examples=(
            "Three sections of two sentences each.",
            "A section whose body is only the heading repeated.",
        ),
    ),
    RubricCriterion(
        id="has_worked_example",
        name="Contains a concrete worked example",
        category=Category.TEACHING,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "A single end-to-end story a beginner can follow, with an explicit "
            "sequence of steps and a stated outcome."
        ),
        pass_condition=(
            "worked_example.scenario and .outcome are non-trivial and there are "
            "at least 4 steps."
        ),
        fail_examples=("An example with one step.", "'For example, RAG is useful.'"),
    ),
    RubricCriterion(
        id="states_limitations",
        name="States limitations",
        category=Category.COMPLETENESS,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition="The lesson tells the learner where the technique fails.",
        pass_condition="At least 2 limitations, each at least 5 words.",
        fail_examples=("No limitations section.", "'It has some limits.'"),
    ),
    RubricCriterion(
        id="has_recap",
        name="Ends with a recap",
        category=Category.TEACHING,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition="Key points are restated so the learner can self-check.",
        pass_condition="At least 3 key takeaways, each at least 4 words.",
        fail_examples=("No takeaways.", "One takeaway that repeats the title."),
    ),
    RubricCriterion(
        id="covers_core_concepts",
        name="Covers the required RAG concepts",
        category=Category.COMPLETENESS,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "Every concept the learning objective requires is present: what a "
            "language model is, the retrieval step, the augmentation step, the "
            "generation step, documents, chunks, embeddings and search."
        ),
        pass_condition="Every required concept family appears in the lesson text.",
        fail_examples=(
            "A lesson that explains retrieval but never mentions generation.",
            "A lesson that never mentions documents or chunks.",
        ),
    ),
    RubricCriterion(
        id="no_forbidden_claims",
        name="Free of known false claims",
        category=Category.ACCURACY,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "A blocklist of specific, high-frequency factual errors about RAG. "
            "These are errors we have seen models make; catching them with a "
            "regex is cheaper and more reliable than asking a judge."
        ),
        pass_condition="No blocklisted claim pattern matches the lesson text.",
        fail_examples=(
            "'RAG retrains the model on your documents.'",
            "'RAG stands for Rapid Application Generator.'",
            "'After RAG the model permanently remembers your files.'",
        ),
    ),
    RubricCriterion(
        id="jargon_has_glossary",
        name="Technical terms have plain-word definitions",
        category=Category.ACCESSIBILITY,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "Every technical term that appears anywhere in the lesson -- headings "
            "included -- has a glossary entry in everyday words."
        ),
        pass_condition=(
            "Each watched technical term used in the lesson body has a matching "
            "glossary entry whose explanation does not itself introduce new "
            "unexplained jargon."
        ),
        fail_examples=(
            "The body says 'vector database' and the glossary does not define it.",
            "Glossary entry: 'Embedding: a dense vector representation.'",
        ),
    ),
    RubricCriterion(
        id="sentence_length",
        name="Sentences are short enough to read",
        category=Category.ACCESSIBILITY,
        severity=Severity.MANDATORY,
        kind=CheckKind.DETERMINISTIC,
        definition=(
            "The reader studied in a non-English-medium school. Long sentences "
            "are the single biggest comprehension barrier."
        ),
        pass_condition=(
            "Mean sentence length at most 24 words, and at most 15% of sentences "
            "exceed 35 words."
        ),
        fail_examples=("A 60-word sentence chaining four clauses.",),
    ),
    RubricCriterion(
        id="vocabulary_simplicity",
        name="Vocabulary stays simple",
        category=Category.ACCESSIBILITY,
        severity=Severity.OPTIONAL,
        kind=CheckKind.DETERMINISTIC,
        # OPTIONAL: a useful signal, a poor gate. Some necessary words
        # ("information", "documents") are simply long.
        definition=(
            "The proportion of long words stays low enough for a reader with "
            "limited English vocabulary."
        ),
        pass_condition="At most 20% of words are longer than 10 characters.",
    ),
)


# ---------------------------------------------------------------------------
# LLM criteria -- genuinely semantic judgements
# ---------------------------------------------------------------------------

_LLM: tuple[RubricCriterion, ...] = (
    RubricCriterion(
        id="factual_accuracy",
        name="Factually correct about RAG",
        category=Category.ACCURACY,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "Every factual statement about AI models and RAG is true. In "
            "particular: RAG is Retrieval-Augmented Generation; it searches "
            "documents at question time and adds the found text to the prompt; "
            "it does NOT retrain, fine-tune or permanently change the model."
        ),
        pass_condition=(
            "No statement contradicts the authoritative facts, and nothing is "
            "misleading enough to teach the beginner something they must later "
            "unlearn."
        ),
        fail_examples=(
            "Says RAG updates or retrains the model's weights.",
            "Says the model 'learns' the documents permanently.",
            "Expands the acronym incorrectly.",
            "Says embeddings store the original words.",
        ),
        # A PASS here means "nothing is wrong", which has no quotation.
        quotable_on_pass=False,
    ),
    RubricCriterion(
        id="retrieval_explained",
        name="The retrieval step is explained",
        category=Category.ACCURACY,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "The learner can say what happens when a question arrives: the "
            "system searches a collection of documents and picks the most "
            "relevant pieces."
        ),
        pass_condition=(
            "Searching/matching the question against stored document pieces is "
            "described as a step, not merely named."
        ),
        fail_examples=(
            "'RAG retrieves information' with no account of how.",
            "Mentions embeddings but never says they are used to find matches.",
        ),
    ),
    RubricCriterion(
        id="generation_explained",
        name="The generation step is explained",
        category=Category.ACCURACY,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "The learner can say how the retrieved text reaches the model and "
            "what the model does with it: the found text is added to the "
            "question, and the model writes an answer using it."
        ),
        pass_condition="Both the hand-off and the model's use of the context are described.",
        fail_examples=(
            "The lesson stops after describing search.",
            "'Then the AI answers' with no mention of the retrieved text being used.",
        ),
    ),
    RubricCriterion(
        id="jargon_explained_before_use",
        name="Terms are explained before they are used",
        category=Category.ACCESSIBILITY,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "Reading top to bottom, no technical term is used in a load-bearing "
            "way before the lesson has explained it in plain words."
        ),
        pass_condition=(
            "Every technical term is introduced with a plain-word explanation at "
            "or before its first meaningful use."
        ),
        fail_examples=(
            "Section 2 says 'we embed the chunks'; 'embedding' is explained in section 5.",
            "The word 'vector' is used and only ever defined using 'dimension'.",
        ),
        # A PASS means "no term was used before it was explained" -- an absence.
        quotable_on_pass=False,
    ),
    RubricCriterion(
        id="no_hidden_prerequisites",
        name="Self-contained for this learner",
        category=Category.SELF_CONTAINMENT,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "Understanding the lesson requires no knowledge the profile says the "
            "learner lacks: no programming, no APIs, no databases, no maths."
        ),
        pass_condition=(
            "A reader matching the profile can follow the whole lesson without "
            "looking anything up."
        ),
        fail_examples=(
            "'Call the embeddings API and pass the top-k results.'",
            "Assumes the reader knows what a database index is.",
        ),
        # A PASS means "nothing unexplained is assumed" -- an absence.
        quotable_on_pass=False,
    ),
    RubricCriterion(
        id="motivation_clear",
        name="Explains why RAG exists",
        category=Category.TEACHING,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "The lesson establishes the problem -- a model does not know private "
            "or recent information -- before presenting RAG as the answer."
        ),
        pass_condition="The motivating problem is stated before the solution.",
        fail_examples=("Opens with the RAG pipeline and never says why it is needed.",),
    ),
    RubricCriterion(
        id="example_quality",
        name="The example is concrete and correct",
        category=Category.TEACHING,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=(
            "The worked example uses a specific, believable situation, walks "
            "through the actual pipeline, and contains no factual errors of its "
            "own. Structural presence is checked deterministically; this "
            "criterion judges whether it teaches."
        ),
        pass_condition=(
            "The example is specific, maps onto the steps the lesson described, "
            "and is factually correct."
        ),
        fail_examples=(
            "'Imagine a company uses RAG. It works well.'",
            "An example whose steps contradict the pipeline described earlier.",
        ),
    ),
    RubricCriterion(
        id="internal_coherence",
        name="Internally consistent and progressive",
        category=Category.TEACHING,
        severity=Severity.MANDATORY,
        kind=CheckKind.LLM,
        definition=("Sections build on each other and no two statements contradict."),
        pass_condition="No contradictions; each section depends only on earlier ones.",
        fail_examples=(
            "Section 3 says the model is not changed; section 6 says it is updated.",
            "The recap introduces a concept the lesson never taught.",
        ),
        # A PASS means "no contradictions found" -- an absence.
        quotable_on_pass=False,
    ),
    RubricCriterion(
        id="relatable_framing",
        name="Framing is relatable for the audience",
        category=Category.TEACHING,
        severity=Severity.OPTIONAL,
        kind=CheckKind.LLM,
        # OPTIONAL by design: framing is a matter of taste, and gating on
        # taste makes the retry loop unstable. The rationale is deliberately
        # kept out of `definition`, which is fed verbatim to the judge -- a
        # judge told "this never blocks anything" has been invited to shrug.
        definition=(
            "Analogies and examples are drawn from ordinary life that this "
            "reader already knows, rather than from technology, finance or "
            "Western cultural references."
        ),
        pass_condition="At least one analogy grounded in everyday experience.",
    ),
)


ALL_CRITERIA: tuple[RubricCriterion, ...] = _DETERMINISTIC + _LLM

CRITERIA_BY_ID: dict[str, RubricCriterion] = {c.id: c for c in ALL_CRITERIA}


def get_criterion(criterion_id: str) -> RubricCriterion | None:
    return CRITERIA_BY_ID.get(criterion_id)


def deterministic_criteria() -> tuple[RubricCriterion, ...]:
    return tuple(c for c in ALL_CRITERIA if c.kind is CheckKind.DETERMINISTIC)


def llm_criteria() -> tuple[RubricCriterion, ...]:
    return tuple(c for c in ALL_CRITERIA if c.kind is CheckKind.LLM)


def mandatory_criteria() -> tuple[RubricCriterion, ...]:
    return tuple(c for c in ALL_CRITERIA if c.severity is Severity.MANDATORY)


def mandatory_ids() -> frozenset[str]:
    return frozenset(c.id for c in mandatory_criteria())


def criterion_name(criterion_id: str) -> str:
    criterion = CRITERIA_BY_ID.get(criterion_id)
    return criterion.name if criterion else criterion_id


def rubric_summary() -> list[tuple[str, str, str, str, str]]:
    """(id, name, category, severity, kind) rows for docs and CLI."""
    return [
        (c.id, c.name, c.category.value, c.severity.value, c.kind.value)
        for c in ALL_CRITERIA
    ]
