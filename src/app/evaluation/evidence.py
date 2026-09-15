"""Verifying that the judge quoted the lesson rather than imagining it.

Measured problem, not a hypothetical one. On the golden set, both local judges
produced confident PASS verdicts citing text the lesson does not contain -- in
several cases quoting the reference fact sheet that appears earlier in their own
prompt, and mistaking it for the lesson. A judge that hallucinates its evidence
is worse than no judge, because the run record then carries a quotation a
reviewer cannot find.

So every quotation is checked against the lesson. The check is a cheap
deterministic guard placed *around* the probabilistic component, which is the
same pattern as the rest of the evaluator: use code where code can decide.

Matching is deliberately loose. Models re-wrap whitespace, fix punctuation and
drop a leading article, and none of that is fabrication. A verdict is only
rejected when no reasonable span of the quotation appears in the lesson at all.
"""

from __future__ import annotations

import re

#: Quotations shorter than this are not worth checking: "you" appears in every
#: lesson, so a match would prove nothing either way.
MIN_VERIFIABLE_WORDS = 5

#: Length of the contiguous run of words that must appear verbatim.
NGRAM = 5

_NON_WORD = re.compile(r"[^a-z0-9]+")


def _normalise(text: str) -> str:
    return _NON_WORD.sub(" ", text.lower()).strip()


def evidence_is_grounded(evidence: str | None, lesson_text: str) -> bool:
    """Does `evidence` actually appear in `lesson_text`?

    Returns True when there is nothing meaningful to check (empty or very short
    evidence), so that "no quotation offered" is handled by prompt policy rather
    than silently treated as fabrication.
    """
    if not evidence or not evidence.strip():
        return True

    normalised_evidence = _normalise(evidence)
    words = normalised_evidence.split()
    if len(words) < MIN_VERIFIABLE_WORDS:
        return True

    normalised_lesson = _normalise(lesson_text)
    if normalised_evidence in normalised_lesson:
        return True

    for index in range(len(words) - NGRAM + 1):
        if " ".join(words[index : index + NGRAM]) in normalised_lesson:
            return True
    return False
