# Evaluation: how good is the quality gate?

A system that checks its own work is only as trustworthy as the check. This
document reports what the check actually does, including where it is wrong.

The short version: **the deterministic half is reliable and tested; the LLM half
is the weakest component in the system, and its agreement with human labels is
well short of perfect.** Everything below is measurement, not assertion.

---

## Two halves, two kinds of confidence

| | Deterministic half | LLM half |
|---|---|---|
| Criteria | 9 | 9 |
| Decided by | Pure functions | A language model |
| Repeatable | Exactly | Approximately |
| Cost | ~1ms, free | ~8–15s and one call each |
| Confidence | **Tested**: 55 assertions over known-good and known-bad fixtures | **Measured**: agreement rate on a labelled golden set |
| Catches | Specific, known errors | Classes of error requiring comprehension |
| Misses | Anything not explicitly encoded | Unpredictable |

This split is the central design bet: put every criterion that code can decide
into code, so the unreliable component has as little surface area as possible.

---

## The deterministic half

Nine criteria, all pure functions of the `Lesson` object, all unit-tested in
`tests/evaluator/test_deterministic_checks.py`.

**Strengths.** Zero variance, zero cost, and — because they are tested — a
*known* false-positive rate rather than an assumed one. They catch the exact
errors local models actually make, and they catch them every time.

**Weaknesses, stated concretely.**

- `no_forbidden_claims` is a blocklist. It will never catch a novel false claim.
  It catches the six errors we have seen, and nothing else.
- `covers_core_concepts` matches keyword families. A lesson can mention
  "retrieval" without explaining it and pass — which is precisely why
  `retrieval_explained` exists as a separate LLM criterion.
- `jargon_has_glossary` checks a fixed watch-list of sixteen terms. A term
  outside the list slips through.
- `sentence_length` uses a mean. A lesson of uniformly 23-word sentences passes,
  though it would be hard going for this reader.

None of these are hidden. They are the reason the LLM half exists.

### The bug that shaped this document

The first version of `no_forbidden_claims` **failed the reference lesson.**

A good lesson says *"RAG never retrains the model."* A naive blocklist reads
that as the claim it is warning against. The checker was arguing with correct
content — strictly worse than having no checker, because it would have forced
three regeneration attempts to remove a *true* statement.

Two separate defects were involved:

1. **No negation awareness.** Fixed by scanning the clause leading up to a match
   *plus the match itself* — "it is not true that RAG retrains it" puts the
   negation before the match, "RAG never retrains the model" puts it inside. The
   first attempt at this fix only looked backwards and still failed.
2. **A regex that matched its own correct case.**
   `\brag\b\s*(stands for)\s*(?!retrieval)` matches *"RAG stands for
   Retrieval-Augmented Generation"*, because `\s*` backtracks to zero width and
   the lookahead then inspects a space rather than the word. Fixed with a
   mandatory `[ \t]+`.

A third subtlety emerged from a test: *"With RAG the answer is never wrong"*
**contains** its negation, and is an overclaim rather than a denial. Negation
suppression therefore had to become per-claim, not global.

**The standing lesson**, and the most important test in the repository:

```python
def test_reference_lesson_passes_every_mandatory_deterministic_check(good_lesson):
    ...
```

A quality gate needs a test that it **accepts good content**, not only that it
rejects bad content. That direction is the one that fails silently.

---

## The LLM half: measured, not asserted

### Method

`scripts/judge_benchmark.py` runs the judge against a golden set of 27
(lesson, criterion, expected verdict) cases whose labels are decided by a human
and visible in the repository:

- **the reference lesson** — all 9 LLM criteria should PASS;
- **the weak lesson** — structurally complete, teaches badly: 2 should FAIL,
  1 should PASS;
- **each injected fault** — the criteria it targets should FAIL;
- **a control per fault** — a criterion the fault does *not* touch, which should
  still PASS.

The controls are what make the number meaningful. Without them, a judge that
failed everything would score perfectly on the failure cases.

```bash
python scripts/judge_benchmark.py --model qwen3.5:latest
```

### Results

Local models, 27 cases, seed fixed, temperature 0.

| Run | Model | Agreement | Recall (catches real problems) | Specificity (leaves good content alone) |
|---|---|---:|---:|---:|
| Baseline | `mistral:latest` | 67% (18/27) | 3/10 | 15/17 |
| Baseline | `qwen3.5:latest` | 74% (20/27) | 8/10 | 12/17 |
| + scoped reference, evidence check, `other_issues` | `qwen3.5:latest` | 78% (21/27) | 7/10 | 14/17 |
| **+ evidence required for PASS, assume-facts-checked** | **`qwen3.5:latest`** | **81% (22/27)** | **8/10** | **14/17** |

Reading that table:

- **`mistral` is not usable as the sole judge here.** It missed seven of ten
  real problems, frequently by *asserting* the lesson contained something it did
  not. It is the reason the default configuration uses `qwen3.5` as the judge.
- **The mitigations were worth it.** 74% → 81%, and the important part is
  *where*: false alarms dropped from 5 to 3 while recall held at 8/10. Reducing
  false alarms without losing recall is the hard direction.
- **The middle row's 7/10 recall is noise.** A ten-case denominator moves a full
  10% on one case. It should not be read as a regression, and the final run
  recovering to 8/10 supports that.

This is the measurement that drove the default model choice: the judge is
`qwen3.5:latest` because it measured best, and the generator is a *different*
model because a model judging its own output shows self-preference bias.

### Failure mode 1: fabricated evidence

The most alarming finding. Both models produced confident PASS verdicts citing
text the lesson does not contain:

> `[fault:missing_retrieval] retrieval_explained: expected FAIL, got PASS`
> *judge said: "The lesson explains how the retrieval step works by stating that
> when a question arrives, the system searches a collection of documents and
> picks the most relevant pieces."*

The lesson had every trace of retrieval scrubbed from it. The judge was
describing the **ground-truth fact sheet from earlier in its own prompt** and
reporting it as the lesson's content.

This is worse than a wrong verdict. It puts a quotation in the run record that a
reviewer cannot find in the lesson, which corrodes the audit trail the whole
system exists to produce.

**Three mitigations, in order of impact:**

1. **Scope the reference material** (`agents/evaluator.py::_reference_block`).
   The fact sheet now goes only to accuracy-category criteria. A judge assessing
   "motivation" no longer has a fluent, correct description of RAG sitting in
   its context to pattern-match against.
2. **Verify the quotation** (`evaluation/evidence.py`). Every `evidence` string
   is checked against the lesson — normalised, 5-gram containment, loose enough
   for re-wrapped whitespace and dropped articles, strict enough to catch
   invention. A **PASS** citing absent text is discarded as `UNEVALUATED`, which
   *blocks* rather than ships. A **FAIL** stands (the safe direction) but the
   fabricated quote is stripped so it cannot reach the regeneration feedback.
3. **Require evidence for a PASS.** A PASS asserts the lesson contains
   something. A judge that cannot point at it has guessed. FAIL is exempt —
   "the recap is missing" has nothing to quote.

Both guards are config flags (`verify_judge_evidence`,
`require_evidence_for_pass`), because a model that will not comply makes the
system unable to ship anything, and that trade-off depends on the model.

### Failure mode 2: criterion bleed

The largest single source of error, and it has one shape every time: the judge
notices a glaring **unrelated** problem and fails the criterion in front of it.

> `[fault:too_advanced/control] factual_accuracy: expected PASS, got FAIL`
> *judge said: "The lesson fails the factual accuracy criterion because its
> first section uses extremely dense, academic language…"*

That lesson is factually correct. It is unreadable — which is exactly what the
`sentence_length` criterion is for, and it caught it. The accuracy judge should
have passed it.

Bleed is dangerous because it *hides the real cause behind a wrong label*. The
generator is then told to fix accuracy when the problem is readability, and the
retry is wasted.

**Mitigations:**

- The prompt now **leads** with scope discipline instead of burying it.
- Non-accuracy criteria are explicitly told to *assume the facts have already
  been verified by a separate check that is running alongside you*.
- An **`other_issues` field** gives the observation somewhere to go. It is
  logged as telemetry and never acted on. Giving the model an outlet measurably
  reduced the bleed — the complaint no longer has to be expressed as a verdict.

### Failure mode 3: generous reading

Both judges passed the weak lesson's `example_quality`, which a human labels
FAIL: the example says *"Imagine some organisation…"* and never shows a real
question or a real answer.

> *judge said: "The worked example uses a specific, believable situation
> involving an organisation with internal documents…"*

An organisation with internal documents is the definition of unspecific. Local
judges are lenient about vagueness — they reward content that has the *shape* of
a correct answer.

No good mitigation found within this project. The honest answer is a reference
example in the prompt, or pairwise comparison against a known-good example
instead of absolute judgement.

**One label was also wrong.** The weak-lesson `motivation_clear` disagreement
was initially the fixture's fault, not the judge's: deleting the "problem"
section left section 1 still motivating, so the fixture did not match its own
label. The fixture was corrected. Adjusting a *label* to match a judge would be
dishonest; correcting a *fixture that did not implement its label* is not, and
the distinction is worth being explicit about.

---

## Overfitting: the caveat on every number above

The judge guards were tuned against **27 cases**. That is small. Prompt changes
validated on a set that size risk fitting the set rather than the problem.

The honest claim is: *these changes improved the measurement I have.* Not: *these
changes fixed the problem.*

The mitigations are more defensible than the numbers, because each addresses a
mechanism rather than a symptom — scoping the reference material removes the
*source* of the fabricated quotes; evidence verification is a deterministic
check that does not depend on the judge behaving well at all.

---

## Nondeterminism and drift

**Within a build**, `seed` + `temperature: 0` makes Ollama runs reproducible.
That is real reproducibility, and it is why the seed is persisted per run.

**Across builds it evaporates.** A model update, a different quantisation, or
different hardware changes verdicts. The system records enough to *detect* this
— every run stores the model name, seed, temperatures, rubric version and all
four prompt identities — but nothing prevents it.

The prompt identity is `<declared version>+<sha256[:8] of the body>` precisely
for this reason. If someone edits a prompt without bumping the version, two runs
recorded as "evaluator v1.3.0" would be silently incomparable. With the hash
appended, the drift is visible.

**What is not measured:** self-consistency. The benchmark supports `--repeats`,
but no multi-run variance figure is reported here because it was not gathered.
It should be, and the flag exists so that it can be.

---

## Known false positives and false negatives

**False positives** (good content rejected) — the expensive kind, because they
burn the retry budget on nothing:

- Criterion bleed, above. Reduced, not eliminated.
- `no_forbidden_claims` on unusual phrasings of a true negation. Negation
  handling is bounded to the clause and a 220-character lookback; a claim denied
  two sentences earlier would still be flagged.
- `sentence_length` on a lesson with legitimately long quoted material.

**False negatives** (bad content shipped) — the dangerous kind:

- Generous reading of vague examples, above.
- Any false claim not on the blocklist, if the LLM accuracy judge also misses it.
- A lesson that mentions every required concept keyword without explaining any
  of them, if the corresponding LLM criteria are lenient.
- Subtle internal contradictions across distant sections.

The architecture's answer to false negatives is defence in depth — several
criteria overlap on the most dangerous property (factual accuracy is checked by
both a blocklist and a judge) — not any single reliable check.

---

## Calibration

Not implemented. What it would take, honestly:

- A held-out labelled set an order of magnitude larger, drawn from real
  production rejections rather than hand-built fixtures.
- Per-criterion agreement rates, not one aggregate — `factual_accuracy` and
  `relatable_framing` almost certainly have very different reliability, and the
  aggregate hides that.
- Inter-annotator agreement among humans first. A judge cannot be held to a
  standard the labellers do not meet.
- Tracking agreement over time, so drift is visible as a trend.

---

## What production would add

Roughly in order of value per unit of effort:

1. **Human review sampling.** Sample shipped lessons, have a person label them,
   and use the labels to measure judge drift continuously. This is the only
   mechanism that detects the judge quietly getting worse.
2. **Reference answers.** For accuracy criteria, comparing against a known-good
   explanation is a far easier task than open-ended assessment, and local models
   are much better at comparison than at absolute judgement.
3. **Two judges, escalate on disagreement.** Cheap model first; a stronger model
   only where they disagree. Better accuracy *and* lower cost than a single
   strong judge on everything.
4. **Pairwise evaluation** for anything where ranking matters. Binary criteria
   are right for gating; they cannot choose among several passing drafts.
5. **An adversarial benchmark suite** grown from real failures. The fault
   injectors here are the seed of this — each one is a permanent regression test
   for a real error.
6. **Shadow evaluation for rubric changes.** Run a proposed rubric against
   historical lessons before promoting it, so the blast radius is known in
   advance.
7. **An appeals path.** When a human disagrees with a rejection, that
   disagreement is the highest-value training signal available, and it should be
   captured rather than resolved in a chat thread.

---

## Reproducing these numbers

```bash
ollama serve
python scripts/judge_benchmark.py --model qwen3.5:latest --concurrency 3
python scripts/judge_benchmark.py --model mistral:latest --concurrency 4
```

The script prints every disagreement with the judge's own stated reason, so the
failure modes above can be inspected rather than taken on trust.

The result is **not** asserted in CI. A threshold on a nondeterministic judge is
a flaky test, not a quality gate.
