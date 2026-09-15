# Design decisions

Each entry: what was decided, why, what it costs, and what would change the
answer. Decisions that turned out to be wrong during development are recorded as
such rather than quietly rewritten.

---

## 1. The evaluator is a separate component from the generator

**Context.** The cheapest implementation is one prompt: "write a lesson, then
check your work and fix it." It is also the one that cannot be trusted.

**Options.**
1. Single self-critiquing prompt.
2. Two prompts, one model, shared conversation.
3. Two prompts, two models, no shared state. *(chosen)*

**Why.** A generator asked to grade itself grades its intent, not its output. It
knows what it *meant* by a sentence, so it reads the sentence as clear. Worse, a
single component has no auditable boundary: when it says "looks good", there is
nothing to inspect.

Separation here is structural, not stylistic:

* different models: `mistral` writes, `qwen3.5` judges. The judge was chosen
  by measurement, not preference -- it scored 81% agreement on the golden set
  against `mistral`'s 67% (docs/evaluation.md);
* the judge never receives the generator's prompt, the feedback brief, the
  previous lesson, or the retry count — enforced by a test that greps the judge
  prompts for those markers;
* the judge's output schema has no field capable of expressing "ship it".

**Cost.** Roughly 10x the model calls of a single-prompt design, and two model
loads in memory.

**What would change it.** Nothing at this scale. At high volume the judge moves
to a smaller distilled model, not back into the generator.

---

## 2. Binary criteria, never scores

**Context.** "Rate this lesson 1–10" is the default instinct.

**Why binary.** A score cannot be acted on. Told "6/10 on clarity", the
generator has no idea which sentence to change. Told "the word *embedding* is
used in section 2 and explained in section 5", it does. Scores also drift: the
same judge gives the same lesson 7 and then 8, and a threshold at 7.5 turns that
noise into a coin flip on shipping.

Binary forces the rubric author to state a real condition — and if a condition
cannot be stated crisply enough to decide PASS/FAIL, that is evidence the
criterion is not yet well defined.

**Cost.** Loses resolution. Two lessons that both pass are indistinguishable,
so the system cannot rank candidates or detect slow quality drift within the
passing band.

**What would change it.** Wanting to choose among several passing drafts. That
is a ranking problem, and pairwise comparison beats absolute scoring at it —
see [evaluation.md](evaluation.md).

---

## 3. Mandatory vs optional criteria

**Context.** The first rubric draft made everything blocking.

**Why the split.** Gating on taste destabilises the loop. An LLM judge will fail
"engaging tone" indefinitely, and the retry budget gets spent on subjectivity
instead of on facts. Two criteria (`vocabulary_simplicity`, `relatable_framing`)
are measured, recorded and reported, and can never block a ship or trigger a
retry.

**A bug this caused.** The rationale was originally written into the criterion's
`definition` field — which is fed verbatim to the judge. Telling a judge "this
one never blocks anything" is an invitation to shrug. The rationale now lives in
a code comment; the `definition` describes only the content property. Caught by
`test_evaluator_never_sees_the_generator_prompt_or_retry_state`.

---

## 4. Hybrid evaluation: deterministic checks first, then the judge

**Context.** Nine of the eighteen criteria are structural.

**Why.** Counting sections is not a job for a language model. Deterministic
checks are ~1ms, free, perfectly repeatable, and — crucially — *unit-testable*,
so that half of the quality gate has a measured false-positive rate. The LLM is
reserved for what genuinely requires reading comprehension.

Ordering them deterministic-first is also the single biggest cost lever: a
structurally broken lesson is rejected for **zero** judge calls, because one
mandatory FAIL already settles the verdict.

**Cost.** Regex checks are brittle and were the source of the worst bug in this
project (see #10). Skipping the judge also means a rejected lesson gets a
partial report — mitigated by recording those criteria as `UNEVALUATED` with the
reason `"skipped: ..."`, and by `--no-skip-llm-eval` for a complete report.

---

## 5. Deterministic aggregation: code decides, never the model

**Context.** It would be easy to ask the judge for an overall verdict.

**Why not.** The shipping decision is the one place in the system where a wrong
answer is unrecoverable, so it is the one place with no probability in it:

```python
passed = not mandatory_failures and not unevaluated_mandatory
```

The second clause is the important one. **Silence is not consent**: a mandatory
criterion that was not evaluated blocks shipping exactly like a failure. Without
it, a judge that crashes on every call would produce an empty failure list, and
an empty failure list looks like success.

**Tested.** `test_unevaluated_mandatory_criterion_blocks_shipping`,
`test_silently_missing_criterion_blocks_shipping`,
`test_unreachable_judge_never_ships`.

---

## 6. MAX_RETRIES = 2

**Context.** How many regenerations before giving up?

**Why 2.** Attempt 1 is the model's best unguided effort. Retry 1 is where
almost all the value is — specific, evidence-backed feedback on a specific
failure. Retry 2 catches the case where retry 1 fixed one thing and broke
another. Beyond that, observed behaviour is thrash: the model starts rewriting
wholesale and regressions outnumber fixes. Three lesson versions also bounds
worst-case latency at roughly 3 generations + 27 judge calls.

**Semantics, stated once to avoid off-by-one confusion.**

```
attempt 1 = initial generation   (retry_count 0)
attempt 2 = retry 1              (retry_count 1)
attempt 3 = retry 2              (retry_count 2)
max lesson versions = MAX_RETRIES + 1 = 3
```

**Termination argument.** `retry_count` starts at 0, increments by exactly one
per regeneration, is never reset, and `RETRY` is returned only while
`retry_count < max_retries`. Every other branch is terminal. A LangGraph
`recursion_limit` sits underneath as an independent backstop, so even a
corrupted counter cannot loop forever.

---

## 7. A stagnation guard on top of the retry budget

**Context.** Not in the brief; added after watching a weak model return
byte-identical content after being given feedback.

**Why.** A generator that ignores feedback will not start obeying it on attempt
3. Burning the budget to prove that wastes time and tokens. Two consecutive
identical lessons (by content hash) terminates the run early with an accurate
reason: `"generator returned identical content 2 times"`.

**Cost.** A generator that legitimately produces identical output for a
different reason would be stopped early. Acceptable: identical output after
corrective feedback is a failure regardless of cause.

---

## 8. Regression detection

**Context.** The failure mode the brief singles out: attempt 2 fixes jargon and
breaks accuracy. Naively that reads as progress — one criterion went green.

**Chosen approach.** For each criterion failing now, find the most recent
earlier attempt **in which it was actually evaluated**. If it passed there, it
is a regression: recorded on the decision, surfaced in the CLI, written to the
artifact, and fed forward as a `REGRESSION RISKS` section in the next brief.

**Why "most recent evaluated" rather than "attempt 1".** Because attempts can
skip the judge. Comparing blindly against attempt 1 would report a phantom
regression for any criterion that was skipped in between. Tested by
`test_skipped_criterion_does_not_create_a_phantom_regression`.

---

## 9. Delta-based feedback, not "try again"

**Context.** The simplest regeneration prompt is "that failed, do it again".

**Why not.** It discards everything the evaluator learned and invites a rewrite
from scratch, which is how a fix for one criterion breaks three others. The
brief handed to the generator has three parts:

* **MUST FIX** — each failed criterion, with the judge's reason, the offending
  excerpt, and a concrete remediation;
* **PRESERVE** — criteria that currently pass, named explicitly;
* **REGRESSION RISKS** — criteria a previous rewrite already broke.

Plus the previous lesson verbatim, with instructions to revise rather than
replace.

---

## 10. The forbidden-claims blocklist, and the bug it caused

**Context.** Some factual errors are frequent and specific enough to catch with
a regex: "RAG retrains the model", "RAG stands for Rapid Application Generator".
Both were produced by a local model during development — `llama3.2` opened its
very first lesson with *"RAG stands for Rapid Application Generator."*

**The bug.** The first implementation failed the **reference lesson**. A good
lesson says *"RAG never retrains the model"* — and a naive blocklist reads that
as the claim it is warning against. The checker was arguing with correct content,
which is worse than having no checker at all.

**The fix, in two parts.**

1. **Negation awareness.** Before reporting a match, scan the clause leading up
   to it *plus the match itself* for a negation. Both halves are needed: "it is
   not true that RAG retrains it" puts the negation before the match, while "RAG
   never retrains the model" puts it inside. The first fix only looked backwards
   and still failed the reference lesson.
2. **Per-claim, not global.** `"With RAG the answer is never wrong"` *contains*
   its negation — that is an overclaim, not a denial of one. So each claim
   carries a `negation_sensitive` flag, and the hallucination-elimination claim
   sets it `False`. Caught by a parametrised test, not by inspection.

A second, unrelated regex bug surfaced alongside it: `\brag\b\s*(stands for)\s*(?!retrieval)`
matches the *correct* expansion, because `\s*` backtracks to zero width and the
lookahead then inspects a space instead of the word. Fixed with mandatory
`[ \t]+`.

**Standing lesson.** `test_reference_lesson_passes_every_mandatory_deterministic_check`
now runs on every commit. A quality gate needs a test that it *accepts* good
content, not only that it rejects bad content.

---

## 11. Evidence grounding: checking that the judge quoted the lesson

**Context.** Not in the brief. Added because the judge benchmark showed it was
needed.

**The measured problem.** Both local judges produced confident PASS verdicts
citing text the lesson does not contain — in several cases quoting the ground
truth fact sheet from earlier in their own prompt and reporting it as the
lesson's content. A judge that hallucinates its evidence is worse than no judge,
because the run record then carries a quotation a reviewer cannot find.

**Three mitigations, in order of impact.**

1. **Scope the reference material.** The fact sheet now goes only to
   accuracy-category criteria. A judge assessing "motivation" no longer has a
   fluent description of RAG sitting in its context to pattern-match against.
2. **Verify the quotation.** Every `evidence` string is checked against the
   lesson (normalised, 5-gram containment — loose enough for re-wrapped
   whitespace, strict enough to catch invention). A **PASS** citing text that
   does not occur is discarded as `UNEVALUATED`, so it blocks rather than ships.
   A **FAIL** stands — it is the safe direction — but the fabricated quote is
   stripped so it cannot travel into the regeneration feedback.
3. **Require evidence for a PASS.** A PASS asserts the lesson contains
   something; a judge that cannot point at it has guessed. FAIL is exempt,
   because "the recap is missing" has nothing to quote.

**Cost.** Stricter judging means more `UNEVALUATED`, and `UNEVALUATED` blocks
shipping — so a non-compliant judge model can make the system unable to ship
anything. Both guards are config flags (`verify_judge_evidence`,
`require_evidence_for_pass`) precisely because that trade-off depends on the
model.

---

## 12. Criterion bleed, and the `other_issues` outlet

**Context.** The benchmark's control cases — a criterion the injected fault does
*not* touch, which should still pass — were the largest single source of judge
error. Every failure had the same shape: the judge noticed a glaring unrelated
problem and failed the criterion in front of it.

**Mitigations.**

* The prompt now leads with scope discipline rather than burying it.
* Non-accuracy criteria are explicitly told to *assume the facts have already
  been verified by a separate check*.
* An `other_issues` field gives the observation somewhere to go. It is logged as
  telemetry and never acted on. Giving the model an outlet measurably reduced
  the bleed — the complaint no longer has to be expressed as a verdict.

**Honest caveat.** These were tuned against a 27-case golden set. That is a
small set, and prompt changes validated on it risk overfitting to it. See
[evaluation.md](evaluation.md).

---

## 13. A curated knowledge brief instead of parametric memory

**Context.** The first generation test produced *"RAG stands for Rapid
Application Generator. It's a software tool that helps you build applications
quickly."* — confidently, in clean JSON.

**Decision.** Ground generation in a versioned, human-reviewed fact sheet
(`prompts/knowledge_brief.md`), and instruct the generator that the sheet
outranks its own knowledge.

**Why this is the right shape.** A content system should not rely on a model's
recall for facts it can be handed. The sheet is reviewable by a subject expert
who does not write Python, versioned like code, and it doubles as the ground
truth for the accuracy criteria.

**Cost.** Per-topic manual work. It does not scale to a thousand topics without
becoming a retrieval problem in its own right — which is the honest production
answer, and the joke of the assignment: the system that teaches RAG would use
RAG at scale.

---

## 14. LangGraph rather than a `while` loop

**Context.** The workflow is: generate, evaluate, decide, then loop or stop. A
`while` loop with three `if`s does this in forty lines.

**Why LangGraph anyway.**
* The branch becomes **data** — a routing function plus an explicit edge map —
  rather than control flow tangled with node bodies.
* Nodes take state and return a state delta, so each is testable in isolation
  with a hand-built dict. No mocking of a loop's internals.
* The topology is exportable: `python -m app graph` prints Mermaid generated
  from the compiled graph, so the architecture diagram in the docs cannot drift
  from the code. A hand-drawn diagram is a comment, and comments lie.
* `recursion_limit` is a termination backstop independent of my own counter.

**Honest accounting.** For *this* graph — one branch, one loop — a hand-rolled
loop would work fine, and LangGraph is worth it mainly for the generated diagram
and the node-level testability. The argument gets stronger with checkpointing,
human-in-the-loop approval, or parallel branches, none of which are here.

**Cost.** A dependency, plus a `TypedDict` state whose keys must all be declared
(including scratch values passed between nodes).

---

## 15. SQLite rather than a vector database

**Context.** "Memory" in a GenAI project often reflexively means embeddings.

**Why relational.** The questions asked of memory are *aggregations*, not
similarity searches: "which criteria fail most often for this topic", "how often
did feedback for this criterion produce a fix on the next attempt". Those are
`GROUP BY` and a self-join. A vector store answers "what is similar to this",
which is not a question this system asks.

Adding a vector DB would mean a service to run, embeddings to compute, and
approximate answers to questions that have exact ones.

**Schema shape.** `criterion_results` is normalised — one row per criterion per
attempt — so statistics are a query rather than a scan over JSON blobs. Full
JSON is stored alongside for faithful reconstruction, not for querying.

`status` is text, not a boolean, because it has three values: `PASS`, `FAIL`,
`UNEVALUATED`. Collapsing the third into `FAIL` would corrupt the very
statistics that drive guidance.

**What would change it.** Retrieving *similar past lessons* as few-shot
examples. That is genuine semantic search and would justify embeddings.

---

## 16. Self-evolution: what it is and what it is not

**What it does.** Counts criterion failures, weights them
(`3×same-topic + 1×cross-topic + 0.5×demonstrated-corrections`), takes the top 3
above an occurrence floor, and prepends a labelled advisory block to the
generator prompt. Guidance text comes from curated templates keyed by criterion
id, so the same history always yields the same guidance.

**What it is not.** Machine learning. No weights change, nothing is trained, and
it cannot discover a failure mode that is not already a rubric criterion.
Calling it "self-learning" would be dishonest. It is feedback-driven prompt
adaptation, and the README says so in those words.

**Safety rails, all tested.**
* An occurrence floor (default 2) — one unlucky run cannot rewrite the prompt.
* A cap of 3 notes — memory cannot grow into an unbounded prompt.
* Criteria not in the current rubric are dropped — stale history cannot become a
  requirement under a newer rubric version.
* The block is rendered under a header stating it is advisory and that the
  rubric **outranks** it.
* Excerpts are sanitised; anything resembling an injection is dropped entirely
  rather than scrubbed.

**Verified, not asserted.** `test_history_changes_the_next_generator_prompt`
runs the workflow twice and asserts run 2's prompt differs from run 1's *and*
contains the specific guidance derived from run 1's failures.

---

## 17. Memory failure degrades; it never fabricates

**Context.** The obvious `except: return []` turns a broken database into "no
recurring failures" — a statement the generator then acts on.

**Decision.** Every memory read path returns a `GuidanceBlock` with
`degraded=True` and the reason. The generator prompt renders that as an explicit
*"History could not be read for this run (…)"*. The generator is never handed a
fabricated clean slate.

---

## 18. Structured lessons, not Markdown blobs

**Why.** Against a blob, "is there a concrete worked example?" is a fuzzy
reading-comprehension task. Against a typed `WorkedExample` with a `steps` list,
it is `len(steps) >= 4` — free and exact. Structure moves work from the
expensive, unreliable half of the evaluator to the cheap, reliable half.

The glossary is the same trick applied to jargon: making it a first-class field
lets a deterministic check verify that every watched technical term used in the
body has a plain-word definition — including terms hidden in headings.

**Cost.** A more demanding output schema for the model, and a renderer to
maintain. Mitigated by JSON-Schema-constrained decoding plus a repair loop.

---

## 19. Ollama as the default provider

**Context.** The workspace `.env` already pointed at a local Ollama.

**Why it worked out well.** Local models are weak enough that the quality-control
system is genuinely load-bearing rather than decorative — the very first
generation was factually wrong. A pipeline that only looks useful with a
frontier model is not a pipeline that has been tested.

Ollama also supplies two things that matter architecturally: JSON-Schema
constrained decoding (`format`), and `seed` + `temperature: 0` for reproducible
runs.

**Provider independence.** Everything above `llm/` sees one method:
`complete_json(prompt, schema, model, temperature, max_tokens, purpose)`. Adding
Anthropic or OpenAI is one class and one line in `llm/factory.py`. No
speculative provider classes are shipped, because untested code is not a
capability.

---

## 20. `--provider mock` for an offline demo

**Decision.** A fully offline mode: fixtures for lessons, keyword heuristics for
judgements.

**Why.** A reviewer can run the entire pipeline with no daemon, no key and no
network, and get identical output every time. The whole test suite runs on the
same provider, which is why 200 tests finish in about a second.

**Honesty requirement.** Mock mode prints a banner saying no model is involved
and that it demonstrates the control system only. A demo mode that could be
mistaken for a real run would be a lie by omission.
