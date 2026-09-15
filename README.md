# Self-Evaluating Content System

A lesson generator that does not trust itself.

It writes a beginner lesson on **"Introduction to RAG"**, hands it to an
independent quality gate, and refuses to ship it until every mandatory criterion
passes — or gives up and says exactly why.

```
GENERATE → EVALUATE → FEEDBACK → REGENERATE → RE-EVALUATE → SHIP | REJECT
```

---

## The problem

The lesson is for a specific reader: someone who finished 12th grade in India,
studied in a non-English-medium school, reads English slowly, and knows nothing
about AI. They want to start an AI career.

That reader **cannot tell when the lesson is wrong.** That is the whole problem.
An adult engineer skims a bad explanation of RAG and moves on. This reader
memorises it.

So the interesting engineering is not "can a model write a lesson" — it can. It
is: *how do you know the thing it wrote is safe to hand over?*

This is not hypothetical. The first generation run during development opened
with:

> *"RAG stands for Rapid Application Generator. It's a software tool that helps
> you build applications quickly."*

Confidently. In clean, schema-valid JSON. That output is why this repository is
mostly quality control and only a little bit generation.

---

## Design principle

**The lesson is not the product. The quality-control system around it is.**

Three rules follow, and everything else is a consequence:

1. **The generator is untrusted.** It writes. It does not judge, does not decide,
   and never sees the rubric — only a rendered feedback brief.
2. **The evaluator cannot ship anything.** Its output schema has no field in
   which "good enough" could be expressed. It emits PASS/FAIL per criterion,
   with evidence.
3. **Code makes the decision.** `passed = no mandatory failure AND no mandatory
   criterion left unevaluated`. No model is asked whether to ship.

---

## "Is this agentic?"

Worth answering directly rather than hiding behind the word.

**It is not an agent in the tool-calling sense.** There is no model deciding
which tool to invoke, no open-ended action space, no model-authored plan. If
that is your definition, this is not an agent, and the design is deliberate.

**What it is:** an autonomous multi-step workflow with a control loop. It runs
unattended, makes a sequence of decisions, feeds its own output back into its own
input, terminates on its own, and persists enough state to change its future
behaviour. Nobody tells it to retry; it decides, from evidence it gathered
itself.

**The model is deliberately kept out of the control flow**, and that is the
central claim of the whole design:

| Decision | Who makes it |
|---|---|
| What the lesson says | the model |
| Whether each criterion is met | the model (for 9 of 18) and code (for the other 9) |
| **Whether the lesson ships** | **code** |
| **Whether to retry** | **code** |
| **When to stop** | **code** |
| What the retry is told to fix | code, from the model's own per-criterion judgements |

Letting a model decide "should we ship this?" or "should we try again?" would
make the system's safety properties probabilistic. Termination, fail-closed
behaviour and the retry bound would all become things you hope for rather than
things you can prove. Autonomy is in the loop; authority is in the code.

---

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
python -m pip install -e ".[dev]"

# No model, no network, no API key — the full pipeline on fixtures:
python -m app run --provider mock

# The real thing (needs `ollama serve`):
python -m app run --topic "Introduction to RAG"

# The deliberate-error demo:
python -m app run --demo-error factual_rag_retraining

pytest                                               # 210 tests, ~1s, offline
```

Exit code is `0` only when a lesson actually shipped, so CI can gate on it.

---

## Architecture

```mermaid
graph TD;
    START([start]) --> load_memory
    load_memory[load_memory<br/><i>historical failure patterns</i>] --> generate
    generate[generate<br/><i>writes a lesson</i>] --> evaluate
    evaluate[evaluate<br/><i>9 code checks + 9 judge calls</i>] --> decide
    decide[decide<br/><i>deterministic aggregation</i>] --> persist
    persist[persist_attempt<br/><i>durable, before any retry</i>]
    persist -.->|all mandatory pass| ship[ship]
    persist -.->|fail, budget remains| feedback[build_feedback<br/><i>FIX / PRESERVE / RISKS</i>]
    persist -.->|fail, budget spent| reject[reject]
    feedback --> generate
    ship --> END([end])
    reject --> END
```

The diagram above is hand-laid-out for readability; the *authoritative* one is
generated from the compiled graph:

```bash
python -m app graph        # prints Mermaid straight from LangGraph
```

Full detail: [docs/architecture.md](docs/architecture.md).

### Layers

| Layer | Module | Responsibility |
|---|---|---|
| Input | `config.py`, `models/learner.py`, `prompts/` | Topic, reader profile, versioned prompts |
| Memory | `memory/analytics.py`, `memory/sanitize.py` | Failure statistics → generation guidance |
| Generation | `agents/generator.py` | Writes lessons. Nothing else. |
| Evaluation | `agents/evaluator.py`, `evaluation/` | Judges lessons. Never edits them. |
| Decision | `evaluation/decision.py` | Pass/fail, regressions, retry policy. **No model.** |
| Persistence | `memory/repository.py` | SQLite: runs, attempts, every criterion result |
| Presentation | `rendering/` | CLI output, Markdown artifacts |

---

## The rubric

18 criteria across 5 categories. `python -m app rubric` prints the live table.

| Criterion | Category | Severity | Checked by |
|---|---|---|---|
| Lesson structure is complete | completeness | MANDATORY | code |
| Contains a concrete worked example | teaching | MANDATORY | code |
| States limitations | completeness | MANDATORY | code |
| Ends with a recap | teaching | MANDATORY | code |
| Covers the required RAG concepts | completeness | MANDATORY | code |
| Free of known false claims | accuracy | MANDATORY | code |
| Technical terms have plain-word definitions | accessibility | MANDATORY | code |
| Sentences are short enough to read | accessibility | MANDATORY | code |
| Vocabulary stays simple | accessibility | *optional* | code |
| Factually correct about RAG | accuracy | MANDATORY | LLM |
| The retrieval step is explained | accuracy | MANDATORY | LLM |
| The generation step is explained | accuracy | MANDATORY | LLM |
| Terms are explained before they are used | accessibility | MANDATORY | LLM |
| Self-contained for this learner | self-containment | MANDATORY | LLM |
| Explains why RAG exists | teaching | MANDATORY | LLM |
| The example is concrete and correct | teaching | MANDATORY | LLM |
| Internally consistent and progressive | teaching | MANDATORY | LLM |
| Framing is relatable for the audience | teaching | *optional* | LLM |

**Mandatory vs optional** exists so the loop does not thrash on taste. An LLM
judge will fail "engaging tone" forever; optional criteria are measured and
reported but can never block a ship or trigger a retry.

---

## Evaluation design

### Binary, never scored

Every criterion is PASS or FAIL. There is no `score` field in `CriterionResult` —
binary is enforced by the type, not by convention.

Why: **a score cannot be acted on.** "6/10 on clarity" tells the generator
nothing. "The word *embedding* is used in section 2 and explained in section 5"
tells it exactly what to change. Scores also drift — the same judge gives the
same lesson 7 then 8, and a threshold at 7.5 turns that noise into a coin flip.

Every FAIL carries four things: `reason`, `evidence` (a quotation from the
lesson), `remediation` (what to change), and the criterion's `pass_condition`.

### Hybrid validation

```
Lesson
  ├── 9 deterministic checks   pure functions, ~1ms, zero model calls
  │     └── any mandatory FAIL? → skip the judge entirely
  └── 9 LLM criteria           one isolated call each, run in parallel
```

Structure is checked by code; meaning is checked by a model. Counting sections
is not a job for a language model, and judging whether an analogy teaches is not
a job for a regex.

Deterministic-first is also the biggest cost lever in the system: a structurally
broken lesson is rejected for **zero** judge calls, because one mandatory FAIL
already settles the verdict.

### The deterministic decision

```python
passed = not mandatory_failures and not unevaluated_mandatory
```

The second clause is the one that matters. **Silence is not consent.** A
mandatory criterion that could not be evaluated blocks shipping exactly like a
failure. Without it, a judge that crashes on every call produces an empty
failure list — and an empty failure list looks like success.

Consequence: if the judge is unreachable, the run terminates as
`REJECTED_EVALUATOR_UNAVAILABLE`. The system fails closed. It will never ship
content nobody checked.

### Guards around the judge

The judge is the least trustworthy component, so it is wrapped in deterministic
checks the same way the lesson is. Each of these was added in response to a
*measured* behaviour on the golden set, not a hypothetical one:

| Guard | What it stops |
|---|---|
| Status must parse to PASS/FAIL | `"mostly fine"` becoming a pass |
| A PASS must quote the lesson | Approving without checking |
| The quotation must occur in the lesson | Fabricated evidence (this happened, repeatedly) |
| Fact sheet only for accuracy criteria | The judge quoting its own prompt as the lesson |
| `other_issues` outlet field | Criterion bleed — failing A because it noticed B |
| Unknown criterion ids dropped | A judge inventing criteria |

Honest numbers on how well the judge does, including where it is still wrong:
[docs/evaluation.md](docs/evaluation.md).

---

## Retry strategy

```
attempt 1 = initial generation   (retry_count 0)
attempt 2 = retry 1              (retry_count 1)
attempt 3 = retry 2              (retry_count 2)

MAX_RETRIES = 2  →  at most 3 lesson versions
```

**Why 2:** attempt 1 is the unguided effort; retry 1 is where nearly all the
value is (specific, evidence-backed feedback); retry 2 catches the case where
retry 1 fixed one thing and broke another. Beyond that the observed behaviour is
thrash — the model rewrites wholesale and regressions outnumber fixes.

**Why it always terminates:** `retry_count` starts at 0, increments by exactly
one per regeneration, is never reset, and `RETRY` is returned only while
`retry_count < max_retries`. Every other branch is terminal. A LangGraph
`recursion_limit` sits underneath as an independent backstop.

There is also a **stagnation guard**: two byte-identical lessons in a row ends
the run early. A generator that ignores feedback will not start obeying it on
attempt 3.

---

## Regression handling

The failure mode that makes naive retry loops dangerous:

```
Attempt 1:  PASS accuracy, flow, example     FAIL jargon
Attempt 2:  PASS jargon                      FAIL accuracy   ← NOT progress
```

One criterion went green, so a naive system reports improvement. It is not
improvement — a previously correct lesson is now factually wrong.

The system compares each attempt against **the most recent attempt in which that
criterion was actually evaluated** (not blindly against attempt 1 — attempts can
skip the judge, which would produce phantom regressions). Regressions are:

- recorded on the `Decision`,
- printed in the CLI with a `!` marker,
- written into the run artifact,
- and fed forward as a **REGRESSION RISKS** section in the next feedback brief.

### Delta-based feedback

The regeneration brief is not "that failed, try again". It has three parts:

```
## MUST FIX
1. Free of known false claims  [id: no_forbidden_claims]
   REQUIREMENT:    No blocklisted claim pattern matches the lesson text.
   WHY IT FAILED:  blocklisted claim 'rag_retrains_model'
   OFFENDING TEXT: "RAG retrains the language model every time the user asks..."
   HOW TO FIX:     Remove this claim. RAG searches documents at question time...

## PRESERVE (these already pass; keep them passing)
- Lesson structure is complete
- Contains a concrete worked example
  ...

## REGRESSION RISKS (already broken once by a rewrite)
- 'Factually correct about RAG' passed on attempt 1 and broke on attempt 2...
```

Plus the previous lesson verbatim, with instructions to **revise, not replace**.

---

## Memory

SQLite. Five tables: `runs`, `attempts`, `evaluations`, `criterion_results`,
`guidance_applications`.

`criterion_results` stores one row per criterion per attempt with status
`PASS | FAIL | UNEVALUATED`. The third value is why the column is text and not a
boolean — "we could not check" is not "it failed", and conflating them would
corrupt the statistics that drive guidance.

```bash
python -m app memory        # what the system has learned so far
python -m app show <run-id> # replay any past run
```

**Why SQLite and not a vector database:** the questions asked of memory are
aggregations, not similarity searches. "Which criteria fail most often for this
topic" is a `GROUP BY`. "How often did feedback for this criterion produce a fix
on the next attempt" is a self-join. A vector store answers "what is similar to
this" — a question this system never asks.

---

## Self-evolution

**What it actually does:**

```
failure counts  →  weight = 3×same-topic + 1×cross-topic + 0.5×fixed-on-retry
                →  top 3 above an occurrence floor
                →  curated instruction text per criterion
                →  advisory block in the generator prompt
```

**What it is not:** machine learning. No weights change, nothing is trained, and
it cannot discover a failure mode that is not already a rubric criterion.
Guidance text comes from curated templates keyed by criterion id, so the same
history always produces the same guidance. It is **feedback-driven prompt
adaptation**, and calling it anything grander would be dishonest.

**Proof that it does something** — `tests/persistence/test_memory.py` runs the
workflow twice and asserts run 2's generator prompt *differs from run 1's* and
contains the specific guidance derived from run 1's failures:

```python
assert "No recurring failures recorded yet" in baseline_prompt
assert "Derived from" in informed_prompt
assert "Introduce each term with" in informed_prompt
assert "seen 3x" in informed_prompt
```

**Safety rails** (all tested):

- occurrence floor — one unlucky run cannot rewrite the prompt;
- capped at 3 notes — memory cannot grow into an unbounded prompt;
- criteria absent from the current rubric are dropped — stale history cannot
  become a hidden requirement;
- rendered under a header stating it is **advisory** and that the rubric
  **outranks** it;
- excerpts sanitised — anything resembling a prompt injection is dropped
  entirely rather than scrubbed;
- memory failure produces an explicitly **degraded** block. The generator is
  told "history could not be read". It is never handed a fabricated clean slate.

---

## Prompt and rubric versioning

Every prompt lives in a file with declared front-matter version, and its
persisted identity is `<version>+<sha256[:8] of the body>`:

```bash
$ python -m app versions
{
  "app": "1.0.0",
  "rubric": "1.1.0",
  "prompts": {
    "evaluator":       "1.3.0+...",
    "generator":       "1.2.0+...",
    "knowledge_brief": "1.0.0+...",
    "regeneration":    "1.1.0+..."
  }
}
```

The hash matters: if someone edits a prompt and forgets to bump the version, two
runs recorded as "generator v1.2.0" would be incomparable. With the hash
appended, the drift is visible in the run record.

Every run persists app version, rubric version, all four prompt identities, both
model names, and the settings fingerprint (seed, temperatures, context size,
retry budget). Two runs that differ can always be explained by diffing those
columns — which is the whole point of `python -m app show <run-id>`.

---

## Model abstraction

```python
class LLMProvider(Protocol):
    name: str
    def complete_json(self, *, prompt, schema, model, temperature,
                      max_tokens, purpose) -> LLMResult: ...
```

One method, structured output only. Nothing above `llm/` knows Ollama exists.
Adding Anthropic, OpenAI or Bedrock is one class and one line in
`llm/factory.py`. No speculative provider classes are shipped — untested code is
not a capability.

Two shipped implementations:

- **`ollama`** — local. Uses JSON-Schema-constrained decoding (`format`) and
  `seed` + `temperature: 0` for reproducible runs.
- **`mock`** — fully offline, deterministic. Powers the entire test suite.

The generator and evaluator are deliberately **different models**. A model
judging its own output shows measurable self-preference bias.

---

## Testing

```bash
pytest                      # 210 tests, offline, ~1 second
pytest tests/evaluator      # the quality gate's own test suite
pytest -m live              # the judge benchmark (needs Ollama)
```

| Suite | Count | What it proves |
|---|---:|---|
| `tests/unit` | 95 | Models, rubric integrity, retry policy, decision aggregation, prompt versioning, redaction, JSON recovery |
| `tests/evaluator` | 55 | The quality gate against known-good and known-bad content, plus the judge guards |
| `tests/integration` | 18 | The four workflow shapes and the invariants |
| `tests/persistence` | 15 | write → close → reopen → retrieve; memory really changes behaviour |
| `tests/adversarial` | 29 | Deliberate attacks on every component |

**The evaluator has its own test suite** — that is what makes this auditable
rather than magical. The most important test in the repository is not that the
gate rejects bad lessons; it is that it *accepts good ones*:

```python
def test_reference_lesson_passes_every_mandatory_deterministic_check(good_lesson):
    """The regression test for a bug that shipped a checker which argued with
    correct content."""
```

That test exists because the first version of the forbidden-claims checker
**failed the reference lesson**. A good lesson says *"RAG never retrains the
model"* — and a naive blocklist reads that as the claim it is warning against.
A quality gate that rejects correct content is worse than no gate at all.

No test requires an API key, a daemon, or a network.

---

## Deliberate error demo

```bash
python -m app faults                                  # list them
python -m app run --demo-error factual_rag_retraining # the headline one
```

Attempt 1's lesson is replaced with a corrupted fixture containing:

> *"RAG retrains the language model every time the user asks a question. The
> model is fine-tuned on your documents, so it permanently remembers them."*

Byte-identical on every machine, every time — a demo that waits for a model to
make a mistake is a gamble, not a demo. Attempt 2 onward is a **real**
generation driven by **real** feedback, so the repair is genuine even though the
failure was staged.

| Fault | Kind | Must be caught by |
|---|---|---|
| `factual_rag_retraining` | content | `no_forbidden_claims` |
| `wrong_acronym` | content | `no_forbidden_claims` |
| `unexplained_jargon` | content | `jargon_has_glossary` |
| `missing_example` | content | `has_worked_example` |
| `missing_retrieval` | content | `covers_core_concepts` |
| `contradictory` | content | `no_forbidden_claims` |
| `too_advanced` | content | `sentence_length` |
| `generator_empty` | infra | robustness path |
| `generator_malformed` | infra | robustness path |
| `evaluator_malformed` | infra | must fail closed |
| `evaluator_unavailable` | infra | must fail closed |

Every fault declares which criteria must catch it, and
`test_injected_content_faults_are_detected` asserts the claim. That turns "our
evaluator works" from a sentence in a README into a test.

`too_advanced` is the interesting one: the lesson is *factually correct* and
still rejected, because correctness alone does not make content safe for this
reader.

---

## Example output

```
───────────────────── SELF-EVALUATING CONTENT SYSTEM ─────────────────────
       Topic  Introduction to RAG
     Learner  12th-grade India beginner, limited English, no AI background
      Run ID  run-a011fdc23a
   Generator  mistral:latest (writes)
   Evaluator  qwen3.5:latest (judges, independent)
      Rubric  1.1.0
Retry budget  2 retries (max 3 lesson versions)

Historical guidance loaded: 2 pattern(s) from 4 previous run(s)
   - Unexplained jargon is a frequent cause of rejection...
   - Examples have been judged too vague...

Attempt 1 (initial generation) ───────────────────────────────────────────
  Generated: 1113 words, hash 613468e61ddf4040
  Evaluated: 16 passed, 2 failed
  RESULT: REJECTED
    ✗ The example is concrete and correct  (example_quality)
    ✗ Explains why RAG exists  (motivation_clear)

  Feedback for attempt 2: 2 item(s) to fix, 16 criteria to preserve
    → The example is concrete and correct
    → Explains why RAG exists

Attempt 2 (retry 1) ──────────────────────────────────────────────────────
  Generated: 1233 words, hash f0b5359cd0cb7c0b
  Evaluated: 18 passed, 0 failed
  RESULT: PASSED
    + Fixed since last attempt: The example is concrete and correct,
      Explains why RAG exists

                   Criterion results by attempt
┌─────────────────────────────────────────────┬─────┬──────┬──────┬──────┐
│ Criterion                                   │ Sev │ By   │  A1  │  A2  │
├─────────────────────────────────────────────┼─────┼──────┼──────┼──────┤
│ Lesson structure is complete                │ M   │ code │ PASS │ PASS │
│ Free of known false claims                  │ M   │ code │ PASS │ PASS │
│ Technical terms have plain-word definitions │ M   │ code │ PASS │ PASS │
│ Factually correct about RAG                 │ M   │ LLM  │ PASS │ PASS │
│ Explains why RAG exists                     │ M   │ LLM  │ FAIL │ PASS │
│ The example is concrete and correct         │ M   │ LLM  │ FAIL │ PASS │
└─────────────────────────────────────────────┴─────┴──────┴──────┴──────┘
M = mandatory (blocks shipping)   opt = optional signal   -- = not evaluated

Attempt 1 failure detail
  ✗ Explains why RAG exists
      reason: The lesson presents the RAG pipeline without first establishing
              why a model cannot answer from private or recent information.
      fix:    Open with the problem: the model has not read your documents
              and will invent an answer.

───────────────────────────────────────────────────────────────────────────
FINAL STATUS: READY TO SHIP
all mandatory criteria passed

   Attempts  2 of 3 allowed
  LLM calls  20
  Wall time  214.3s
   Artifact  artifacts/run-a011fdc23a/run-report.md
```

Worked examples of both outcomes: [examples/](examples/).

---

## Observability

Every run writes `artifacts/<run-id>/`:

| File | Contents |
|---|---|
| `run-report.md` | Human artifact: lesson, every attempt, every failure, what changed |
| `run.json` | Full `RunRecord`, machine-readable |
| `trace.jsonl` | One line per phase: duration, status, call counts |
| `run.log` | Full log |
| `lesson.md` | The shipped lesson — written **only** when it shipped |

Secrets are scrubbed by a logging **filter**, not by convention at call sites,
so a careless `logger.info(payload)` anywhere in the codebase cannot leak a key.
Two layers: a snapshot of every environment value whose name looks secret, plus
pattern rules for bearer tokens and `key=` pairs in model-generated text.

---

## Cost and latency

Per run, worst case (3 attempts, nothing skipped):

```
3 generations           +  27 judge calls  =  30 model calls
```

Measured on this hardware: ~60–120s per generation (mistral, ~900 words),
~8–15s per judge call, run with concurrency 4.

Levers already implemented:

- **Deterministic checks first.** A structurally broken lesson costs **zero**
  judge calls. This is the largest single saving.
- **Smaller judge than author.** The judge answers one narrow question per call.
- **Parallel criterion evaluation** (`--eval-concurrency`).
- **Stagnation guard** — stops paying for retries that cannot help.
- **Bounded lesson size**, because the evaluator prompt embeds the whole lesson.

Not implemented, and honest about why:

- **Caching.** The knowledge brief and rubric are identical across calls and are
  prime candidates for prefix caching. Ollama does not expose it the way hosted
  APIs do.
- **Model routing.** Cheap model first, escalate to a stronger judge only on
  disagreement.
- **Batched criteria.** One call for several criteria trades reliability for
  cost; isolation was chosen deliberately (see below).
- **Prompt compression.** The judge currently receives the whole lesson for each
  criterion. Section-scoped criteria could receive only the relevant part.

---

## Trade-offs

Full reasoning in [docs/design-decisions.md](docs/design-decisions.md). Short
version:

**Why LangGraph and not a `while` loop?** For *this* graph — one branch, one
loop — a hand-rolled loop would genuinely work. LangGraph earns its place on
three things: the branch becomes data rather than control flow, each node is
testable in isolation with a hand-built state dict, and the topology is
exportable so the architecture diagram is *generated from the code* and cannot
drift. The argument would be much stronger with checkpointing or human-in-the-loop
approval, neither of which is here.

**Why SQLite and not a vector DB?** The questions are aggregations, not
similarity searches. Adding embeddings would mean a service to run and
approximate answers to questions that have exact ones. A vector DB becomes
correct the moment the system wants to retrieve *similar past lessons* as
few-shot examples.

**Why one judge call per criterion?** Isolation. A strong opinion about one
property leaks into the judgement of another when they share a call — measured
as the single largest source of judge error (see evaluation.md). The cost is
9 calls instead of 1.

**Why a curated fact sheet instead of the model's knowledge?** Because of the
"Rapid Application Generator" incident. Facts come from a versioned,
human-reviewed file that outranks the model's memory. It does not scale to a
thousand topics without becoming a retrieval problem — which is the joke: the
system that teaches RAG would use RAG at scale.

**Why structured lessons and not Markdown?** Against a blob, "is there a
concrete worked example?" is fuzzy reading comprehension. Against a typed
`WorkedExample`, it is `len(steps) >= 4` — free and exact. Structure moves work
from the expensive, unreliable half of the evaluator to the cheap, reliable half.

---

## Limitations

Stated plainly, because a system that claims to check its own work should be
honest about where the checking is weak.

1. **The LLM judge is the weakest component.** Measured agreement with human
   labels on a 27-case golden set is well short of perfect, and both false
   positives and false negatives occur. Numbers, failure modes and the specific
   cases it gets wrong: [docs/evaluation.md](docs/evaluation.md).

2. **The judge guards were tuned on 27 cases.** That is a small set, and prompt
   changes validated against it risk overfitting to it. The honest statement is
   "this improved the measurement I have", not "this fixed the problem".

3. **Deterministic checks are shallow by construction.** They catch *specific*
   errors we have seen, not classes of error. `no_forbidden_claims` will never
   catch a novel false claim, and `covers_core_concepts` matches keyword families
   — a lesson could mention "retrieval" without explaining it and still pass that
   particular check (which is exactly why `retrieval_explained` exists as a
   separate LLM criterion).

4. **Self-evolution cannot discover new failure modes.** It can only re-rank
   criteria that already exist in the rubric. A recurring problem nobody wrote a
   criterion for stays invisible forever.

5. **Reproducibility is bounded by the model.** Seed plus temperature 0 gives
   reproducible runs for a fixed model build. A model update, a different
   quantisation, or different hardware breaks it. The run record captures enough
   to *detect* that, not to prevent it.

6. **Only one topic is genuinely supported.** The knowledge brief and the
   `covers_core_concepts` concept families are RAG-specific. Another topic runs,
   but with a much weaker accuracy gate.

7. **Prompt-injection defence is a mitigation, not a solution.** Memory excerpts
   are sanitised and guidance sits in a labelled advisory block ranked below the
   rubric. Against a determined attacker with control of lesson content, that is
   not sufficient — it is proportionate to a threat model where the attacker is
   our own weak model.

8. **No human-in-the-loop.** A lesson that passes every criterion ships without
   a person reading it. In production that would be wrong, and the fix is
   sampling, not more automation.

---

## Production evolution

What changes at real scale, in rough priority order:

**Evaluation quality first.** Sample shipped lessons for human review and use the
labels to measure judge drift over time; add reference answers for accuracy
criteria; run two judge models and escalate only on disagreement; replace
absolute judgement with pairwise comparison for anything where ranking matters.
Grow the golden set from 27 cases to a few hundred, drawn from real production
failures rather than fixtures.

**Cost.** Prefix-cache the rubric and fact sheet; route to a small judge first
and escalate; scope each criterion to the sections it can apply to instead of
sending the whole lesson nine times.

**Content operations.** The knowledge brief becomes a retrieval problem: a
curated corpus with an approval workflow, so subject-matter experts change facts
without touching code. Rubric changes get a shadow-evaluation mode — re-run the
new rubric against historical lessons before promoting it.

**Observability.** The `trace.jsonl` becomes real spans. The dashboard that
matters: pass rate on attempt 1, regression rate on retries, per-criterion
failure trend, judge–human agreement, and cost per shipped lesson. An alert on
"criterion X's failure rate changed sharply" catches both a generator regression
and a judge drifting — and the run's prompt/rubric versions tell you which.

**Safety.** Human review sampling, an appeals path when a human disagrees with a
rejection, and a kill switch that pins the rubric and prompt versions during an
incident.

---

## Repository map

```
src/app/
├── main.py                     CLI: run, rubric, graph, faults, memory, show
├── config.py                   Typed settings; nothing else reads os.environ
├── graph.py                    ★ The state machine
├── agents/
│   ├── generator.py            Writes lessons. Nothing else.
│   └── evaluator.py            ★ Judges lessons. Never edits them.
├── evaluation/
│   ├── rubric.py               ★ 18 criteria, versioned
│   ├── deterministic_checks.py ★ The cheap, testable half of the gate
│   ├── decision.py             ★ Pass/fail + retry policy. No model.
│   ├── evidence.py             Anti-hallucination guard on the judge
│   └── feedback.py             Delta briefs: FIX / PRESERVE / RISKS
├── memory/
│   ├── repository.py           SQLite persistence
│   ├── analytics.py            ★ Failure patterns → generation guidance
│   ├── sanitize.py             Injection defence on recalled text
│   └── schema.sql              Five tables
├── models/                     Pydantic contracts
├── prompts/                    ★ Versioned prompt files + fact sheet
├── demo/
│   ├── fault_injection.py      ★ Deterministic faults
│   ├── fixtures.py             The reference lesson
│   └── offline.py              The mock provider's scenario
├── llm/                        Provider protocol, Ollama, mock
├── rendering/                  Console + Markdown
└── utils/                      Logging, redaction, tracing

tests/           unit · evaluator · integration · persistence · adversarial
docs/            architecture.md · evaluation.md · design-decisions.md
examples/        successful_run.md · rejected_run.md
scripts/         judge_benchmark.py
```

★ = the files worth reading first.

---

## Configuration

Everything has a safe default; `.env` is optional. See
[.env.example](.env.example).

```bash
--provider ollama|mock        # mock runs fully offline
--generator-model NAME
--evaluator-model NAME
--max-retries N               # default 2
--seed N                      # reproducibility
--demo-error FAULT
--no-memory                   # isolate a run
--no-skip-llm-eval            # complete report, higher cost
--eval-concurrency N
--show-trace
--print-lesson
```
