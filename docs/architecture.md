# Architecture

## The shape of the problem

Generating a lesson is easy. Knowing whether the lesson is *good enough to put
in front of a student who cannot tell when it is wrong* is the hard part, and it
is the part a language model cannot be trusted to answer about its own output.

So the lesson is not the product. The product is the quality-control system
around it, and the architecture reflects that: the generator is one node out of
eight, and it is the least interesting one.

## Layers

```
Layer 7  Presentation     rendering/console.py, rendering/markdown.py
Layer 6  Persistence      memory/repository.py, memory/schema.sql
Layer 5  Decision         evaluation/decision.py          <- deterministic
Layer 4  Evaluation       agents/evaluator.py, evaluation/*
Layer 3  Generation       agents/generator.py
Layer 2  Memory           memory/analytics.py, memory/sanitize.py
Layer 1  Input            config.py, models/learner.py, prompts/*
         ---------------------------------------------------------------
         Provider         llm/ (protocol + ollama + mock)
```

Dependencies point downward and inward. `graph.py` wires the layers together
and owns no logic of its own beyond routing.

Two rules are enforced by module boundaries rather than by discipline:

* **The generator never imports the rubric.** It cannot know what it is being
  graded on except through a rendered feedback brief.
* **The evaluator never returns a verdict.** Its output schema has no field in
  which "ship it" could be expressed. Shipping is computed in
  `evaluation/decision.py`, which imports no LLM code at all.

## The state machine

Generated from the compiled graph (`python -m app graph`), so it cannot drift
from the code:

```mermaid
graph TD;
    __start__([start]):::first
    load_memory(load_memory)
    generate(generate)
    evaluate(evaluate)
    decide(decide)
    persist_attempt(persist_attempt)
    build_feedback(build_feedback)
    ship(ship)
    reject(reject)
    __end__([end]):::last
    __start__ --> load_memory;
    load_memory --> generate;
    generate --> evaluate;
    evaluate --> decide;
    decide --> persist_attempt;
    persist_attempt -.->|all mandatory pass| ship;
    persist_attempt -.->|fail, budget remains| build_feedback;
    persist_attempt -.->|fail, budget spent| reject;
    build_feedback --> generate;
    ship --> __end__;
    reject --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

There is exactly one branch in the whole system, and it is a pure function of
recorded state (`route_after_persist` in `graph.py`).

### Node responsibilities

| Node | Does | Must not |
|---|---|---|
| `load_memory` | Derive advisory guidance from failure history | Fail the run; fabricate history |
| `generate` | Produce one validated `Lesson` | Evaluate, decide, or persist |
| `evaluate` | Judge the lesson per criterion | Modify the lesson; decide shipping |
| `decide` | Compute pass/fail, regressions, fixes | Call a model |
| `persist_attempt` | Write the attempt durably | Change the verdict |
| `build_feedback` | Build the delta brief; advance counters | Judge anything |
| `ship` / `reject` | Set a terminal status | Be reachable from anywhere but the branch |

### Why `persist_attempt` sits before the branch

If it sat inside the retry arm, a crash during regeneration would lose the
rejection that caused it. Failures are the primary data here, so they are
written before anything is allowed to act on them.

## Evaluation pipeline

```
Lesson
  |
  +-- deterministic checks  (9 criteria, pure functions, ~1ms, 0 model calls)
  |        |
  |        +-- any MANDATORY failure?  --> skip the judge entirely
  |                                        (verdict cannot change; saves 9 calls)
  |
  +-- LLM judge             (9 criteria, one isolated call each, in parallel)
           |
           +-- guard: status must parse to PASS or FAIL
           +-- guard: a PASS must quote the lesson
           +-- guard: the quotation must actually occur in the lesson
           |
  EvaluationReport { results[], unevaluated[] }
           |
  decision.aggregate()   <- pure function, no model
           |
  Decision { passed, mandatory_failures, unevaluated_mandatory,
             newly_fixed, regressions, unchanged_content }
```

`passed` is computed as: no mandatory criterion failed **and** no mandatory
criterion went unevaluated. The second half is what makes a broken judge fail
closed rather than fail open.

## Data flow across attempts

```
attempt 1 ── lesson v1 ──> report v1 ──> decision v1 ─┐
                                                       │ (rejected)
              feedback: MUST FIX / PRESERVE / RISKS <──┘
                    │
attempt 2 ── lesson v2 ──> report v2 ──> decision v2
                                            │
                              compares v2 against v1:
                                newly_fixed   = failed then, passes now
                                regressions   = passed then, fails now
```

Regression detection compares against the most recent attempt in which the
criterion was *actually evaluated*, not blindly against attempt 1 — otherwise a
criterion skipped on attempt 2 would produce a phantom regression on attempt 3.

## Memory

```
criterion_results (one row per criterion per attempt, status PASS|FAIL|UNEVALUATED)
        │
        ├── GROUP BY criterion_id, split by topic  ──> FailurePattern
        │                                              weight = 3*same + 1*cross + 0.5*fixed
        │
        ├── self-join on attempt_number+1          ──> successful corrections
        │
        └── top-K above the occurrence floor       ──> GuidanceBlock
                                                         │
                                          sanitised, capped, labelled ADVISORY
                                                         │
                                                  generator prompt
```

`UNEVALUATED` is a distinct status precisely so that skipped criteria never
inflate the failure statistics that drive guidance.

## Provider abstraction

```python
class LLMProvider(Protocol):
    name: str
    def complete_json(self, *, prompt, schema, model, temperature,
                      max_tokens, purpose) -> LLMResult: ...
```

One method, structured output only. Everything the system asks a model to do is
"read this, return this JSON shape". `llm/factory.py` maps a config string to an
implementation; adding Anthropic, OpenAI or Bedrock is one class and one line.

`purpose` (`"generate"`, `"evaluate:factual_accuracy"`) is what lets the mock
provider be scripted per call site and the trace attribute cost per phase.

## Observability

Every run writes `artifacts/<run-id>/`:

| File | Contents |
|---|---|
| `run-report.md` | Human artifact: lesson, every attempt, every failure, changes |
| `run.json` | Full `RunRecord`, machine-readable |
| `trace.jsonl` | One line per phase: duration, status, call counts |
| `run.log` | Full log, secrets redacted by a logging filter |
| `lesson.md` | The shipped lesson, written only when it shipped |

Plus a row in SQLite for the run, each attempt, each evaluation, each criterion
result, and each guidance note applied.

---

## Invariants

The properties the design rests on. Each is enforced in code at a named place
and pinned by a named test — an invariant nobody tests is a wish.

| # | Invariant | Enforced in | Test |
|---|---|---|---|
| 1 | The workflow always terminates | `decision.decide_next_step` + LangGraph `recursion_limit` | `test_policy_terminates_for_any_counter_value` |
| 2 | `retry_count` never exceeds `MAX_RETRIES` | `graph.node_build_feedback` (only writer) | `test_retry_count_never_exceeds_max_retries` |
| 3 | PASS requires every mandatory criterion to pass | `decision.aggregate` | `test_one_mandatory_failure_blocks_shipping` |
| 4 | An unevaluated mandatory criterion blocks shipping | `decision.aggregate` | `test_unevaluated_mandatory_criterion_blocks_shipping`, `test_silently_missing_criterion_blocks_shipping` |
| 5 | A failed attempt is persisted before regeneration | `graph` node order: `persist_attempt` precedes the branch | `test_failed_attempt_is_persisted_before_the_retry` |
| 6 | Final state always has a terminal status and a reason | `graph.node_ship` / `node_reject` | `test_terminal_status_is_always_set` |
| 7 | Memory failure degrades, never fabricates | `analytics.derive_guidance` | `test_memory_failure_degrades_and_never_fabricates`, `test_degraded_memory_is_declared_in_the_prompt` |
| 8 | Evaluator output must satisfy the schema | `evaluator._judge_one` | `test_judge_returning_garbage_status_is_treated_as_unevaluated` |
| 9 | A PASS must quote text that exists in the lesson | `evaluator._judge_one` + `evaluation.evidence` | `test_pass_with_invented_evidence_is_discarded` |
| 10 | Secrets never enter logs or artifacts | `utils.redaction` as a logging **filter** | `test_secrets_never_reach_the_run_artifact` |
| 11 | A rejected lesson cannot be marked shipped | `RunStatus.shipped` derives from `Decision.passed` | `test_rejected_run_is_never_marked_shipped` |
| 12 | The current rubric outranks historical guidance | `generator._render_guidance` + prompt ordering | `test_generator_prompt_ranks_rubric_above_history`, `test_retired_criteria_never_become_requirements` |
| 13 | The judge never sees generator state | `evaluator` receives only lesson + profile + criterion | `test_evaluator_never_sees_the_generator_prompt_or_retry_state` |
| 14 | The evaluator never modifies the lesson | `evaluate()` takes `Lesson`, returns a report | `test_evaluator_does_not_mutate_the_lesson` |
| 15 | Every rubric criterion has an implementation | `evaluator._assert_deterministic_coverage` | `test_every_deterministic_criterion_has_an_implementation` |
| 16 | The quality gate accepts known-good content | the rubric thresholds themselves | `test_reference_lesson_passes_every_mandatory_deterministic_check` |

Invariant 16 is the one most easily forgotten, and the one that has already been
violated in this project: the first forbidden-claims checker rejected the
reference lesson because a correct lesson says *"RAG never retrains the model"*.
A gate that argues with correct content fails silently — everything still runs,
it just rejects good work. See [design-decisions.md](design-decisions.md#10-the-forbidden-claims-blocklist-and-the-bug-it-caused).
