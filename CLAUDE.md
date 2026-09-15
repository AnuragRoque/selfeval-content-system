# CLAUDE.md

Project instructions for Claude Code working in this repository.

## What this is

A self-evaluating lesson-content generation system. It writes a beginner lesson
on "Introduction to RAG", judges it with an independent quality gate, and
regenerates from structured feedback until it passes or the retry budget runs
out.

**The lesson is not the product. The quality-control system around it is.**
Optimise accordingly: a change that makes the gate more trustworthy beats a
change that makes the lesson prettier.

## Environment

```bash
./.venv/Scripts/python.exe -m pytest        # 200 tests, offline, ~1s
./.venv/Scripts/python.exe -m app run --provider mock
```

- Use the venv at `.venv/`. Global pip installs fail with a permissions error.
- Ollama is **not** running by default. Start it before any non-mock run:
  `"/c/Users/anura/AppData/Local/Programs/Ollama/ollama.exe" serve`, then poll
  `http://localhost:11434/api/version`.
- The `.env` at the repo root is shared with a different project in this
  workspace and contains real secrets. Never commit it, never print its values.
  Our settings are namespaced `SECS_` and tolerate unknown keys.

## Invariants — do not break these

These are the properties the whole design rests on. Each has tests.

1. **The workflow always terminates.** `retry_count` only increases and `RETRY`
   is returned only while `retry_count < max_retries`.
2. **`retry_count` never exceeds `MAX_RETRIES`.** Attempt 1 + 2 retries = 3
   lesson versions maximum.
3. **PASS requires every mandatory criterion to pass** *and* none to be left
   unevaluated. Silence is not consent.
4. **A failed attempt is persisted before regeneration.**
5. **Final state always carries a terminal status** and an accurate reason.
6. **Memory failure degrades, never fabricates.** A broken database must not
   look like a clean history.
7. **Evaluator output must satisfy the schema**; anything else is `UNEVALUATED`.
8. **Secrets never enter logs.** Redaction is a logging filter, not a call-site
   convention.
9. **A rejected lesson cannot be marked shipped by generation code.**
10. **The current rubric outranks historical guidance.**

## Architectural rules

- `agents/generator.py` writes lessons. It must not import the rubric, evaluate,
  decide, or persist.
- `agents/evaluator.py` judges lessons. It must never modify one, and its output
  schema must never gain a field capable of expressing an overall verdict.
- `evaluation/decision.py` is the only place the ship/no-ship decision is made.
  It must not import any LLM code.
- Nothing above `llm/` may know that Ollama exists.
- Adding a rubric criterion means: entry in `rubric.py`, an implementation (a
  function in `deterministic_checks.py` **or** LLM-judged), a guidance template
  in `analytics.py`, and a bump to `RUBRIC_VERSION`.
- Editing any file in `prompts/` means bumping its front-matter `version:`.

## When changing the quality gate

Run `pytest tests/evaluator` first. The most important test in the repository is
`test_reference_lesson_passes_every_mandatory_deterministic_check` — a gate that
rejects *correct* content is worse than no gate, and that failure mode is silent.
It has already happened once (see docs/design-decisions.md #10).

For changes to the LLM judge, measure rather than assert:

```bash
./.venv/Scripts/python.exe scripts/judge_benchmark.py --model qwen3.5:latest --concurrency 3
```

Takes ~10 minutes. Record the numbers in `docs/evaluation.md`, including the
cases it still gets wrong.

## Style

- Tests must stay offline. No test may need Ollama, a network, or a key, except
  those marked `@pytest.mark.live`.
- Do not claim a capability the repository does not demonstrate. In particular:
  the memory layer is *feedback-driven prompt adaptation*, not machine learning,
  and the docs say so deliberately.
- Bash heredocs containing Python have been unreliable here; prefer the Write
  and Edit tools for source files.

## Further reading

- `docs/architecture.md` — layers, state machine, data flow
- `docs/evaluation.md` — measured judge performance and its failure modes
- `docs/design-decisions.md` — why each choice was made, including mistakes
- `.claude/memory/` — session memory notes (mirrored from the user memory store)
