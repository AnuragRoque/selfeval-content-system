---
name: genai-takehome-content-system
description: "This repo is a take-home assignment for a GenAI Engineer (Content Systems) role, judged on the quality-control system rather than the lesson it produces."
metadata: 
  node_type: memory
  type: project
  originSessionId: af24cbb6-4f0a-4e73-bdcd-5c24d4f435ec
  modified: 2026-09-15T18:38:35.425Z
---

The repository in `20 temp LLM/` is a **take-home assignment submission** for a
GenAI Engineer - Content Systems role, started 2025-09-15. It is not a product.

What that changes about how to work on it:

- The deliverable is judged by a skeptical interviewer reading the code, plus a
  **15-20 minute Loom walkthrough**. Explainability and demo legibility are
  first-class requirements, not polish.
- The brief's stated first principle: *the lesson is not the product; the
  quality-control system around it is*. A beautiful lesson with a weak evaluator
  scores worse than a simple lesson with a robust generate/evaluate/regenerate
  pipeline.
- The brief explicitly forbids several things that would otherwise be reasonable
  defaults: vague scoring (1-10), uncontrolled retry loops, "memory" that is
  written but never read, and claiming self-evolution for mere log storage.
- Demo flow is designed around four acts: explain architecture, happy path,
  deliberate fault injection, engineering depth.

The original brief is in `plan.txt` at the repo root (gitignored - it is the
internal instruction set, not part of the submission).

Related: [[local-llm-environment]]
