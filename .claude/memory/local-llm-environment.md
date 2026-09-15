---
name: local-llm-environment
description: "Environment quirks on this machine - Ollama must be started by hand, global pip is permission-denied so use .venv, and the .env belongs to a different project."
metadata: 
  node_type: memory
  type: project
  originSessionId: af24cbb6-4f0a-4e73-bdcd-5c24d4f435ec
  modified: 2026-09-15T18:38:51.020Z
---

Three things about this machine that cost time if rediscovered:

**Ollama is not running by default.** `ollama list` hangs rather than failing
when the daemon is down. Start it explicitly in the background first:
`"/c/Users/anura/AppData/Local/Programs/Ollama/ollama.exe" serve`, then poll
`http://localhost:11434/api/version` until it answers. It does **not** survive a
session restart.

**Global pip installs fail.** `python -m pip install` into `C:\Python312`
returns `[Errno 13] Permission denied` on Scripts/. Use the project venv at
`.venv/` (`./.venv/Scripts/python.exe`). The system Python is 3.12.5.

**The `.env` at the repo root belongs to a different project** - a chatbot with
Postgres, an admin session key and OCR settings. It is shared workspace
configuration, not this project's. Two consequences: settings must use
`extra="ignore"` and an `SECS_` prefix to coexist with it, and it must stay
gitignored (it holds real secrets).

Useful local models: `qwen3.5:latest` (~8B, best quality, slow - ~2min for a
1200-word lesson), `mistral:latest` (faster, weaker), `llama3.2:latest` (3B,
fast but factually unreliable). Ollama 0.32.1 supports JSON-Schema-constrained
decoding via `format` and reproducible output via `options.seed`.

Related: [[genai-takehome-content-system]]
