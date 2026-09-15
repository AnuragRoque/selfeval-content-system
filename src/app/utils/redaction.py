"""Secret redaction for logs and persisted traces.

Invariant #8: secrets never enter logs.

Two layers, because either alone is easy to defeat:

1. A value-based scrub. At start-up we snapshot every environment variable that
   looks secret and replace its literal value wherever it appears.
2. A pattern-based scrub for things we could not have snapshotted -- bearer
   tokens, `sk-...` keys, `password=...` pairs in text the LLM produced or that
   arrived from a database row.
"""

from __future__ import annotations

import os
import re

#: Environment variable names whose *values* must never be printed.
_SECRET_NAME_PATTERN = re.compile(
    r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.IGNORECASE
)

#: Shapes that look like secrets even when we never saw the variable.
_PATTERN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(sk|pk|api|key)[-_][A-Za-z0-9_\-]{12,}\b", re.IGNORECASE),
        "[REDACTED]",
    ),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-]{8,}"), r"\1 [REDACTED]"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*"
            r"[\"']?([^\s\"',;]{4,})[\"']?"
        ),
        r"\1=[REDACTED]",
    ),
)

_REDACTED = "[REDACTED]"
_MIN_SECRET_LEN = 6


def _collect_secret_values(env: dict[str, str] | None = None) -> tuple[str, ...]:
    source = env if env is not None else dict(os.environ)
    values = {
        value
        for name, value in source.items()
        if _SECRET_NAME_PATTERN.search(name) and len(value) >= _MIN_SECRET_LEN
    }
    # Longest first so an embedded shorter secret cannot leave a fragment behind.
    return tuple(sorted(values, key=len, reverse=True))


_SECRET_VALUES: tuple[str, ...] = _collect_secret_values()


def refresh_secret_values(env: dict[str, str] | None = None) -> None:
    """Re-snapshot secret values. Call after loading a new `.env`."""
    global _SECRET_VALUES
    _SECRET_VALUES = _collect_secret_values(env)


def redact(text: str) -> str:
    """Return `text` with known and suspected secrets replaced."""
    if not text:
        return text
    for secret in _SECRET_VALUES:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    for pattern, replacement in _PATTERN_RULES:
        text = pattern.sub(replacement, text)
    return text
