"""Best-effort JSON recovery from model output.

Even with server-side grammar constraints, models emit fenced blocks, leading
prose, trailing commas and smart quotes. Every repair here is *conservative*:
it only ever makes the text more likely to parse, and it never invents fields.
If recovery fails we raise and let the caller re-ask the model.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
#: Some models emit a <think>...</think> preamble even when asked not to.
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
#: Curly quotes that models emit where JSON requires ASCII ones. The
#: "ambiguous character" lint is suppressed because these exact characters
#: are the thing being translated.
_SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})  # noqa: RUF001


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in `text`.

    Raises:
        ValueError: if no strategy yields a JSON object.
    """
    if not text or not text.strip():
        raise ValueError("empty model output")

    for candidate in _candidates(text):
        parsed = _try_parse(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(
        f"no JSON object found in model output (first 200 chars: {text[:200]!r})"
    )


def _candidates(text: str) -> list[str]:
    """Progressively more aggressive views of the text, cheapest first."""
    cleaned = _THINK.sub("", text).strip()
    out: list[str] = [cleaned]

    fenced = _FENCE.search(cleaned)
    if fenced:
        out.append(fenced.group(1).strip())

    balanced = _balanced_object(cleaned)
    if balanced:
        out.append(balanced)

    return [c for c in out if c]


def _try_parse(candidate: str) -> Any:
    for transform in (
        lambda s: s,
        lambda s: s.translate(_SMART_QUOTES),
        lambda s: _TRAILING_COMMA.sub(r"\1", s.translate(_SMART_QUOTES)),
    ):
        try:
            return json.loads(transform(candidate))
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _balanced_object(text: str) -> str | None:
    """Slice out the first brace-balanced object, ignoring braces in strings."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
