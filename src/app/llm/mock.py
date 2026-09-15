"""Deterministic in-process provider.

Serves two jobs:

* the whole test suite runs against it, so `pytest` needs no API, no daemon and
  no network, and finishes in under a second;
* ``--provider mock`` gives a fully offline end-to-end demo.

Scripting model: responses are queued per *purpose*. `purpose` is the string the
caller passes to :meth:`complete_json` -- ``"generate"``, ``"evaluate:jargon_..."``
and so on. Lookup tries the exact purpose, then the part before ``":"``, then a
catch-all handler. A queued item may be a dict (returned as data), a string
(returned as raw text and parsed like a real response, useful for malformed-JSON
tests), or an exception instance (raised, useful for outage tests).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from app.llm.base import LLMError, LLMResult
from app.llm.json_utils import extract_json_object

#: What a script slot may hold.
ScriptItem = dict[str, Any] | str | BaseException

Handler = Callable[[str, dict[str, Any]], dict[str, Any]]


class MockProviderExhausted(LLMError):
    """The script ran out and no fallback handler was configured."""


class MockProvider:
    """A scriptable, offline LLM."""

    name = "mock"

    def __init__(
        self,
        script: dict[str, list[ScriptItem]] | None = None,
        *,
        fallback: Handler | None = None,
        latency_seconds: float = 0.0,
    ) -> None:
        self.script: dict[str, list[ScriptItem]] = {
            key: list(value) for key, value in (script or {}).items()
        }
        self.fallback = fallback
        self.latency_seconds = latency_seconds
        #: Every call, for assertions: (purpose, model, prompt).
        self.calls: list[tuple[str, str, str]] = []

    # -- scripting ----------------------------------------------------------

    def queue(self, purpose: str, *items: ScriptItem) -> MockProvider:
        self.script.setdefault(purpose, []).extend(items)
        return self

    def prompts_for(self, purpose_prefix: str) -> list[str]:
        return [
            prompt
            for purpose, _model, prompt in self.calls
            if purpose == purpose_prefix or purpose.startswith(f"{purpose_prefix}:")
        ]

    def call_count(self, purpose_prefix: str | None = None) -> int:
        if purpose_prefix is None:
            return len(self.calls)
        return len(self.prompts_for(purpose_prefix))

    # -- provider API -------------------------------------------------------

    def complete_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
        max_tokens: int,
        purpose: str = "",
    ) -> LLMResult:
        self.calls.append((purpose, model, prompt))
        if self.latency_seconds:
            time.sleep(self.latency_seconds)

        item = self._next_item(purpose)
        if item is None:
            if self.fallback is None:
                raise MockProviderExhausted(
                    f"mock script exhausted for purpose {purpose!r}"
                )
            data = self.fallback(purpose, {"prompt": prompt, "schema": schema})
            return self._result(data, model, purpose)

        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            # Parsed exactly like a real provider response, so malformed strings
            # exercise the same recovery path.
            data = extract_json_object(item)
            return self._result(data, model, purpose, raw=item)
        return self._result(item, model, purpose)

    # -- internals ----------------------------------------------------------

    def _next_item(self, purpose: str) -> ScriptItem | None:
        for key in (purpose, purpose.split(":", 1)[0], "*"):
            queue = self.script.get(key)
            if queue:
                return queue.pop(0)
        return None

    @staticmethod
    def _result(
        data: dict[str, Any], model: str, purpose: str, raw: str | None = None
    ) -> LLMResult:
        import json

        return LLMResult(
            data=data,
            raw_text=raw if raw is not None else json.dumps(data, ensure_ascii=False),
            model=model,
            calls=1,
            duration_ms=0,
            metadata={"purpose": purpose, "provider": "mock"},
        )
