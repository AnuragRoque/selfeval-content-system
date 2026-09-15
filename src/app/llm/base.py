"""Provider-independent LLM interface.

Nothing above this module knows that Ollama exists. Adding a provider means
implementing one method and registering it in `app.llm.factory`.

The interface is deliberately narrow -- one call, structured output only:

    complete_json(prompt, schema, ...) -> LLMResult

No chat history, no streaming, no tools. Everything this system asks a model to
do is "read this instruction, return this exact JSON shape". A wider interface
would be speculative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Base class for provider failures."""


class LLMTransportError(LLMError):
    """Network failure, timeout, or non-200 response. Usually retryable."""


class LLMEmptyResponseError(LLMError):
    """The provider returned success with no usable content."""


class LLMInvalidOutputError(LLMError):
    """The model returned content that is not valid JSON for the schema."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        #: Kept so the repair prompt can quote the model's own broken output.
        self.raw = raw


@dataclass(slots=True)
class LLMResult:
    """One completed call."""

    data: dict[str, Any]
    raw_text: str
    model: str
    #: Total provider calls consumed, including internal repair retries. This is
    #: the number the cost report uses.
    calls: int = 1
    duration_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """What the rest of the system may assume about a model backend."""

    name: str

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
        """Return JSON conforming to `schema`.

        Implementations must either return a parsed object or raise an
        :class:`LLMError` subclass. Returning partial or unvalidated data is a
        contract violation: callers rely on being able to trust `data` enough to
        hand it to a Pydantic model.
        """
        ...
