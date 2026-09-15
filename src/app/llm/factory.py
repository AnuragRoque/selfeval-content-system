"""Provider selection.

The single place that maps a config string to a concrete backend. Adding a
provider (Anthropic, OpenAI, Bedrock, vLLM) means writing one class with a
`complete_json` method and adding one line to `_BUILDERS`. No caller changes.
"""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.ollama import OllamaProvider


def _build_ollama(settings: Settings) -> LLMProvider:
    return OllamaProvider(
        base_url=settings.ollama_base_url,
        seed=settings.seed,
        num_ctx=settings.num_ctx,
        timeout_seconds=settings.request_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        backoff_seconds=settings.llm_retry_backoff_seconds,
    )


def _build_mock(settings: Settings) -> LLMProvider:
    # Imported lazily: the offline scenario pulls in demo fixtures that the
    # production path has no reason to load.
    from app.demo.offline import build_offline_provider

    return build_offline_provider()


_BUILDERS: dict[str, Callable[[Settings], LLMProvider]] = {
    "ollama": _build_ollama,
    "mock": _build_mock,
}


def build_provider(settings: Settings) -> LLMProvider:
    try:
        builder = _BUILDERS[settings.provider]
    except KeyError:
        raise ValueError(
            f"unknown provider {settings.provider!r}; known providers: {sorted(_BUILDERS)}"
        ) from None
    return builder(settings)
