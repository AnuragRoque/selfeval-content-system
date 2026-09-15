"""Ollama provider.

Uses the stdlib HTTP client on purpose -- one POST to `/api/generate` does not
justify a dependency.

Two Ollama features carry real architectural weight here:

* ``format`` accepts a JSON Schema, which Ollama compiles into a decoding
  grammar. Invalid JSON becomes rare rather than merely recoverable.
* ``options.seed`` with ``temperature: 0`` makes generation reproducible for a
  fixed model build. That is what lets a reviewer re-run an old run and get the
  same lesson.
"""

from __future__ import annotations

import contextlib
import json
import time
import urllib.error
import urllib.request
from typing import Any

from app.llm.base import (
    LLMEmptyResponseError,
    LLMInvalidOutputError,
    LLMResult,
    LLMTransportError,
)
from app.llm.json_utils import extract_json_object
from app.utils.logging import get_logger

logger = get_logger(__name__)

_REPAIR_INSTRUCTION = (
    "\n\nYour previous reply was not valid JSON and was rejected.\n"
    "Reply again with ONE JSON object only. No prose, no markdown fence, "
    "no explanation. It must match the required schema exactly."
)


class OllamaProvider:
    """Calls a local Ollama daemon."""

    name = "ollama"

    def __init__(
        self,
        base_url: str,
        *,
        seed: int,
        num_ctx: int,
        timeout_seconds: int,
        max_attempts: int = 3,
        backoff_seconds: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max(1, max_attempts)
        self.backoff_seconds = backoff_seconds

    # -- public API ---------------------------------------------------------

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
        started = time.monotonic()
        calls = 0
        current_prompt = prompt
        last_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            calls += 1
            try:
                raw = self._post_generate(
                    prompt=current_prompt,
                    schema=schema,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except LLMTransportError as exc:
                last_error = exc
                logger.warning(
                    "llm transport error (%s attempt %d/%d): %s",
                    purpose or "call",
                    attempt,
                    self.max_attempts,
                    exc,
                )
                self._sleep(attempt)
                continue

            if not raw.strip():
                last_error = LLMEmptyResponseError(
                    f"{model} returned an empty response for {purpose or 'call'}"
                )
                logger.warning("llm empty response (%s attempt %d)", purpose, attempt)
                current_prompt = prompt + _REPAIR_INSTRUCTION
                self._sleep(attempt)
                continue

            try:
                data = extract_json_object(raw)
            except ValueError as exc:
                last_error = LLMInvalidOutputError(str(exc), raw=raw)
                logger.warning(
                    "llm invalid JSON (%s attempt %d/%d): %s",
                    purpose or "call",
                    attempt,
                    self.max_attempts,
                    exc,
                )
                current_prompt = prompt + _REPAIR_INSTRUCTION
                self._sleep(attempt)
                continue

            return LLMResult(
                data=data,
                raw_text=raw,
                model=model,
                calls=calls,
                duration_ms=int((time.monotonic() - started) * 1000),
                metadata={"purpose": purpose, "provider": self.name},
            )

        assert last_error is not None
        raise last_error

    def health_check(self) -> tuple[bool, str]:
        """Is the daemon reachable? Used by the CLI for a clear early error."""
        try:
            request = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read())
            names = [m.get("name", "") for m in payload.get("models", [])]
            return True, f"{len(names)} models available"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def available_models(self) -> list[str]:
        try:
            request = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read())
            return [m.get("name", "") for m in payload.get("models", [])]
        except Exception:
            return []

    # -- internals ----------------------------------------------------------

    def _post_generate(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "options": {
                "temperature": temperature,
                "seed": self.seed,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
            # Reasoning models otherwise spend the token budget thinking and
            # return an empty `response` field.
            "think": False,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = ""
            with contextlib.suppress(Exception):  # best effort: body may be gone
                detail = exc.read().decode("utf-8", "replace")[:300]
            # `think` is rejected by non-reasoning models on some builds.
            if "think" in detail.lower():
                body.pop("think", None)
                return self._post_generate_without_think(body)
            raise LLMTransportError(f"HTTP {exc.code} from Ollama: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMTransportError(
                f"cannot reach Ollama at {self.base_url}: {exc.reason}. "
                "Is `ollama serve` running?"
            ) from exc
        except TimeoutError as exc:
            raise LLMTransportError(
                f"Ollama timed out after {self.timeout_seconds}s"
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMTransportError(f"Ollama returned non-JSON envelope: {exc}") from exc

        return payload.get("response", "") or ""

    def _post_generate_without_think(self, body: dict[str, Any]) -> str:
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read())
        except Exception as exc:
            raise LLMTransportError(f"Ollama retry without `think` failed: {exc}") from exc
        return payload.get("response", "") or ""

    def _sleep(self, attempt: int) -> None:
        if attempt < self.max_attempts and self.backoff_seconds > 0:
            time.sleep(self.backoff_seconds * attempt)
