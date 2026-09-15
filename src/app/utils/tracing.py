"""A tiny structured trace.

Not OpenTelemetry. Just enough to answer, after the fact: what phase ran, in
what order, for how long, with what outcome, and how many LLM calls it cost.
The trace is written next to the run artifact as newline-delimited JSON so it
can be grepped or loaded into a dataframe.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.utils.redaction import redact


@dataclass
class Span:
    """One timed phase."""

    phase: str
    attempt_number: int | None
    started_at: float
    duration_ms: int = 0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, run_id: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "phase": self.phase,
            "attempt": self.attempt_number,
            "status": self.status,
            "duration_ms": self.duration_ms,
            **self.attributes,
        }


class RunTrace:
    """Collects spans and counters for one run."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.spans: list[Span] = []
        self.counters: dict[str, int] = {}

    @contextmanager
    def span(
        self, phase: str, attempt_number: int | None = None, **attributes: Any
    ) -> Iterator[Span]:
        current = Span(
            phase=phase,
            attempt_number=attempt_number,
            started_at=time.monotonic(),
            attributes=dict(attributes),
        )
        self.spans.append(current)
        try:
            yield current
        except Exception as exc:  # pragma: no cover - re-raised immediately
            current.status = "ERROR"
            current.attributes["error"] = redact(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            current.duration_ms = int((time.monotonic() - current.started_at) * 1000)

    def increment(self, counter: str, amount: int = 1) -> None:
        self.counters[counter] = self.counters.get(counter, 0) + amount

    def total(self, counter: str) -> int:
        return self.counters.get(counter, 0)

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for span in self.spans:
                handle.write(
                    json.dumps(span.to_dict(self.run_id), ensure_ascii=False) + "\n"
                )
            handle.write(
                json.dumps(
                    {"run_id": self.run_id, "phase": "__counters__", **self.counters},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def summary_rows(self) -> list[tuple[str, str, str, str]]:
        """(phase, attempt, duration, status) rows for CLI display."""
        return [
            (
                span.phase,
                "-" if span.attempt_number is None else str(span.attempt_number),
                f"{span.duration_ms / 1000:.1f}s",
                span.status,
            )
            for span in self.spans
        ]
