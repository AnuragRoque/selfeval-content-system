"""Versioned prompt registry.

Prompts are the most volatile part of an LLM system and the part least likely to
be under review. They live in files, not string literals, and every file carries
a declared version in front matter.

A prompt's persisted identity is ``<declared version>+<sha256[:8] of the body>``.
The hash matters: if someone edits a prompt and forgets to bump the version, two
runs recorded as "generator v1.2.0" would be incomparable. With the hash appended
the drift is visible in the run record.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_VERSION_LINE = re.compile(r"^version:\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Prompt:
    """A loaded prompt template."""

    name: str
    version: str
    body: str
    content_hash: str

    @property
    def identity(self) -> str:
        """What gets persisted with a run."""
        return f"{self.version}+{self.content_hash}"

    def render(self, **fields: str) -> str:
        """Substitute ``{{field}}`` placeholders.

        Deliberately not `str.format`: lesson prompts are full of literal JSON
        braces, and `format` would choke on every one of them.
        """
        out = self.body
        for key, value in fields.items():
            out = out.replace("{{" + key + "}}", value)
        leftover = re.findall(r"\{\{(\w+)\}\}", out)
        if leftover:
            raise KeyError(
                f"prompt {self.name!r} has unfilled placeholders: {sorted(set(leftover))}"
            )
        return out


@cache
def load_prompt(name: str) -> Prompt:
    """Load and parse ``<name>.md`` from this package."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(raw)
    if not match:
        raise ValueError(f"prompt {name!r} is missing `---` front matter with a version")

    version_match = _VERSION_LINE.search(match.group(1))
    if not version_match:
        raise ValueError(f"prompt {name!r} front matter has no `version:` line")

    body = raw[match.end() :].strip()
    content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    return Prompt(
        name=name,
        version=version_match.group(1),
        body=body,
        content_hash=content_hash,
    )


def prompt_versions() -> dict[str, str]:
    """Identity of every prompt, for the run record and `--versions`."""
    return {
        name: load_prompt(name).identity
        for name in sorted(p.stem for p in _PROMPT_DIR.glob("*.md"))
    }
