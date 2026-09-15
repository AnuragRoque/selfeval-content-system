"""Configuration.

All tunables live here, are typed, and are persisted with every run so that an
old run can be reproduced. Nothing in the codebase reads `os.environ` directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Repository root. Used to resolve relative data/artifact paths so the system
#: behaves the same regardless of the shell's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment and `.env`.

    The `.env` in this workspace is shared with other projects, so
    `extra="ignore"` is required and our own keys are namespaced `SECS_`.
    A couple of fields also accept the pre-existing unprefixed names
    (`OLLAMA_BASE_URL`, `DEFAULT_GENERATION_MODEL`) so the shared file works
    without edits.
    """

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="SECS_",
        extra="ignore",
        case_sensitive=False,
        # Required. Declaring a `validation_alias` otherwise makes the field name
        # itself unusable as an init key, so `Settings(generator_model=...)` was
        # silently ignored and the `.env` value won -- which meant every
        # `--generator-model` flag did nothing. Caught by running the CLI and
        # reading the banner, not by any test; there is now a test.
        populate_by_name=True,
    )

    # ---- provider ---------------------------------------------------------
    provider: Literal["ollama", "mock"] = "ollama"
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices(
            "ollama_base_url", "SECS_OLLAMA_BASE_URL", "OLLAMA_BASE_URL"
        ),
    )
    #: A different model family from the evaluator, deliberately: a model judging
    #: its own output shows self-preference bias.
    #:
    #: Only `SECS_GENERATOR_MODEL` is read. An earlier version also accepted the
    #: unprefixed `DEFAULT_GENERATION_MODEL` so the shared `.env` in this
    #: workspace would work untouched -- but that let a *different* project's
    #: model choice silently decide ours, and the CLI banner was the only clue.
    #: Which model writes the lesson is a quality decision; it does not get to
    #: arrive by accident.
    generator_model: str = "mistral:latest"
    #: `qwen3.5` is the default judge because it measured best on the golden set
    #: (81% agreement vs `mistral`'s 67%). See docs/evaluation.md.
    evaluator_model: str = "qwen3.5:latest"

    # ---- determinism ------------------------------------------------------
    seed: int = 17
    generator_temperature: float = 0.3
    evaluator_temperature: float = 0.0
    num_ctx: int = 8192
    generator_num_predict: int = 4096
    evaluator_num_predict: int = 512

    # ---- reliability ------------------------------------------------------
    request_timeout_seconds: int = 600
    #: Attempts per *single* LLM call (transport error or unparseable output),
    #: distinct from workflow retries.
    llm_max_attempts: int = 3
    llm_retry_backoff_seconds: float = 1.5

    # ---- workflow policy --------------------------------------------------
    #: attempt 1 (initial) + max_retries regenerations = max_retries + 1 lessons.
    max_retries: int = 2
    eval_concurrency: int = 4
    #: Skip the LLM judge when deterministic mandatory checks already failed.
    #: Pure cost control: the verdict cannot change, since one FAIL is enough.
    skip_llm_eval_on_deterministic_failure: bool = True
    #: Check that the judge's quotation actually occurs in the lesson. A PASS
    #: citing invented evidence is discarded as unevaluated. Measured: local
    #: judges do this often enough to matter. See docs/evaluation.md.
    verify_judge_evidence: bool = True
    #: A PASS must quote the lesson. A judge that cannot point at the text it
    #: approved has not checked, it has guessed. FAIL is exempt: "the recap is
    #: missing" has nothing to quote.
    require_evidence_for_pass: bool = True

    # ---- memory -----------------------------------------------------------
    db_path: Path = Path("data/content_system.sqlite3")
    memory_enabled: bool = True
    max_guidance_notes: int = 3
    #: A criterion must have failed at least this many times before it becomes
    #: guidance. Stops one unlucky run from rewriting the generator prompt.
    guidance_min_occurrences: int = 2

    # ---- output -----------------------------------------------------------
    artifacts_dir: Path = Path("artifacts")
    log_level: str = "INFO"

    # ---- helpers ----------------------------------------------------------

    def resolved_db_path(self) -> Path:
        return self._resolve(self.db_path)

    def resolved_artifacts_dir(self) -> Path:
        return self._resolve(self.artifacts_dir)

    @staticmethod
    def _resolve(path: Path) -> Path:
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    def model_settings_fingerprint(self) -> dict[str, Any]:
        """The subset of config that can change model output.

        Persisted per run so two runs that differ can be explained.
        """
        return {
            "provider": self.provider,
            "generator_model": self.generator_model,
            "evaluator_model": self.evaluator_model,
            "seed": self.seed,
            "generator_temperature": self.generator_temperature,
            "evaluator_temperature": self.evaluator_temperature,
            "num_ctx": self.num_ctx,
            "generator_num_predict": self.generator_num_predict,
            "max_retries": self.max_retries,
        }


def load_settings(**overrides: Any) -> Settings:
    """Build settings, applying explicit overrides (usually CLI flags) last."""
    clean = {k: v for k, v in overrides.items() if v is not None}
    return Settings(**clean)
