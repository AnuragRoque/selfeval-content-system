"""Configuration loading.

Every test here exists because a config bug is invisible: the program runs, it
just does something other than what you asked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import PROJECT_ROOT, Settings, load_settings


def test_explicit_overrides_beat_the_env_file(monkeypatch):
    """The regression test for a bug where every model flag was ignored.

    Fields that declare a `validation_alias` (so the shared `.env` supplies the
    Ollama URL) cannot be populated by field name unless `populate_by_name=True`
    is set -- so `Settings(ollama_base_url=...)` was silently discarded and the
    `.env` value won. Every corresponding CLI flag did nothing.
    """
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://from-env:11434")
    assert Settings(ollama_base_url="http://from-cli:11434").ollama_base_url == (
        "http://from-cli:11434"
    )
    monkeypatch.setenv("SECS_GENERATOR_MODEL", "from-env:latest")
    assert Settings(generator_model="from-cli:latest").generator_model == (
        "from-cli:latest"
    )


def test_our_env_var_is_honoured(monkeypatch):
    monkeypatch.setenv("SECS_GENERATOR_MODEL", "from-env:latest")
    assert Settings().generator_model == "from-env:latest"


def test_another_projects_model_choice_is_ignored(monkeypatch):
    """The `.env` here is shared. Its model choice is not ours.

    An earlier version accepted the unprefixed `DEFAULT_GENERATION_MODEL` for
    convenience, and a real run then silently used another project's 3B model as
    the generator -- visible only in the CLI banner. Which model writes the
    lesson is a quality decision and must be explicit.
    """
    monkeypatch.setenv("DEFAULT_GENERATION_MODEL", "someone-elses:latest")
    assert Settings().generator_model != "someone-elses:latest"


def test_load_settings_drops_none_overrides():
    """Argparse hands us None for every flag the user did not pass."""
    settings = load_settings(generator_model=None, max_retries=3)
    assert settings.max_retries == 3
    assert settings.generator_model  # fell back to default/env, not None


def test_generator_and_evaluator_defaults_are_different_models():
    """A model judging its own output shows self-preference bias."""
    settings = Settings(_env_file=None)
    assert settings.generator_model != settings.evaluator_model


def test_unrelated_env_keys_are_ignored(monkeypatch):
    """The `.env` here is shared with another project and is full of them."""
    monkeypatch.setenv("DB_PASSWORD", "hunter2")
    monkeypatch.setenv("OCR_MODEL", "glm-ocr:latest")
    Settings()  # must not raise


@pytest.mark.parametrize("field", ["db_path", "artifacts_dir"])
def test_relative_paths_resolve_against_the_project_root(field):
    settings = Settings(**{field: Path("relative/thing")})
    resolved = (
        settings.resolved_db_path()
        if field == "db_path"
        else settings.resolved_artifacts_dir()
    )
    assert resolved.is_absolute()
    assert resolved.is_relative_to(PROJECT_ROOT)


def test_absolute_paths_are_left_alone(tmp_path):
    settings = Settings(db_path=tmp_path / "x.sqlite3")
    assert settings.resolved_db_path() == tmp_path / "x.sqlite3"


def test_fingerprint_captures_everything_that_changes_output():
    fingerprint = Settings().model_settings_fingerprint()
    for key in (
        "provider",
        "generator_model",
        "evaluator_model",
        "seed",
        "generator_temperature",
        "evaluator_temperature",
        "max_retries",
    ):
        assert key in fingerprint
