"""Logging setup.

Two sinks:

* console -- terse, human-readable, for the demo;
* `run.log` under the run's artifact directory -- full detail, for forensics.

Every record passes through :func:`app.utils.redaction.redact` before it is
formatted. Redaction is implemented as a logging *filter* rather than a
convention at call sites, so a careless `logger.info(payload)` somewhere else in
the codebase cannot leak a key.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.utils.redaction import redact

_CONFIGURED = False


class RedactionFilter(logging.Filter):
    """Scrub secrets from the message and every positional argument."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: _scrub(v) for k, v in record.args.items()}
            else:
                record.args = tuple(_scrub(a) for a in record.args)
        return True


def _scrub(value: object) -> object:
    return redact(value) if isinstance(value, str) else value


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Idempotently configure the root logger."""
    global _CONFIGURED

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    if not _CONFIGURED:
        console = logging.StreamHandler()
        console.setLevel(getattr(logging, level.upper(), logging.INFO))
        console.setFormatter(logging.Formatter("%(levelname)-7s %(name)-28s %(message)s"))
        console.addFilter(RedactionFilter())
        console.set_name("console")
        root.addHandler(console)
        # LangGraph and friends are chatty at INFO.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("langgraph").setLevel(logging.WARNING)
        _CONFIGURED = True
    else:
        for handler in root.handlers:
            if handler.get_name() == "console":
                handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    if log_file is not None:
        attach_file_handler(log_file)


def attach_file_handler(log_file: Path) -> None:
    """Add (or replace) the per-run file sink."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == "runfile":
            root.removeHandler(handler)
            handler.close()

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)-28s %(message)s")
    )
    file_handler.addFilter(RedactionFilter())
    file_handler.set_name("runfile")
    root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
