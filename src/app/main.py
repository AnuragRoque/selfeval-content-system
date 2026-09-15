"""Command-line entry point.

python -m app run --topic "Introduction to RAG"
python -m app run --demo-error factual_rag_retraining
python -m app memory
python -m app rubric
python -m app graph
python -m app faults
python -m app show <run-id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from app import APP_VERSION
from app.agents.evaluator import QualityEvaluator
from app.agents.generator import LessonGenerator
from app.config import PROJECT_ROOT, load_settings
from app.demo.fault_injection import get_fault, list_faults
from app.evaluation.rubric import RUBRIC_VERSION, rubric_summary
from app.graph import Dependencies, mermaid_diagram, run_workflow
from app.llm.factory import build_provider
from app.llm.ollama import OllamaProvider
from app.memory.analytics import derive_guidance, failure_patterns
from app.memory.repository import Repository
from app.models.learner import INDIAN_12TH_BEGINNER
from app.models.workflow import RunRecord
from app.prompts import prompt_versions
from app.rendering.console import ConsoleReporter, status_exit_code
from app.rendering.markdown import lesson_to_markdown, run_to_markdown
from app.utils.logging import configure_logging, get_logger
from app.utils.redaction import refresh_secret_values
from app.utils.tracing import RunTrace

logger = get_logger(__name__)

DEFAULT_TOPIC = "Introduction to RAG"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app",
        description=(
            "Self-evaluating lesson-content generation system. Generates a "
            "lesson, judges it against a rubric with an independent evaluator, "
            "and regenerates from structured feedback until it passes or the "
            "retry budget runs out."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            '  python -m app run --topic "Introduction to RAG"\n'
            "  python -m app run --demo-error factual_rag_retraining\n"
            "  python -m app run --provider mock      # fully offline\n"
            "  python -m app memory                   # what the system learned\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="run the full workflow (default)")
    _add_run_arguments(run_parser)

    subparsers.add_parser("rubric", help="print the rubric")
    subparsers.add_parser("graph", help="print the workflow diagram as Mermaid")
    subparsers.add_parser("faults", help="list available injectable faults")
    subparsers.add_parser("versions", help="print prompt/rubric/app versions")

    memory_parser = subparsers.add_parser(
        "memory", help="show accumulated failure statistics and derived guidance"
    )
    memory_parser.add_argument("--topic", default=DEFAULT_TOPIC)
    memory_parser.add_argument("--db", default=None, help="path to the SQLite file")

    show_parser = subparsers.add_parser("show", help="replay a stored run")
    show_parser.add_argument("run_id")
    show_parser.add_argument("--db", default=None)
    show_parser.add_argument("--json", action="store_true", help="raw JSON output")

    # Allow `python -m app --topic ...` with no subcommand.
    _add_run_arguments(parser, defaults_only=True)
    return parser


def _add_run_arguments(
    parser: argparse.ArgumentParser, *, defaults_only: bool = False
) -> None:
    group = parser.add_argument_group("run options")
    group.add_argument("--topic", default=DEFAULT_TOPIC, help="lesson topic")
    group.add_argument(
        "--provider",
        choices=["ollama", "mock"],
        default=None,
        help="LLM backend; 'mock' runs fully offline with fixtures",
    )
    group.add_argument("--generator-model", default=None)
    group.add_argument("--evaluator-model", default=None)
    group.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="regenerations allowed after the initial attempt (default 2)",
    )
    group.add_argument("--seed", type=int, default=None)
    group.add_argument(
        "--demo-error",
        default=None,
        metavar="FAULT",
        help="inject a deterministic fault; see `python -m app faults`",
    )
    group.add_argument(
        "--no-memory",
        action="store_true",
        help="ignore and do not write history (isolates a run)",
    )
    group.add_argument("--db", default=None, help="path to the SQLite file")
    group.add_argument(
        "--artifacts-dir", default=None, help="where to write the run artifact"
    )
    group.add_argument(
        "--eval-concurrency", type=int, default=None, help="parallel judge calls"
    )
    group.add_argument(
        "--no-skip-llm-eval",
        action="store_true",
        help=(
            "evaluate every criterion even when deterministic checks already "
            "failed (costs more, produces a complete report)"
        ),
    )
    group.add_argument(
        "--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    group.add_argument("--quiet", action="store_true", help="suppress progress output")
    group.add_argument("--show-trace", action="store_true", help="print the phase trace")
    group.add_argument(
        "--print-lesson", action="store_true", help="print the final lesson to stdout"
    )
    if defaults_only:
        return


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def command_run(args: argparse.Namespace, console: Console) -> int:
    settings = load_settings(
        provider=args.provider,
        generator_model=args.generator_model,
        evaluator_model=args.evaluator_model,
        max_retries=args.max_retries,
        seed=args.seed,
        db_path=Path(args.db) if args.db else None,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        eval_concurrency=args.eval_concurrency,
        log_level=args.log_level,
        memory_enabled=False if args.no_memory else None,
        skip_llm_eval_on_deterministic_failure=(False if args.no_skip_llm_eval else None),
    )
    configure_logging(settings.log_level)

    if args.demo_error:
        try:
            get_fault(args.demo_error)
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            return 2

    provider = build_provider(settings)

    # Fail fast with an actionable message rather than a stack trace 60s in.
    if isinstance(provider, OllamaProvider):
        healthy, detail = provider.health_check()
        if not healthy:
            ConsoleReporter(console).error(
                f"Cannot reach Ollama at {settings.ollama_base_url}\n{detail}\n\n"
                "Start it with:  ollama serve\n"
                "Or run fully offline with:  python -m app run --provider mock"
            )
            return 3
        available = provider.available_models()
        missing = [
            model
            for model in {settings.generator_model, settings.evaluator_model}
            if available and model not in available
        ]
        if missing:
            ConsoleReporter(console).error(
                "Model(s) not available in Ollama: " + ", ".join(missing) + "\n"
                f"Available: {', '.join(available)}\n"
                f"Pull one with:  ollama pull {missing[0]}"
            )
            return 3

    from app.demo.fault_injection import wrap_provider_if_needed

    provider = wrap_provider_if_needed(provider, args.demo_error)

    repository: Repository | None = None
    if settings.memory_enabled:
        repository = Repository(settings.resolved_db_path())
        try:
            repository.initialise()
        except Exception as exc:
            logger.error("memory unavailable, continuing without it: %s", exc)
            repository = None

    reporter = ConsoleReporter(console, quiet=args.quiet)
    trace = RunTrace(run_id="pending")

    deps = Dependencies(
        settings=settings,
        generator=LessonGenerator(provider, settings),
        evaluator=QualityEvaluator(provider, settings),
        repository=repository,
        trace=trace,
        progress=reporter.on_event,
    )

    import uuid

    run_id = f"run-{uuid.uuid4().hex[:10]}"
    trace.run_id = run_id

    artifacts_dir = settings.resolved_artifacts_dir() / run_id
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    from app.utils.logging import attach_file_handler

    attach_file_handler(artifacts_dir / "run.log")

    reporter.header(
        topic=args.topic,
        profile=INDIAN_12TH_BEGINNER,
        run_id=run_id,
        settings_summary={
            "generator_model": settings.generator_model,
            "evaluator_model": settings.evaluator_model,
            "rubric_version": RUBRIC_VERSION,
            "max_retries": settings.max_retries,
            "provider": settings.provider,
        },
        fault=args.demo_error,
    )

    run, guidance = run_workflow(
        topic=args.topic,
        profile=INDIAN_12TH_BEGINNER,
        deps=deps,
        fault=args.demo_error,
        run_id=run_id,
    )

    artifact_path = _write_artifacts(run, guidance, artifacts_dir, trace)

    if not args.quiet:
        reporter.criterion_table(run)
        reporter.failures_detail(run)
        if args.show_trace:
            reporter.trace_table(trace.summary_rows())
    reporter.summary(run, artifact_path=str(artifact_path), guidance=guidance)

    if args.print_lesson:
        final = _final_lesson(run)
        if final is not None:
            console.print(lesson_to_markdown(final))

    return status_exit_code(run.status)


def command_rubric(console: Console) -> int:
    from rich.table import Table

    table = Table(title=f"Rubric v{RUBRIC_VERSION}")
    table.add_column("id", style="cyan", no_wrap=True)
    table.add_column("name")
    table.add_column("category", style="dim")
    table.add_column("severity")
    table.add_column("checked by")
    for criterion_id, name, category, severity, kind in rubric_summary():
        table.add_row(
            criterion_id,
            name,
            category,
            "[bold]MANDATORY[/bold]" if severity == "MANDATORY" else "[dim]optional[/dim]",
            "code" if kind == "DETERMINISTIC" else "LLM",
        )
    console.print(table)
    console.print(
        "\n[dim]Mandatory criteria block shipping. Optional criteria are "
        "recorded but never trigger a retry.[/dim]"
    )
    return 0


def command_graph(console: Console) -> int:
    console.print(mermaid_diagram())
    return 0


def command_faults(console: Console) -> int:
    from rich.table import Table

    table = Table(title="Injectable faults (deterministic)")
    table.add_column("name", style="cyan", no_wrap=True)
    table.add_column("kind", style="dim")
    table.add_column("what it does")
    table.add_column("caught by (code)")
    table.add_column("caught by (judge)")
    for fault in list_faults():
        table.add_row(
            fault.name,
            fault.kind.value.lower(),
            fault.description,
            ", ".join(fault.expected_deterministic_failures) or "-",
            ", ".join(fault.expected_llm_failures) or "-",
        )
    console.print(table)
    console.print("\n[dim]Usage: python -m app run --demo-error <name>[/dim]")
    return 0


def command_versions(console: Console) -> int:
    payload = {
        "app": APP_VERSION,
        "rubric": RUBRIC_VERSION,
        "prompts": prompt_versions(),
    }
    console.print_json(json.dumps(payload))
    return 0


def command_memory(args: argparse.Namespace, console: Console) -> int:
    from rich.table import Table

    settings = load_settings(db_path=Path(args.db) if args.db else None)
    repository = Repository(settings.resolved_db_path())
    try:
        repository.initialise()
    except Exception as exc:
        console.print(f"[bold red]memory unavailable: {exc}[/bold red]")
        return 3

    total_runs = repository.count_runs()
    patterns = failure_patterns(repository, topic=args.topic)

    console.print(f"\n[bold]Run history[/bold]  ({settings.resolved_db_path()})")
    console.print(f"Runs recorded: {total_runs}\n")

    if not patterns:
        console.print("[dim]No failures recorded yet. Run the workflow first.[/dim]")
        return 0

    table = Table(title="Failure patterns")
    table.add_column("criterion", style="cyan")
    table.add_column("total", justify="right")
    table.add_column("this topic", justify="right")
    table.add_column("other topics", justify="right")
    table.add_column("runs", justify="right")
    table.add_column("fixed on retry", justify="right")
    table.add_column("weight", justify="right")
    for pattern in patterns:
        table.add_row(
            pattern.criterion_id,
            str(pattern.total_failures),
            str(pattern.same_topic_failures),
            str(pattern.cross_topic_failures),
            str(pattern.runs_affected),
            str(pattern.successful_corrections),
            f"{pattern.weight:.1f}",
        )
    console.print(table)

    guidance = derive_guidance(
        repository,
        topic=args.topic,
        max_notes=settings.max_guidance_notes,
        min_occurrences=settings.guidance_min_occurrences,
    )
    console.print("\n[bold]Guidance the next run will receive[/bold]")
    if guidance.is_empty():
        console.print(
            f"[dim]None. A criterion needs {settings.guidance_min_occurrences} "
            "recorded failures before it becomes guidance.[/dim]"
        )
    else:
        for note in guidance.notes:
            console.print(f"  [green]-[/green] {note.text}")
            console.print(
                f"    [dim]criterion={note.criterion_id} seen={note.occurrences}x "
                f"weight={note.weight:.1f} runs={', '.join(note.source_run_ids[:3])}[/dim]"
            )
    console.print(
        "\n[dim]This is feedback-driven prompt adaptation, not machine learning. "
        "Nothing is trained; the generator prompt gains an advisory block that "
        "the rubric outranks.[/dim]\n"
    )
    return 0


def command_show(args: argparse.Namespace, console: Console) -> int:
    from rich.table import Table

    settings = load_settings(db_path=Path(args.db) if args.db else None)
    repository = Repository(settings.resolved_db_path())
    data = repository.load_run(args.run_id)
    if data is None:
        console.print(
            f"[bold red]no run {args.run_id!r} in {settings.resolved_db_path()}[/bold red]"
        )
        return 4

    if args.json:
        console.print_json(json.dumps(data, indent=2, default=str))
        return 0

    run = data["run"]
    console.print(f"\n[bold]{run['run_id']}[/bold]  {run['status']}")
    console.print(f"[dim]{run['termination_reason']}[/dim]")
    console.print(f"topic: {run['topic']}   started: {run['started_at']}")
    console.print(
        f"rubric {run['rubric_version']} | generator prompt "
        f"{run['generator_prompt_version']} | evaluator prompt "
        f"{run['evaluator_prompt_version']}"
    )
    console.print(
        f"models: {run['generator_model']} (write) / {run['evaluator_model']} (judge)\n"
    )

    table = Table(title="Criterion results")
    table.add_column("attempt", justify="center")
    table.add_column("criterion", style="cyan")
    table.add_column("status")
    table.add_column("reason")
    for row in data["criterion_results"]:
        style = {"PASS": "green", "FAIL": "red"}.get(row["status"], "yellow")
        table.add_row(
            str(row["attempt_number"]),
            row["criterion_id"],
            f"[{style}]{row['status']}[/{style}]",
            _clip(row["reason"]),
        )
    console.print(table)

    if data["guidance"]:
        console.print("\n[bold]Guidance applied to this run[/bold]")
        for note in data["guidance"]:
            console.print(f"  - {note['text']} [dim](seen {note['occurrences']}x)[/dim]")
    console.print()
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_artifacts(
    run: RunRecord, guidance, artifacts_dir: Path, trace: RunTrace
) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    report_path = artifacts_dir / "run-report.md"
    report_path.write_text(run_to_markdown(run, guidance=guidance), encoding="utf-8")

    (artifacts_dir / "run.json").write_text(
        json.dumps(run.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    trace.write_jsonl(artifacts_dir / "trace.jsonl")

    final = _final_lesson(run)
    if final is not None and run.status.shipped:
        (artifacts_dir / "lesson.md").write_text(
            lesson_to_markdown(final), encoding="utf-8"
        )
    return report_path


def _final_lesson(run: RunRecord):
    for attempt in reversed(run.attempts):
        if attempt.lesson is not None:
            return attempt.lesson
    return None


def _clip(text: str, limit: int = 70) -> str:
    collapsed = " ".join((text or "").split())
    return collapsed[:limit] + ("..." if len(collapsed) > limit else "")


def _force_utf8_output() -> None:
    """Make redirected output survive on Windows.

    The console renderer emits box-drawing characters and arrows. When stdout is
    a terminal Windows handles them; when it is a pipe or a file, Python falls
    back to the ANSI code page (cp1252 here) and the whole run dies with
    UnicodeEncodeError *after* the work is finished -- losing the summary and
    returning a failure exit code for a run that actually succeeded.

    Found by redirecting a real run to a file, which is exactly what anyone
    capturing a demo or wiring this into CI would do.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # already detached, or not a real stream
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    refresh_secret_values()

    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    command = args.command or "run"
    try:
        if command == "run":
            return command_run(args, console)
        if command == "rubric":
            return command_rubric(console)
        if command == "graph":
            return command_graph(console)
        if command == "faults":
            return command_faults(console)
        if command == "versions":
            return command_versions(console)
        if command == "memory":
            return command_memory(args, console)
        if command == "show":
            return command_show(args, console)
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/yellow]")
        return 130

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
