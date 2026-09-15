"""Console presentation.

Isolated from the workflow on purpose: the graph emits progress events, this
module decides what they look like. Nothing in `graph.py` imports `rich`.

The output is built for a screen recording -- the viewer has to follow the state
machine in real time, so each phase announces itself, failures are listed by
criterion with the judge's reason, and the retry decision is stated explicitly
rather than implied by the next thing that happens.
"""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from app.evaluation.rubric import CRITERIA_BY_ID, criterion_name
from app.models.evaluation import CheckKind
from app.models.learner import LearnerProfile
from app.models.memory import GuidanceBlock
from app.models.workflow import RunRecord, RunStatus
from app.rendering.markdown import status_headline

PASS_STYLE = "bold green"
FAIL_STYLE = "bold red"
WARN_STYLE = "bold yellow"
DIM = "dim"


class ConsoleReporter:
    """Renders workflow progress events."""

    def __init__(self, console: Console | None = None, *, quiet: bool = False) -> None:
        self.console = console or Console()
        self.quiet = quiet

    # -- header -------------------------------------------------------------

    def header(
        self,
        *,
        topic: str,
        profile: LearnerProfile,
        run_id: str,
        settings_summary: dict[str, Any],
        fault: str | None,
    ) -> None:
        if self.quiet:
            return
        self.console.print()
        self.console.print(Rule("[bold]SELF-EVALUATING CONTENT SYSTEM[/bold]"))

        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan", justify="right")
        table.add_column()
        table.add_row("Topic", topic)
        table.add_row("Learner", profile.label)
        table.add_row("Run ID", f"[bold]{run_id}[/bold]")
        table.add_row("Generator", f"{settings_summary['generator_model']} (writes)")
        table.add_row(
            "Evaluator", f"{settings_summary['evaluator_model']} (judges, independent)"
        )
        table.add_row("Rubric", settings_summary["rubric_version"])
        table.add_row(
            "Retry budget",
            f"{settings_summary['max_retries']} retries "
            f"(max {settings_summary['max_retries'] + 1} lesson versions)",
        )
        self.console.print(table)

        if settings_summary.get("provider") == "mock":
            self.console.print(
                Panel(
                    "[bold]MOCK PROVIDER[/bold] - no language model is involved.\n"
                    "Lessons come from fixtures and judgements from keyword rules.\n"
                    "This demonstrates the control system only, not content or "
                    "judge quality.",
                    style=WARN_STYLE,
                    expand=False,
                )
            )
        if fault:
            self.console.print(
                Panel(
                    f"[bold]FAULT INJECTION ACTIVE:[/bold] {fault}\n"
                    "A known-bad input is being fed to the pipeline on purpose, "
                    "deterministically.",
                    style=WARN_STYLE,
                    expand=False,
                )
            )
        self.console.print()

    # -- progress events ----------------------------------------------------

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        if self.quiet:
            return
        handler = getattr(self, f"_on_{event.replace(':', '_')}", None)
        if handler is not None:
            handler(payload)

    def _on_memory(self, payload: dict[str, Any]) -> None:
        if payload.get("disabled"):
            self.console.print("[dim]Historical memory: disabled for this run[/dim]")
            return
        if payload.get("degraded"):
            self.console.print(
                Text(
                    "Historical memory: UNAVAILABLE - continuing without guidance",
                    style=WARN_STYLE,
                )
            )
            return
        count = payload.get("notes", 0)
        runs = payload.get("runs", 0)
        if count:
            self.console.print(
                f"[bold cyan]Historical guidance loaded:[/bold cyan] {count} pattern(s) "
                f"from {runs} previous run(s)"
            )
            for text in payload.get("note_texts", []):
                self.console.print(f"   [dim]- {text}[/dim]")
        else:
            self.console.print(
                f"[dim]Historical guidance: none yet ({runs} previous run(s))[/dim]"
            )
        self.console.print()

    def _on_generate_start(self, payload: dict[str, Any]) -> None:
        attempt = payload["attempt"]
        label = "initial generation" if attempt == 1 else f"retry {attempt - 1}"
        self.console.print(
            Rule(f"[bold]Attempt {attempt}[/bold] [dim]({label})[/dim]", align="left")
        )
        self.console.print("  Generating lesson...", end="")

    def _on_generate_done(self, payload: dict[str, Any]) -> None:
        suffix = ""
        if payload.get("fault"):
            suffix = f" [yellow](FAULT INJECTED: {payload['fault']})[/yellow]"
        self.console.print(
            f"\r  Generated: {payload['words']} words, hash [dim]{payload['hash']}[/dim]{suffix}"
        )

    def _on_generate_failed(self, payload: dict[str, Any]) -> None:
        self.console.print(f"\r  [red]Generation FAILED:[/red] {payload['error']}")

    def _on_evaluate_start(self, payload: dict[str, Any]) -> None:
        self.console.print("  Evaluating against rubric...", end="")

    def _on_evaluate_done(self, payload: dict[str, Any]) -> None:
        parts = [f"{payload['passed']} passed", f"{payload['failed']} failed"]
        if payload.get("unevaluated"):
            parts.append(f"{payload['unevaluated']} not evaluated")
        self.console.print(f"\r  Evaluated: {', '.join(parts)}          ")

    def _on_decide(self, payload: dict[str, Any]) -> None:
        passed = payload["passed"]
        verdict = (
            Text("  RESULT: PASSED", style=PASS_STYLE)
            if passed
            else Text("  RESULT: REJECTED", style=FAIL_STYLE)
        )
        self.console.print(verdict)

        for criterion_id in payload.get("mandatory_failures", []):
            self.console.print(
                f"    [red]x[/red] {criterion_name(criterion_id)}  [dim]({criterion_id})[/dim]"
            )
        for criterion_id in payload.get("unevaluated_mandatory", []):
            self.console.print(
                f"    [yellow]?[/yellow] {criterion_name(criterion_id)} "
                f"[dim](not evaluated - treated as blocking)[/dim]"
            )
        for criterion_id in payload.get("optional_failures", []):
            self.console.print(
                f"    [dim]~ {criterion_name(criterion_id)} (optional signal, non-blocking)[/dim]"
            )
        if payload.get("newly_fixed"):
            fixed = ", ".join(criterion_name(c) for c in payload["newly_fixed"])
            self.console.print(f"    [green]+[/green] Fixed since last attempt: {fixed}")
        for criterion_id, attempt in payload.get("regressions", []):
            self.console.print(
                f"    [bold yellow]![/bold yellow] REGRESSION: {criterion_name(criterion_id)} "
                f"passed on attempt {attempt}, fails now"
            )
        if payload.get("unchanged"):
            self.console.print(
                "    [yellow]![/yellow] Regenerated lesson was identical to the previous one"
            )
        self.console.print()

    def _on_feedback(self, payload: dict[str, Any]) -> None:
        self.console.print(
            f"  [cyan]Feedback for attempt {payload['to_attempt']}:[/cyan] "
            f"{len(payload['must_fix'])} item(s) to fix, "
            f"{payload['preserve']} criteria to preserve"
        )
        for name in payload["must_fix"]:
            self.console.print(f"    [cyan]->[/cyan] {name}")
        for warning in payload.get("warnings", []):
            self.console.print(f"    [yellow]! {warning}[/yellow]")
        self.console.print()

    def _on_terminal(self, payload: dict[str, Any]) -> None:
        pass  # the final summary covers it

    # -- summary ------------------------------------------------------------

    def summary(
        self,
        run: RunRecord,
        *,
        artifact_path: str | None = None,
        guidance: GuidanceBlock | None = None,
    ) -> None:
        shipped = run.status.shipped
        style = PASS_STYLE if shipped else FAIL_STYLE

        self.console.print(Rule(style=style))
        self.console.print(
            Text(f"FINAL STATUS: {status_headline(run.status)}", style=style)
        )
        self.console.print(f"[dim]{run.termination_reason}[/dim]")
        self.console.print()

        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan", justify="right")
        table.add_column()
        table.add_row(
            "Attempts",
            f"{len(run.attempts)} of {run.model_settings.get('max_retries', 0) + 1} allowed",
        )
        table.add_row("LLM calls", str(run.total_llm_calls))
        table.add_row("Wall time", f"{run.duration_ms / 1000:.1f}s")
        table.add_row("Run ID", run.run_id)
        if artifact_path:
            table.add_row("Artifact", artifact_path)
        self.console.print(table)
        self.console.print()

    def criterion_table(self, run: RunRecord) -> None:
        """Per-attempt criterion matrix. The one screen that explains the run."""
        if not run.attempts:
            return
        attempts = [a for a in run.attempts if a.report is not None]
        if not attempts:
            return

        table = Table(title="Criterion results by attempt", show_lines=False)
        table.add_column("Criterion", style="white", no_wrap=True)
        table.add_column("Sev", style="dim")
        table.add_column("By", style="dim")
        for attempt in attempts:
            table.add_column(f"A{attempt.attempt_number}", justify="center")

        ordered = list(CRITERIA_BY_ID.values())
        for criterion in ordered:
            cells: list[str] = []
            seen = False
            for attempt in attempts:
                report = attempt.report
                assert report is not None
                result = report.by_id().get(criterion.id)
                if result is not None:
                    seen = True
                    cells.append(
                        "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
                    )
                elif any(u.criterion_id == criterion.id for u in report.unevaluated):
                    seen = True
                    cells.append("[yellow]--[/yellow]")
                else:
                    cells.append("[dim].[/dim]")
            if not seen:
                continue
            table.add_row(
                criterion.name,
                "M" if criterion.severity.value == "MANDATORY" else "opt",
                "code" if criterion.kind is CheckKind.DETERMINISTIC else "LLM",
                *cells,
            )
        self.console.print(table)
        self.console.print(
            "[dim]M = mandatory (blocks shipping)   opt = optional signal   "
            "-- = not evaluated[/dim]"
        )
        self.console.print()

    def failures_detail(self, run: RunRecord) -> None:
        for attempt in run.attempts:
            if attempt.report is None:
                continue
            failures = attempt.report.failures()
            if not failures:
                continue
            self.console.print(
                f"[bold]Attempt {attempt.attempt_number} failure detail[/bold]"
            )
            for result in failures:
                self.console.print(
                    f"  [red]x[/red] [bold]{criterion_name(result.criterion_id)}[/bold]"
                )
                self.console.print(f"      reason: {result.reason}")
                if result.evidence:
                    self.console.print(
                        f"      evidence: [italic]{_clip(result.evidence)}[/italic]"
                    )
                if result.remediation:
                    self.console.print(f"      fix: {result.remediation}")
            self.console.print()

    def trace_table(self, rows: list[tuple[str, str, str, str]]) -> None:
        table = Table(title="Run trace")
        table.add_column("Phase")
        table.add_column("Attempt", justify="center")
        table.add_column("Duration", justify="right")
        table.add_column("Status")
        for phase, attempt, duration, status in rows:
            style = "" if status == "OK" else FAIL_STYLE
            table.add_row(phase, attempt, duration, Text(status, style=style))
        self.console.print(table)
        self.console.print()

    def error(self, message: str) -> None:
        self.console.print(Panel(message, title="Error", style=FAIL_STYLE, expand=False))


def _clip(text: str, limit: int = 140) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit] + ("..." if len(collapsed) > limit else "")


def status_exit_code(status: RunStatus) -> int:
    """0 only when a lesson actually shipped, so CI can gate on it."""
    return 0 if status.shipped else 1
