"""SQLite persistence.

Two properties matter more than anything else here:

**A failed attempt is persisted before regeneration.** If the process dies
mid-run, the rejection and its reasons survive. Failures are the primary data of
this system, not a by-product of success.

**Memory failure degrades, it never fabricates.** Every read path returns an
explicitly degraded result on error. The alternative -- returning an empty
history that looks like a clean slate -- would silently turn a broken database
into "no recurring failures", which is a lie the generator would act on.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.evaluation.rubric import CRITERIA_BY_ID
from app.models.evaluation import EvaluationReport
from app.models.memory import GuidanceNote
from app.models.workflow import AttemptRecord, RunRecord, RunStatus
from app.rendering.markdown import utc_now_iso
from app.utils.logging import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = "1"
_SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class MemoryUnavailable(RuntimeError):
    """The store could not be read or written."""


class Repository:
    """Run history. One SQLite file, opened per operation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._initialised = False

    # -- lifecycle ----------------------------------------------------------

    def initialise(self) -> None:
        """Create the schema. Idempotent."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('version', ?)",
                (SCHEMA_VERSION,),
            )
        self._initialised = True

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
        except sqlite3.Error as exc:
            raise MemoryUnavailable(f"cannot open {self.db_path}: {exc}") from exc
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _ensure(self) -> None:
        if not self._initialised:
            self.initialise()

    # -- writes -------------------------------------------------------------

    def start_run(self, run: RunRecord) -> None:
        """Record the run as RUNNING before any generation happens."""
        self._ensure()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, topic, learner_profile_id, status, termination_reason,
                    final_attempt_number, started_at, finished_at, duration_ms,
                    total_llm_calls, app_version, rubric_version,
                    generator_prompt_version, evaluator_prompt_version,
                    regeneration_prompt_version, knowledge_brief_version,
                    generator_model, evaluator_model, model_settings_json,
                    guidance_note_ids_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run.run_id,
                    run.topic,
                    run.learner_profile_id,
                    run.status.value,
                    run.termination_reason,
                    run.final_attempt_number,
                    run.started_at,
                    run.finished_at or None,
                    run.duration_ms,
                    run.total_llm_calls,
                    run.app_version,
                    run.rubric_version,
                    run.generator_prompt_version,
                    run.evaluator_prompt_version,
                    run.regeneration_prompt_version,
                    run.knowledge_brief_version,
                    run.generator_model,
                    run.evaluator_model,
                    json.dumps(run.model_settings),
                    json.dumps(run.guidance_note_ids),
                ),
            )

    def record_guidance(self, run_id: str, notes: Iterable[GuidanceNote]) -> None:
        """Persist exactly which guidance a run was given."""
        self._ensure()
        now = utc_now_iso()
        rows = [
            (
                run_id,
                note.id,
                note.criterion_id,
                note.text,
                note.occurrences,
                note.weight,
                json.dumps(note.source_run_ids),
                now,
            )
            for note in notes
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO guidance_applications
                    (run_id, note_id, criterion_id, text, occurrences, weight,
                     source_run_ids, created_at)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                rows,
            )

    def save_attempt(self, run_id: str, topic: str, attempt: AttemptRecord) -> int:
        """Persist one attempt and its evaluation. Called before any retry."""
        self._ensure()
        now = utc_now_iso()
        passed = 1 if (attempt.decision and attempt.decision.passed) else 0

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR REPLACE INTO attempts (
                    run_id, attempt_number, lesson_hash, lesson_json, passed,
                    generator_model, generator_prompt_version, generation_ms,
                    generation_llm_calls, fault_injected, generator_error,
                    feedback_json, decision_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    attempt.attempt_number,
                    attempt.lesson_hash,
                    _dump(attempt.lesson),
                    passed,
                    attempt.generator_model,
                    attempt.generator_prompt_version,
                    attempt.generation_ms,
                    attempt.generation_llm_calls,
                    attempt.fault_injected,
                    attempt.generator_error,
                    _dump(attempt.feedback_used),
                    _dump(attempt.decision),
                    now,
                ),
            )
            attempt_id = int(cursor.lastrowid)

            if attempt.report is not None:
                self._save_report(
                    conn,
                    attempt_id=attempt_id,
                    run_id=run_id,
                    topic=topic,
                    report=attempt.report,
                    now=now,
                )
        return attempt_id

    @staticmethod
    def _save_report(
        conn: sqlite3.Connection,
        *,
        attempt_id: int,
        run_id: str,
        topic: str,
        report: EvaluationReport,
        now: str,
    ) -> None:
        cursor = conn.execute(
            """
            INSERT INTO evaluations (
                attempt_id, run_id, attempt_number, rubric_version,
                evaluator_prompt_version, evaluator_model, llm_calls,
                duration_ms, notes_json, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                attempt_id,
                run_id,
                report.attempt_number,
                report.rubric_version,
                report.evaluator_prompt_version,
                report.evaluator_model,
                report.llm_calls,
                report.duration_ms,
                json.dumps(report.notes),
                now,
            ),
        )
        evaluation_id = int(cursor.lastrowid)

        rows: list[tuple[Any, ...]] = []
        for result in report.results:
            criterion = CRITERIA_BY_ID.get(result.criterion_id)
            rows.append(
                (
                    evaluation_id,
                    run_id,
                    topic,
                    report.attempt_number,
                    result.criterion_id,
                    result.status.value,
                    criterion.severity.value if criterion else "",
                    result.kind.value,
                    result.reason,
                    result.evidence,
                    result.remediation,
                    now,
                )
            )
        for entry in report.unevaluated:
            criterion = CRITERIA_BY_ID.get(entry.criterion_id)
            rows.append(
                (
                    evaluation_id,
                    run_id,
                    topic,
                    report.attempt_number,
                    entry.criterion_id,
                    "UNEVALUATED",
                    criterion.severity.value if criterion else "",
                    criterion.kind.value if criterion else "",
                    entry.reason,
                    None,
                    None,
                    now,
                )
            )
        if rows:
            conn.executemany(
                """
                INSERT INTO criterion_results (
                    evaluation_id, run_id, topic, attempt_number, criterion_id,
                    status, severity, kind, reason, evidence, remediation, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )

    def finish_run(self, run: RunRecord) -> None:
        self._ensure()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                   SET status = ?, termination_reason = ?, final_attempt_number = ?,
                       finished_at = ?, duration_ms = ?, total_llm_calls = ?
                 WHERE run_id = ?
                """,
                (
                    run.status.value,
                    run.termination_reason,
                    run.final_attempt_number,
                    run.finished_at,
                    run.duration_ms,
                    run.total_llm_calls,
                    run.run_id,
                ),
            )

    # -- reads --------------------------------------------------------------

    def count_runs(
        self, *, topic: str | None = None, exclude_run_id: str | None = None
    ) -> int:
        """How many runs are on record.

        `exclude_run_id` exists because the current run is written as RUNNING
        *before* the workflow starts, so it would otherwise count itself and the
        CLI would report "1 previous run" on a completely fresh database.
        """
        self._ensure()
        clauses: list[str] = []
        params: list[object] = []
        if topic is not None:
            clauses.append("topic = ?")
            params.append(topic)
        if exclude_run_id is not None:
            clauses.append("run_id <> ?")
            params.append(exclude_run_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM runs{where}", params).fetchone()
        return int(row["n"])

    def failure_rows(
        self, *, topic: str, exclude_run_id: str | None = None
    ) -> list[sqlite3.Row]:
        """Per-criterion failure counts, split by same-topic and cross-topic.

        The in-flight run is excluded so that guidance derived mid-run cannot be
        influenced by the very attempts it is meant to inform.
        """
        self._ensure()
        exclusion = " AND run_id <> ?" if exclude_run_id else ""
        params: list[object] = [topic, topic]
        if exclude_run_id:
            params.append(exclude_run_id)
        self._ensure()
        with self._connect() as conn:
            return conn.execute(
                f"""
                SELECT criterion_id,
                       COUNT(*)                                        AS total_failures,
                       SUM(CASE WHEN topic = ? THEN 1 ELSE 0 END)      AS same_topic,
                       SUM(CASE WHEN topic <> ? THEN 1 ELSE 0 END)     AS cross_topic,
                       COUNT(DISTINCT run_id)                          AS runs_affected,
                       MAX(created_at)                                 AS last_seen
                  FROM criterion_results
                 WHERE status = 'FAIL'{exclusion}
                 GROUP BY criterion_id
                """,
                params,
            ).fetchall()

    def correction_counts(self) -> dict[str, int]:
        """How often a criterion failed on attempt N and passed on attempt N+1.

        This is the only evidence the system has that feedback for a given
        criterion actually works. It is used to rank guidance: advice that has
        historically produced a fix outranks advice that has not.
        """
        self._ensure()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.criterion_id AS criterion_id, COUNT(*) AS n
                  FROM criterion_results f
                  JOIN criterion_results p
                    ON p.run_id = f.run_id
                   AND p.criterion_id = f.criterion_id
                   AND p.attempt_number = f.attempt_number + 1
                 WHERE f.status = 'FAIL' AND p.status = 'PASS'
                 GROUP BY f.criterion_id
                """
            ).fetchall()
        return {row["criterion_id"]: int(row["n"]) for row in rows}

    def recent_failure_examples(
        self, *, criterion_id: str, limit: int = 3
    ) -> list[sqlite3.Row]:
        self._ensure()
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT run_id, reason, evidence, remediation, created_at
                  FROM criterion_results
                 WHERE criterion_id = ? AND status = 'FAIL'
                 ORDER BY created_at DESC
                 LIMIT ?
                """,
                (criterion_id, limit),
            ).fetchall()

    def list_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        self._ensure()
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT run_id, topic, status, termination_reason, started_at,
                       final_attempt_number, total_llm_calls, duration_ms,
                       rubric_version, generator_model, evaluator_model
                  FROM runs
                 ORDER BY started_at DESC
                 LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def load_run(self, run_id: str) -> dict[str, Any] | None:
        """Reconstruct a run well enough to explain it after the fact."""
        self._ensure()
        with self._connect() as conn:
            run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                return None
            attempts = conn.execute(
                "SELECT * FROM attempts WHERE run_id = ? ORDER BY attempt_number",
                (run_id,),
            ).fetchall()
            results = conn.execute(
                """
                SELECT attempt_number, criterion_id, status, severity, kind,
                       reason, evidence, remediation
                  FROM criterion_results
                 WHERE run_id = ?
                 ORDER BY attempt_number
                """,
                (run_id,),
            ).fetchall()
            guidance = conn.execute(
                "SELECT * FROM guidance_applications WHERE run_id = ?", (run_id,)
            ).fetchall()
        return {
            "run": dict(run),
            "attempts": [dict(a) for a in attempts],
            "criterion_results": [dict(r) for r in results],
            "guidance": [dict(g) for g in guidance],
        }

    def criterion_history(self, criterion_id: str) -> list[sqlite3.Row]:
        self._ensure()
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT run_id, attempt_number, status, reason, created_at
                  FROM criterion_results
                 WHERE criterion_id = ?
                 ORDER BY created_at DESC
                 LIMIT 50
                """,
                (criterion_id,),
            ).fetchall()


def _dump(model: Any) -> str | None:
    if model is None:
        return None
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False)


def status_from_str(value: str) -> RunStatus:
    try:
        return RunStatus(value)
    except ValueError:
        return RunStatus.RUNNING
