"""The workflow state machine.

    load_memory -> generate -> evaluate -> decide -> persist -> {ship | feedback | reject}
                      ^                                              |
                      +----------------------------------------------+

Why a state machine and not a function that calls three things in a row: the
edge out of `persist_attempt` is a *conditional* -- ship, loop, or terminate --
and the loop carries accumulated state (retry count, prior reports, feedback,
regression history). Expressing that as a graph makes the branch explicit, makes
it inspectable (``--print-graph``), and makes each node independently testable
with a hand-built state dict.

Why LangGraph rather than a hand-rolled loop: the routing function is data, the
node boundaries are enforced, and the whole topology can be exported. A `while`
loop with three `if`s does the same work and none of that.

Termination argument, stated once and tested in
``tests/unit/test_retry_policy.py``:

* `retry_count` starts at 0, increases by exactly 1 per regeneration, never
  decreases, and is never reset;
* `decide_next_step` returns RETRY only while `retry_count < max_retries`;
* every other outcome is terminal.

Therefore the graph performs at most `max_retries + 1` generations and always
reaches a terminal status -- including when the generator raises, the judge is
unreachable, or every attempt fails.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, StateGraph

from app import APP_VERSION
from app.agents.evaluator import QualityEvaluator
from app.agents.generator import GenerationError, LessonGenerator
from app.config import Settings
from app.demo.fault_injection import FaultKind, build_faulty_lesson, get_fault
from app.evaluation.decision import NextStep, aggregate, decide_next_step, rejected_decision
from app.evaluation.feedback import build_feedback
from app.evaluation.rubric import RUBRIC_VERSION, llm_criteria
from app.memory.analytics import derive_guidance
from app.memory.repository import Repository
from app.models.evaluation import EvaluationReport
from app.models.learner import LearnerProfile
from app.models.memory import GuidanceBlock
from app.models.workflow import (
    AttemptRecord,
    RunRecord,
    RunStatus,
    WorkflowState,
)
from app.prompts import load_prompt
from app.rendering.markdown import utc_now_iso
from app.utils.logging import get_logger
from app.utils.tracing import RunTrace

logger = get_logger(__name__)

#: Optional callback so the CLI can narrate the run as it happens without the
#: graph knowing anything about presentation.
ProgressFn = Callable[[str, dict[str, Any]], None]


@dataclass
class Dependencies:
    """Everything the nodes need, injected rather than constructed inside them.

    This is what makes the graph testable: a test supplies a mock provider and
    a temp-file repository, and nothing in the graph changes.
    """

    settings: Settings
    generator: LessonGenerator
    evaluator: QualityEvaluator
    repository: Repository | None
    trace: RunTrace
    progress: ProgressFn = lambda event, payload: None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def node_load_memory(state: WorkflowState) -> dict[str, Any]:
    """Retrieve historical guidance. Must never block or corrupt a run."""
    deps: Dependencies = state["deps"]
    settings = deps.settings

    with deps.trace.span("load_memory"):
        if deps.repository is None or not settings.memory_enabled:
            guidance = GuidanceBlock(
                derived_at=utc_now_iso(),
                degraded=False,
                degraded_reason=None,
            )
            deps.progress("memory", {"notes": 0, "disabled": True})
            return {"guidance": guidance}

        guidance = derive_guidance(
            deps.repository,
            topic=state["topic"],
            max_notes=settings.max_guidance_notes,
            min_occurrences=settings.guidance_min_occurrences,
            # The current run is already on record as RUNNING; it must not count
            # itself as its own history.
            exclude_run_id=state["run_id"],
        )
        if guidance.degraded:
            logger.warning("historical memory degraded: %s", guidance.degraded_reason)
        deps.progress(
            "memory",
            {
                "notes": len(guidance.notes),
                "runs": guidance.runs_considered,
                "degraded": guidance.degraded,
                "note_texts": [n.text for n in guidance.notes],
            },
        )
        return {"guidance": guidance}


def node_generate(state: WorkflowState) -> dict[str, Any]:
    """Produce attempt N's lesson. Generation only -- no judging, no deciding."""
    deps: Dependencies = state["deps"]
    attempt_number = state["attempt_number"]
    fault = state.get("fault")

    deps.progress("generate:start", {"attempt": attempt_number})

    with deps.trace.span("generate", attempt_number) as span:
        # CONTENT faults replace attempt 1 only; every later attempt is a real
        # generation driven by real feedback, so the repair is genuine.
        if fault and attempt_number == 1 and get_fault(fault).kind is FaultKind.CONTENT:
            lesson = build_faulty_lesson(fault)
            span.attributes["fault_injected"] = fault
            deps.progress(
                "generate:done",
                {
                    "attempt": attempt_number,
                    "words": lesson.word_count(),
                    "hash": lesson.content_hash(),
                    "fault": fault,
                },
            )
            return {
                "lesson": lesson,
                "generator_error": None,
                "_generation_ms": 0,
                "_generation_calls": 0,
                "_fault_injected": fault,
            }

        previous_lesson = None
        for record in reversed(state.get("history", [])):
            if record.lesson is not None:
                previous_lesson = record.lesson
                break

        try:
            output = deps.generator.generate(
                topic=state["topic"],
                profile=state["profile"],
                guidance=state.get("guidance"),
                feedback=state.get("feedback"),
                previous_lesson=previous_lesson,
            )
        except GenerationError as exc:
            span.status = "ERROR"
            span.attributes["error"] = str(exc)
            logger.error("generation failed on attempt %d: %s", attempt_number, exc)
            deps.progress("generate:failed", {"attempt": attempt_number, "error": str(exc)})
            return {
                "lesson": None,
                "generator_error": str(exc),
                "_generation_ms": 0,
                "_generation_calls": 0,
                "_fault_injected": None,
            }

        span.attributes.update(
            words=output.lesson.word_count(),
            hash=output.lesson.content_hash(),
            llm_calls=output.llm_calls,
        )
        deps.trace.increment("llm_calls", output.llm_calls)
        deps.progress(
            "generate:done",
            {
                "attempt": attempt_number,
                "words": output.lesson.word_count(),
                "hash": output.lesson.content_hash(),
                "fault": None,
            },
        )
        return {
            "lesson": output.lesson,
            "generator_error": None,
            "_generation_ms": output.duration_ms,
            "_generation_calls": output.llm_calls,
            "_fault_injected": None,
            "total_llm_calls": state.get("total_llm_calls", 0) + output.llm_calls,
        }


def node_evaluate(state: WorkflowState) -> dict[str, Any]:
    """Judge the lesson. Deterministic checks first, then the LLM judge."""
    deps: Dependencies = state["deps"]
    attempt_number = state["attempt_number"]
    lesson = state.get("lesson")

    if lesson is None:
        # Nothing to judge. Every mandatory criterion is recorded as unevaluated
        # so the decision layer sees "not checked", not "passed".
        return {"report": None}

    deps.progress("evaluate:start", {"attempt": attempt_number})
    with deps.trace.span("evaluate", attempt_number) as span:
        report: EvaluationReport = deps.evaluator.evaluate(
            lesson=lesson,
            profile=state["profile"],
            attempt_number=attempt_number,
        )
        span.attributes.update(
            passed=len(report.passes()),
            failed=len(report.failures()),
            unevaluated=len(report.unevaluated),
            llm_calls=report.llm_calls,
        )
        deps.trace.increment("llm_calls", report.llm_calls)
        deps.progress(
            "evaluate:done",
            {
                "attempt": attempt_number,
                "passed": len(report.passes()),
                "failed": len(report.failures()),
                "unevaluated": len(report.unevaluated),
            },
        )
    return {
        "report": report,
        "total_llm_calls": state.get("total_llm_calls", 0) + report.llm_calls,
    }


def node_decide(state: WorkflowState) -> dict[str, Any]:
    """Deterministic aggregation. No model involved, by design."""
    deps: Dependencies = state["deps"]
    attempt_number = state["attempt_number"]
    report = state.get("report")
    lesson = state.get("lesson")

    with deps.trace.span("decide", attempt_number) as span:
        if report is None:
            decision = rejected_decision(
                attempt_number=attempt_number,
                reason=state.get("generator_error")
                or "no lesson was produced, so nothing could be evaluated",
            )
        else:
            decision = aggregate(
                report,
                attempt_number=attempt_number,
                history=state.get("history", []),
                lesson_hash=lesson.content_hash() if lesson else None,
            )
        span.attributes.update(
            passed=decision.passed,
            mandatory_failures=len(decision.mandatory_failures),
            regressions=len(decision.regressions),
        )

    deps.progress(
        "decide",
        {
            "attempt": attempt_number,
            "passed": decision.passed,
            "mandatory_failures": decision.mandatory_failures,
            "optional_failures": decision.optional_failures,
            "unevaluated_mandatory": decision.unevaluated_mandatory,
            "newly_fixed": decision.newly_fixed,
            "regressions": [
                (r.criterion_id, r.passed_on_attempt) for r in decision.regressions
            ],
            "unchanged": decision.unchanged_content,
        },
    )
    return {"decision": decision}


def node_persist_attempt(state: WorkflowState) -> dict[str, Any]:
    """Write the attempt to durable storage BEFORE any retry.

    Invariant: a failed attempt is persisted before regeneration. If the process
    dies during the retry, the rejection and its reasons are already on disk.
    """
    deps: Dependencies = state["deps"]
    attempt_number = state["attempt_number"]
    lesson = state.get("lesson")

    record = AttemptRecord(
        attempt_number=attempt_number,
        lesson=lesson,
        lesson_hash=lesson.content_hash() if lesson else None,
        report=state.get("report"),
        decision=state.get("decision"),
        generator_model=deps.settings.generator_model,
        generator_prompt_version=deps.generator.prompt_version,
        generation_ms=int(state.get("_generation_ms", 0) or 0),
        generation_llm_calls=int(state.get("_generation_calls", 0) or 0),
        fault_injected=state.get("_fault_injected"),
        generator_error=state.get("generator_error"),
        feedback_used=state.get("feedback"),
    )

    with deps.trace.span("persist", attempt_number) as span:
        if deps.repository is not None:
            try:
                deps.repository.save_attempt(state["run_id"], state["topic"], record)
                span.attributes["persisted"] = True
            except Exception as exc:
                span.status = "ERROR"
                span.attributes["error"] = str(exc)
                logger.error("failed to persist attempt %d: %s", attempt_number, exc)
        else:
            span.attributes["persisted"] = False

    return {"history": [*state.get("history", []), record]}


def node_build_feedback(state: WorkflowState) -> dict[str, Any]:
    """Turn the rejection into a delta brief and advance the counters."""
    deps: Dependencies = state["deps"]
    attempt_number = state["attempt_number"]
    report = state.get("report")
    decision = state.get("decision")

    next_attempt = attempt_number + 1
    with deps.trace.span("feedback", attempt_number):
        if report is None or decision is None:
            # Generation failed outright: there is no report to diff against, so
            # the next attempt simply runs the base prompt again.
            feedback = None
        else:
            feedback = build_feedback(
                report=report, decision=decision, target_attempt=next_attempt
            )

    deps.progress(
        "feedback",
        {
            "from_attempt": attempt_number,
            "to_attempt": next_attempt,
            "must_fix": [item["name"] for item in feedback.must_fix] if feedback else [],
            "preserve": len(feedback.preserve) if feedback else 0,
            "warnings": feedback.regression_warnings if feedback else [],
        },
    )
    return {
        "feedback": feedback,
        "attempt_number": next_attempt,
        "retry_count": state["retry_count"] + 1,
        "lesson": None,
        "report": None,
        "decision": None,
        "generator_error": None,
    }


def node_ship(state: WorkflowState) -> dict[str, Any]:
    deps: Dependencies = state["deps"]
    deps.progress("terminal", {"status": RunStatus.SHIPPED.value})
    return {
        "status": RunStatus.SHIPPED,
        "termination_reason": "all mandatory criteria passed",
    }


def node_reject(state: WorkflowState) -> dict[str, Any]:
    """Terminal rejection. Chooses the most specific accurate reason."""
    deps: Dependencies = state["deps"]
    history = state.get("history", [])
    _, reason = _next_step(state)

    status = RunStatus.REJECTED_MAX_RETRIES
    if history and all(record.lesson is None for record in history):
        status = RunStatus.REJECTED_GENERATOR_FAILURE
        reason = "generator never produced a schema-valid lesson"
    elif _judge_never_answered(history):
        # Fail closed: if the only thing between this lesson and shipping is a
        # judge that never answered, say so precisely rather than blaming the
        # content.
        status = RunStatus.REJECTED_EVALUATOR_UNAVAILABLE
        reason = (
            "the quality gate could not evaluate any attempt; refusing to ship "
            "unjudged content"
        )

    deps.progress("terminal", {"status": status.value, "reason": reason})
    return {"status": status, "termination_reason": reason}


def _judge_never_answered(history: list[AttemptRecord]) -> bool:
    """True when every judged attempt lost all LLM criteria to evaluator errors.

    A criterion deliberately *skipped* for cost reasons does not count: that is
    the system working as designed, not the judge failing.
    """
    judged = [record for record in history if record.report is not None]
    if not judged:
        return False

    llm_ids = {criterion.id for criterion in llm_criteria()}
    if not llm_ids:
        return False

    for record in judged:
        report = record.report
        assert report is not None
        failed_ids = {
            entry.criterion_id
            for entry in report.unevaluated
            if not entry.reason.startswith("skipped:")
        }
        if not llm_ids.issubset(failed_ids):
            return False
    return True


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def _next_step(state: WorkflowState) -> tuple[NextStep, str]:
    """Apply the retry policy to the current state. Pure."""
    unchanged_streak = 0
    for record in reversed(state.get("history", [])):
        if record.decision is not None and record.decision.unchanged_content:
            unchanged_streak += 1
        else:
            break

    return decide_next_step(
        state.get("decision"),
        retry_count=state["retry_count"],
        max_retries=state["max_retries"],
        consecutive_unchanged=unchanged_streak,
    )


def route_after_persist(state: WorkflowState) -> str:
    """The only branch in the graph. Pure function of recorded state."""
    step, reason = _next_step(state)
    logger.info("attempt %d -> %s (%s)", state["attempt_number"], step.value, reason)
    return {
        NextStep.SHIP: "ship",
        NextStep.RETRY: "build_feedback",
        NextStep.STOP: "reject",
    }[step]


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def build_graph():
    """Compile the workflow. Pure topology -- no configuration baked in."""
    graph = StateGraph(WorkflowState)

    graph.add_node("load_memory", node_load_memory)
    graph.add_node("generate", node_generate)
    graph.add_node("evaluate", node_evaluate)
    graph.add_node("decide", node_decide)
    graph.add_node("persist_attempt", node_persist_attempt)
    graph.add_node("build_feedback", node_build_feedback)
    graph.add_node("ship", node_ship)
    graph.add_node("reject", node_reject)

    graph.set_entry_point("load_memory")
    graph.add_edge("load_memory", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", "decide")
    graph.add_edge("decide", "persist_attempt")
    graph.add_conditional_edges(
        "persist_attempt",
        route_after_persist,
        {"ship": "ship", "build_feedback": "build_feedback", "reject": "reject"},
    )
    graph.add_edge("build_feedback", "generate")
    graph.add_edge("ship", END)
    graph.add_edge("reject", END)

    return graph.compile()


def mermaid_diagram() -> str:
    """Architecture diagram generated from the compiled graph, not hand-drawn.

    A hand-drawn diagram is a comment: it can lie. This one cannot drift from
    the code, because it is produced from it.
    """
    try:
        return build_graph().get_graph().draw_mermaid()
    except Exception as exc:  # pragma: no cover - diagram is a convenience
        return f"%% diagram unavailable: {exc}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_workflow(
    *,
    topic: str,
    profile: LearnerProfile,
    deps: Dependencies,
    fault: str | None = None,
    run_id: str | None = None,
) -> tuple[RunRecord, GuidanceBlock | None]:
    """Execute one full run and return its record.

    The graph produces the sequence of attempts; this function owns the run
    envelope -- identity, timing, versioning and the final persisted record.
    """
    settings = deps.settings
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    started_monotonic = time.monotonic()
    started_at = utc_now_iso()

    run = RunRecord(
        run_id=run_id,
        topic=topic,
        learner_profile_id=profile.id,
        status=RunStatus.RUNNING,
        started_at=started_at,
        app_version=APP_VERSION,
        rubric_version=RUBRIC_VERSION,
        generator_prompt_version=load_prompt("generator").identity,
        evaluator_prompt_version=load_prompt("evaluator").identity,
        regeneration_prompt_version=load_prompt("regeneration").identity,
        knowledge_brief_version=load_prompt("knowledge_brief").identity,
        generator_model=settings.generator_model,
        evaluator_model=settings.evaluator_model,
        model_settings=settings.model_settings_fingerprint(),
    )

    if deps.repository is not None:
        try:
            deps.repository.start_run(run)
        except Exception as exc:
            logger.error("could not record run start: %s", exc)

    initial: WorkflowState = {
        "run_id": run_id,
        "topic": topic,
        "profile": profile,
        "settings": settings,
        "deps": deps,
        "attempt_number": 1,
        "retry_count": 0,
        "max_retries": settings.max_retries,
        "guidance": None,
        "lesson": None,
        "report": None,
        "decision": None,
        "feedback": None,
        "history": [],
        "status": RunStatus.RUNNING,
        "termination_reason": "",
        "generator_error": None,
        "fault": fault,
        "total_llm_calls": 0,
        "started_monotonic": started_monotonic,
    }

    # recursion_limit is a second, independent stop: even a corrupted counter
    # cannot produce an unbounded loop. 6 nodes per attempt plus slack.
    final_state = build_graph().invoke(
        initial,
        config={"recursion_limit": 8 * (settings.max_retries + 1) + 10},
    )

    guidance: GuidanceBlock | None = final_state.get("guidance")
    history: list[AttemptRecord] = final_state.get("history", [])

    run.attempts = history
    run.status = final_state.get("status", RunStatus.REJECTED_MAX_RETRIES)
    run.termination_reason = final_state.get("termination_reason", "")
    run.total_llm_calls = final_state.get("total_llm_calls", 0)
    run.finished_at = utc_now_iso()
    run.duration_ms = int((time.monotonic() - started_monotonic) * 1000)
    run.guidance_note_ids = [n.id for n in guidance.notes] if guidance else []

    if (run.status.shipped and history) or history:
        run.final_attempt_number = history[-1].attempt_number

    if deps.repository is not None:
        try:
            deps.repository.finish_run(run)
            if guidance and guidance.notes:
                deps.repository.record_guidance(run_id, guidance.notes)
        except Exception as exc:
            logger.error("could not finalise run record: %s", exc)

    return run, guidance
