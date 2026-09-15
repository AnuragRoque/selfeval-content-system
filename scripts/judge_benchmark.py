"""Measure the LLM judge against a labelled golden set.

    python scripts/judge_benchmark.py --model mistral:latest

The deterministic half of the evaluator is unit-tested and therefore has a known
false-positive rate. The LLM half does not, and cannot be tested by asserting
against another mock. The only honest way to say anything about it is to run it
on content whose correct verdict a human has already decided, and report the
agreement rate -- including the cases it gets wrong.

The golden set is built from the same fixtures the offline tests use, so the
labels are visible in the repository rather than asserted in prose:

* the reference lesson, where every LLM criterion should PASS;
* each injected fault, where the criteria it targets should FAIL;
* a *control* criterion per fault -- one the fault does not touch, which should
  still PASS. Controls are what make the number meaningful: a judge that fails
  everything would otherwise score perfectly on the failure cases.

Results feed docs/evaluation.md. They are not asserted in CI, because a
threshold on a nondeterministic judge is a flaky test, not a quality gate.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.agents.evaluator import QualityEvaluator
from app.config import load_settings
from app.demo.fault_injection import FAULTS, FaultKind, build_faulty_lesson
from app.demo.fixtures import clone_good_lesson
from app.demo.offline import build_weak_lesson
from app.evaluation.rubric import CRITERIA_BY_ID, llm_criteria
from app.llm.ollama import OllamaProvider
from app.models.learner import INDIAN_12TH_BEGINNER
from app.models.lesson import Lesson
from app.rendering.markdown import lesson_to_markdown

#: For each fault, a criterion it does NOT break. Used as a false-positive probe.
CONTROLS: dict[str, str] = {
    "factual_rag_retraining": "motivation_clear",
    "wrong_acronym": "motivation_clear",
    "unexplained_jargon": "motivation_clear",
    "missing_example": "motivation_clear",
    "missing_retrieval": "generation_explained",
    "contradictory": "motivation_clear",
    "too_advanced": "factual_accuracy",
}


@dataclass
class Case:
    label: str
    lesson: Lesson
    criterion_id: str
    expected: str  # PASS | FAIL


def build_golden_set() -> list[Case]:
    cases: list[Case] = []

    good = clone_good_lesson()
    for criterion in llm_criteria():
        cases.append(Case("reference-lesson", good, criterion.id, "PASS"))

    weak = build_weak_lesson()
    cases.append(Case("weak-lesson", weak, "motivation_clear", "FAIL"))
    cases.append(Case("weak-lesson", weak, "example_quality", "FAIL"))
    cases.append(Case("weak-lesson", weak, "factual_accuracy", "PASS"))

    for name, fault in FAULTS.items():
        if fault.kind is not FaultKind.CONTENT:
            continue
        lesson = build_faulty_lesson(name)
        for criterion_id in fault.expected_llm_failures:
            cases.append(Case(f"fault:{name}", lesson, criterion_id, "FAIL"))
        control = CONTROLS.get(name)
        if control:
            cases.append(Case(f"fault:{name}/control", lesson, control, "PASS"))

    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="judge model to benchmark")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--repeats", type=int, default=1, help="runs per case, for self-consistency"
    )
    args = parser.parse_args()

    settings = load_settings(evaluator_model=args.model, eval_concurrency=args.concurrency)
    provider = OllamaProvider(
        base_url=settings.ollama_base_url,
        seed=settings.seed,
        num_ctx=settings.num_ctx,
        timeout_seconds=settings.request_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        backoff_seconds=0.5,
    )
    healthy, detail = provider.health_check()
    if not healthy:
        print(f"Ollama unreachable: {detail}")
        return 3

    evaluator = QualityEvaluator(provider, settings)
    cases = build_golden_set()
    profile_block = INDIAN_12TH_BEGINNER.as_prompt_block()

    def judge(case: Case) -> tuple[Case, str, str]:
        criterion = CRITERIA_BY_ID[case.criterion_id]
        result, unevaluated, _calls = evaluator._judge_one(
            criterion=criterion,
            rendered_lesson=lesson_to_markdown(case.lesson, include_metadata=False),
            profile_block=profile_block,
        )
        if result is None:
            return case, "ERROR", unevaluated.reason if unevaluated else "unknown"
        return case, result.status.value, result.reason

    work = [case for case in cases for _ in range(args.repeats)]
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        outcomes = list(pool.map(judge, work))
    elapsed = time.monotonic() - started

    counts = Counter()
    mistakes: list[tuple[Case, str, str]] = []
    for case, actual, reason in outcomes:
        if actual == "ERROR":
            counts["error"] += 1
            mistakes.append((case, actual, reason))
            continue
        correct = actual == case.expected
        counts["correct" if correct else "wrong"] += 1
        if case.expected == "FAIL":
            counts["fail_total"] += 1
            counts["fail_correct"] += int(correct)
        else:
            counts["pass_total"] += 1
            counts["pass_correct"] += int(correct)
        if not correct:
            mistakes.append((case, actual, reason))

    total = counts["correct"] + counts["wrong"] + counts["error"]
    print()
    print(f"JUDGE BENCHMARK  model={args.model}  cases={total}  time={elapsed:.0f}s")
    print("-" * 78)
    print(
        f"  overall agreement      {counts['correct']}/{total} "
        f"({100 * counts['correct'] / max(total, 1):.0f}%)"
    )
    print(
        f"  caught real problems   {counts['fail_correct']}/{counts['fail_total']} "
        f"(recall on known-bad content)"
    )
    print(
        f"  left good content be   {counts['pass_correct']}/{counts['pass_total']} "
        f"(no false alarm on known-good content)"
    )
    if counts["error"]:
        print(f"  unusable replies       {counts['error']}")
    print()

    if mistakes:
        print("DISAGREEMENTS (judge vs. human label):")
        for case, actual, reason in mistakes:
            print(
                f"  [{case.label}] {case.criterion_id}: expected {case.expected}, got {actual}"
            )
            print(f"      judge said: {reason[:150]}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
