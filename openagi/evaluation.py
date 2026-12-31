"""Small, reproducible evaluations for measuring agent capabilities.

The harness intentionally separates task execution from scoring. A model's
self-reported confidence is recorded but never treated as evidence of success.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .core import Agent


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    task: str
    grader: Callable[[str], bool]
    capability: str = "general"


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    capability: str
    passed: bool
    confidence: float
    response: str
    memories_used: int


@dataclass(frozen=True)
class EvaluationReport:
    total: int
    passed: int
    accuracy: float
    mean_confidence: float
    brier_score: float
    by_capability: dict[str, dict[str, float | int]]
    cases: tuple[CaseResult, ...]


def evaluate(agent: Agent, cases: Iterable[EvaluationCase]) -> EvaluationReport:
    """Run cases once and score outputs with externally supplied graders.

    Brier score here is the mean squared error between reported confidence and
    binary correctness. It is descriptive only: confidence may not be a
    calibrated probability, and graders define the benchmark's validity.
    """
    results: list[CaseResult] = []
    for case in cases:
        if not case.case_id.strip() or not case.task.strip():
            raise ValueError("Each evaluation case needs a non-empty id and task")
        # Keep held-out cases independent: they may read seeded experience,
        # but must never become training data for later cases in this report.
        output = agent.run(case.task, record_experience=False)
        passed = bool(case.grader(output.response))
        confidence = max(0.0, min(1.0, float(output.confidence)))
        results.append(CaseResult(
            case_id=case.case_id,
            capability=case.capability,
            passed=passed,
            confidence=confidence,
            response=output.response,
            memories_used=output.memories_used,
        ))

    total = len(results)
    passed_count = sum(item.passed for item in results)
    mean_confidence = (
        sum(item.confidence for item in results) / total if total else 0.0
    )
    brier = (
        sum((item.confidence - float(item.passed)) ** 2 for item in results) / total
        if total else 0.0
    )

    groups: dict[str, list[CaseResult]] = {}
    for item in results:
        groups.setdefault(item.capability, []).append(item)
    by_capability = {
        name: {
            "total": len(items),
            "passed": sum(item.passed for item in items),
            "accuracy": sum(item.passed for item in items) / len(items),
        }
        for name, items in sorted(groups.items())
    }
    return EvaluationReport(
        total=total,
        passed=passed_count,
        accuracy=passed_count / total if total else 0.0,
        mean_confidence=mean_confidence,
        brier_score=brier,
        by_capability=by_capability,
        cases=tuple(results),
    )
