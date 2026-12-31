"""Small, reproducible evaluations for measuring agent capabilities.

The harness intentionally separates task execution from scoring. A model's
self-reported confidence is recorded but never treated as evidence of success.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .core import Agent
from .memory import SQLiteMemory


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
    fixed_cases = tuple(cases)
    ids = [case.case_id for case in fixed_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique")
    results: list[CaseResult] = []
    for case in fixed_cases:
        if not case.case_id.strip() or not case.task.strip():
            raise ValueError("Each evaluation case needs a non-empty id and task")
        if not case.capability.strip():
            raise ValueError("Each evaluation case needs a non-empty capability")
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



@dataclass(frozen=True)
class MemoryAblationReport:
    """Paired comparison of the same held-out cases with memory on and off."""

    with_memory: EvaluationReport
    without_memory: EvaluationReport
    improved: int
    regressed: int
    unchanged: int
    accuracy_delta: float


def evaluate_memory_ablation(
    memory_agent: Agent,
    no_memory_agent: Agent,
    cases: Iterable[EvaluationCase],
) -> MemoryAblationReport:
    """Compare two independently constructed agents on identical held-out cases.

    The caller must seed memory_agent before this call. The no-memory agent
    must have memory disabled. Evaluation itself never writes test outcomes to
    either agent's memory.
    """
    if not memory_agent.config.memory_enabled:
        raise ValueError("memory_agent must have memory_enabled=True")
    if no_memory_agent.config.memory_enabled:
        raise ValueError("no_memory_agent must have memory_enabled=False")
    if memory_agent.memory is no_memory_agent.memory:
        raise ValueError("Ablation agents must use separate memory stores")
    if memory_agent.memory.path == no_memory_agent.memory.path:
        raise ValueError("Ablation agents must use different memory database paths")

    fixed_cases = tuple(cases)
    ids = [case.case_id for case in fixed_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique for paired comparison")

    with_memory = evaluate(memory_agent, fixed_cases)
    without_memory = evaluate(no_memory_agent, fixed_cases)
    no_memory_by_id = {case.case_id: case for case in without_memory.cases}

    improved = regressed = unchanged = 0
    for case in with_memory.cases:
        baseline = no_memory_by_id[case.case_id]
        if case.passed and not baseline.passed:
            improved += 1
        elif baseline.passed and not case.passed:
            regressed += 1
        else:
            unchanged += 1

    return MemoryAblationReport(
        with_memory=with_memory,
        without_memory=without_memory,
        improved=improved,
        regressed=regressed,
        unchanged=unchanged,
        accuracy_delta=with_memory.accuracy - without_memory.accuracy,
    )


@dataclass(frozen=True)
class RetrievalCase:
    """A query and the IDs of episodes judged relevant before evaluation."""

    case_id: str
    query: str
    relevant_episode_ids: frozenset[int]


@dataclass(frozen=True)
class RetrievalCaseResult:
    case_id: str
    retrieved_episode_ids: tuple[int, ...]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float


@dataclass(frozen=True)
class RetrievalReport:
    total: int
    k: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    cases: tuple[RetrievalCaseResult, ...]


def evaluate_retrieval(memory: SQLiteMemory, cases: Iterable[RetrievalCase], *, k: int = 5) -> RetrievalReport:
    """Score a memory retriever against pre-labelled relevant episode IDs.

    Precision uses k as its denominator, including when fewer than k items
    are returned. Recall is the fraction of all labelled relevant episodes
    found in the first k results. MRR uses the rank of the first relevant hit.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    fixed_cases = tuple(cases)
    ids = [case.case_id for case in fixed_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Retrieval case IDs must be unique")

    results: list[RetrievalCaseResult] = []
    for case in fixed_cases:
        if not case.case_id.strip() or not case.query.strip():
            raise ValueError("Each retrieval case needs a non-empty id and query")
        if not case.relevant_episode_ids:
            raise ValueError("Each retrieval case needs at least one relevant episode ID")
        retrieved = memory.recall(case.query, k)
        retrieved_ids = tuple(int(item["id"]) for item in retrieved[:k])
        hits = [index for index, episode_id in enumerate(retrieved_ids, start=1)
                if episode_id in case.relevant_episode_ids]
        results.append(RetrievalCaseResult(
            case_id=case.case_id,
            retrieved_episode_ids=retrieved_ids,
            precision_at_k=len(hits) / k,
            recall_at_k=len(hits) / len(case.relevant_episode_ids),
            reciprocal_rank=1.0 / hits[0] if hits else 0.0,
        ))

    total = len(results)
    return RetrievalReport(
        total=total,
        k=k,
        mean_precision_at_k=(sum(item.precision_at_k for item in results) / total if total else 0.0),
        mean_recall_at_k=(sum(item.recall_at_k for item in results) / total if total else 0.0),
        mean_reciprocal_rank=(sum(item.reciprocal_rank for item in results) / total if total else 0.0),
        cases=tuple(results),
    )
