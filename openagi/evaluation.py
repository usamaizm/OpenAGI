"""Small, reproducible evaluations for measuring agent capabilities.

The harness intentionally separates task execution from scoring. A model's
self-reported confidence is recorded but never treated as evidence of success.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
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
class AgentComparisonReport:
    """Paired candidate-versus-reference results on identical benchmark cases."""

    reference: EvaluationReport
    candidate: EvaluationReport
    improved: int
    regressed: int
    unchanged: int
    accuracy_delta: float
    by_capability_delta: dict[str, float]
    bootstrap_95_ci: tuple[float, float] | None


def _percentile(sorted_values: list[float], probability: float) -> float:
    """Linearly interpolated percentile of a non-empty sorted sample."""
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def evaluate_agent_comparison(
    reference_agent: Agent,
    candidate_agent: Agent,
    cases: Iterable[EvaluationCase],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> AgentComparisonReport:
    """Compare two agents on the same read-only benchmark cases.

    Both agents must expose the same memory policy so a model/architecture
    comparison does not silently become a memory-access comparison. Their
    stores may be shared because evaluate() never writes experience.
    """
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if reference_agent.config.memory_enabled != candidate_agent.config.memory_enabled:
        raise ValueError("agents must use the same memory-enabled policy")
    if reference_agent.config.max_memory_items != candidate_agent.config.max_memory_items:
        raise ValueError("agents must use the same memory retrieval limit")
    fixed_cases = tuple(cases)
    ids = [case.case_id for case in fixed_cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique for paired comparison")

    reference = evaluate(reference_agent, fixed_cases)
    candidate = evaluate(candidate_agent, fixed_cases)
    reference_by_id = {case.case_id: case for case in reference.cases}
    candidate_by_id = {case.case_id: case for case in candidate.cases}
    improved = regressed = unchanged = 0
    for case_id in ids:
        before = reference_by_id[case_id].passed
        after = candidate_by_id[case_id].passed
        if after and not before:
            improved += 1
        elif before and not after:
            regressed += 1
        else:
            unchanged += 1

    paired_deltas = [
        float(candidate_by_id[case_id].passed) - float(reference_by_id[case_id].passed)
        for case_id in ids
    ]
    interval = None
    if paired_deltas:
        rng = random.Random(seed)
        n = len(paired_deltas)
        bootstrap_means = sorted(
            sum(paired_deltas[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(bootstrap_samples)
        )
        interval = (
            _percentile(bootstrap_means, 0.025),
            _percentile(bootstrap_means, 0.975),
        )

    capabilities = set(reference.by_capability) | set(candidate.by_capability)
    deltas = {
        capability: (
            float(candidate.by_capability.get(capability, {}).get("accuracy", 0.0))
            - float(reference.by_capability.get(capability, {}).get("accuracy", 0.0))
        )
        for capability in sorted(capabilities)
    }
    return AgentComparisonReport(
        reference=reference,
        candidate=candidate,
        improved=improved,
        regressed=regressed,
        unchanged=unchanged,
        accuracy_delta=candidate.accuracy - reference.accuracy,
        by_capability_delta=deltas,
        bootstrap_95_ci=interval,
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


@dataclass(frozen=True)
class LessonPromotion:
    """Auditable result of promoting a strategy from externally graded cases."""

    promoted: bool
    lesson_id: int | None
    capability: str
    supporting_case_ids: tuple[str, ...]
    evidence: str


def promote_lesson_from_evaluation(
    memory: SQLiteMemory,
    report: EvaluationReport,
    *,
    capability: str,
    lesson: str,
    grader_id: str,
    case_ids: Iterable[str],
    minimum_cases: int = 3,
) -> LessonPromotion:
    """Promote a candidate lesson only when independent graders passed enough cases.

    Candidate lesson text is supplied by the experimenter, never generated or
    self-certified by the agent. Every cited case must exist in the report,
    match the requested capability, and pass its external grader.
    """
    fixed_ids = tuple(dict.fromkeys(case_ids))
    if minimum_cases < 1:
        raise ValueError("minimum_cases must be at least one")
    if not capability.strip() or not lesson.strip() or not grader_id.strip():
        raise ValueError("capability, lesson, and grader_id are required")
    if len(fixed_ids) < minimum_cases:
        raise ValueError("not enough distinct evaluation cases to validate a lesson")

    by_id = {case.case_id: case for case in report.cases}
    if len(by_id) != len(report.cases):
        raise ValueError("evaluation report contains duplicate case IDs")
    missing = [case_id for case_id in fixed_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"unknown evaluation case IDs: {missing}")
    selected = [by_id[case_id] for case_id in fixed_ids]
    if any(case.capability != capability for case in selected):
        raise ValueError("all supporting cases must match the lesson capability")
    failed = [case.case_id for case in selected if not case.passed]
    if failed:
        raise ValueError(f"failed evaluation cases cannot validate a lesson: {failed}")

    evidence = (
        f"External evaluation {grader_id}: {len(selected)}/{len(selected)} "
        f"evaluation cases passed; case IDs: {', '.join(fixed_ids)}."
    )
    lesson_id = memory.record_lesson(
        capability=capability,
        lesson=lesson,
        evidence=evidence,
        source=grader_id,
        validated=True,
    )
    return LessonPromotion(
        promoted=True,
        lesson_id=lesson_id,
        capability=capability,
        supporting_case_ids=fixed_ids,
        evidence=evidence,
    )
