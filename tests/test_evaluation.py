from openagi.core import Agent, AgentConfig
from openagi.evaluation import EvaluationCase, evaluate, evaluate_memory_ablation
from openagi.memory import SQLiteMemory
from openagi.models import ModelResponse


class FixedModel:
    def __init__(self, answer="42", confidence=0.8):
        self.answer = answer
        self.confidence = confidence

    def generate(self, system, prompt):
        return ModelResponse(self.answer, self.confidence)


def test_evaluate_reports_accuracy_by_capability():
    agent = Agent(model=FixedModel())
    report = evaluate(agent, [
        EvaluationCase("math-1", "What is 6 times 7?", lambda text: "42" in text, "math"),
        EvaluationCase("logic-1", "Answer the check", lambda text: "wrong" in text, "logic"),
    ])
    assert report.total == 2
    assert report.passed == 1
    assert report.accuracy == 0.5
    assert report.by_capability["math"]["accuracy"] == 1.0
    assert report.by_capability["logic"]["accuracy"] == 0.0
    assert report.brier_score == ((0.8 - 1) ** 2 + (0.8 - 0) ** 2) / 2
    assert all(case.memories_used == 0 for case in report.cases)


def test_evaluation_records_memory_exposure(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    memory.remember("multiply numbers", "The product is 42.")
    agent = Agent(
        model=FixedModel(),
        memory=memory,
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )
    report = evaluate(agent, [
        EvaluationCase("transfer-1", "multiply numbers", lambda text: True),
    ])
    assert report.cases[0].memories_used == 1


def test_empty_evaluation_is_well_defined():
    report = evaluate(Agent(model=FixedModel()), [])
    assert report.total == 0
    assert report.accuracy == 0.0
    assert report.brier_score == 0.0


def test_invalid_case_rejected():
    import pytest
    with pytest.raises(ValueError):
        evaluate(Agent(model=FixedModel()), [
            EvaluationCase("", "task", lambda text: True)
        ])



def test_evaluation_does_not_leak_held_out_answers_into_later_cases(tmp_path):
    class RecordingModel(FixedModel):
        def __init__(self):
            super().__init__(answer="secret held-out answer")
            self.prompts = []

        def generate(self, system, prompt):
            self.prompts.append(prompt)
            return super().generate(system, prompt)

    memory = SQLiteMemory(tmp_path / "isolated.sqlite3")
    model = RecordingModel()
    agent = Agent(
        model=model,
        memory=memory,
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )

    report = evaluate(agent, [
        EvaluationCase("first", "first held-out task", lambda text: True),
        EvaluationCase("second", "second held-out task", lambda text: True),
    ])

    assert report.total == 2
    assert all(case.memories_used == 0 for case in report.cases)
    assert "first held-out task" not in model.prompts[1]
    assert "secret held-out answer" not in model.prompts[1]
    assert memory.recall("first held-out task", 10) == []


def test_evaluation_can_read_seeded_memory_without_mutating_it(tmp_path):
    memory = SQLiteMemory(tmp_path / "seeded.sqlite3")
    memory.remember("learned multiplication rule", "multiply factors to get product")
    model = FixedModel()
    agent = Agent(
        model=model,
        memory=memory,
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )

    report = evaluate(agent, [
        EvaluationCase("transfer", "learned multiplication rule", lambda text: True),
    ])

    assert report.cases[0].memories_used == 1
    assert len(memory.recall("learned multiplication rule", 10)) == 1


class MemorySensitiveModel:
    def generate(self, system, prompt):
        if "prior result: 42" in prompt:
            return ModelResponse("The answer is 42.", 0.8)
        return ModelResponse("I cannot determine the answer.", 0.4)


def test_paired_memory_ablation_reports_case_level_changes(tmp_path):
    seeded = SQLiteMemory(tmp_path / "seeded.sqlite3")
    baseline = SQLiteMemory(tmp_path / "baseline.sqlite3")
    seeded.remember("transfer multiplication", "prior result: 42")
    memory_agent = Agent(
        model=MemorySensitiveModel(),
        memory=seeded,
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )
    no_memory_agent = Agent(
        model=MemorySensitiveModel(),
        memory=baseline,
        config=AgentConfig(memory_enabled=False, max_tool_calls=0),
    )
    cases = [
        EvaluationCase(
            "transfer-1", "transfer multiplication",
            lambda text: "42" in text, "math",
        ),
        EvaluationCase(
            "unrelated-1", "unrelated task",
            lambda text: "42" in text, "math",
        ),
    ]

    report = evaluate_memory_ablation(memory_agent, no_memory_agent, cases)

    assert report.with_memory.accuracy == 0.5
    assert report.without_memory.accuracy == 0.0
    assert report.accuracy_delta == 0.5
    assert report.improved == 1
    assert report.regressed == 0
    assert report.unchanged == 1
    # Held-out cases are not written back into either store.
    assert seeded.recall("unrelated task", 10) == []
    assert baseline.recall("transfer multiplication", 10) == []


def test_paired_memory_ablation_rejects_shared_memory_and_duplicate_ids(tmp_path):
    memory = SQLiteMemory(tmp_path / "shared.sqlite3")
    memory_agent = Agent(
        model=FixedModel(), memory=memory,
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )
    no_memory_agent = Agent(
        model=FixedModel(), memory=memory,
        config=AgentConfig(memory_enabled=False, max_tool_calls=0),
    )
    import pytest
    with pytest.raises(ValueError, match="separate memory stores"):
        evaluate_memory_ablation(memory_agent, no_memory_agent, [])

    no_memory_agent.memory = SQLiteMemory(tmp_path / "separate.sqlite3")
    duplicate_cases = [
        EvaluationCase("same", "task one", lambda text: True),
        EvaluationCase("same", "task two", lambda text: True),
    ]
    with pytest.raises(ValueError, match="unique"):
        evaluate_memory_ablation(memory_agent, no_memory_agent, duplicate_cases)


def test_paired_memory_ablation_rejects_distinct_objects_for_same_database(tmp_path):
    path = tmp_path / "same.sqlite3"
    memory_agent = Agent(
        model=FixedModel(), memory=SQLiteMemory(path),
        config=AgentConfig(memory_enabled=True, max_tool_calls=0),
    )
    no_memory_agent = Agent(
        model=FixedModel(), memory=SQLiteMemory(path),
        config=AgentConfig(memory_enabled=False, max_tool_calls=0),
    )

    import pytest
    with pytest.raises(ValueError, match="different memory database paths"):
        evaluate_memory_ablation(memory_agent, no_memory_agent, [])



def test_retrieval_evaluation_scores_precision_recall_and_rank(tmp_path):
    from openagi.evaluation import RetrievalCase, evaluate_retrieval

    memory = SQLiteMemory(tmp_path / "retrieval.sqlite3")
    relevant = memory.remember("orbital mechanics", "transfer trajectory")
    memory.remember("garden planning", "plant tomatoes")
    second_relevant = memory.remember("orbital transfer", "calculate trajectory")

    report = evaluate_retrieval(memory, [
        RetrievalCase("orbit", "orbital transfer", frozenset({relevant, second_relevant})),
    ], k=2)

    assert report.total == 1
    assert report.mean_precision_at_k == 1.0
    assert report.mean_recall_at_k == 1.0
    assert report.mean_reciprocal_rank == 1.0
    assert set(report.cases[0].retrieved_episode_ids) == {relevant, second_relevant}


def test_retrieval_evaluation_validates_protocol_and_handles_empty_cases(tmp_path):
    import pytest
    from openagi.evaluation import RetrievalCase, evaluate_retrieval

    memory = SQLiteMemory(tmp_path / "retrieval.sqlite3")
    with pytest.raises(ValueError, match="k must be positive"):
        evaluate_retrieval(memory, [], k=0)
    with pytest.raises(ValueError, match="at least one relevant"):
        evaluate_retrieval(memory, [
            RetrievalCase("empty", "a query", frozenset()),
        ])
    with pytest.raises(ValueError, match="unique"):
        evaluate_retrieval(memory, [
            RetrievalCase("dup", "first query", frozenset({1})),
            RetrievalCase("dup", "second query", frozenset({2})),
        ])
    report = evaluate_retrieval(memory, [])
    assert report.total == 0
    assert report.mean_precision_at_k == 0.0
    assert report.mean_recall_at_k == 0.0
    assert report.mean_reciprocal_rank == 0.0


def test_evaluation_rejects_duplicate_ids_and_empty_capabilities():
    import pytest

    agent = Agent(model=FixedModel())
    with pytest.raises(ValueError, match="IDs must be unique"):
        evaluate(agent, [
            EvaluationCase("duplicate", "first", lambda text: True),
            EvaluationCase("duplicate", "second", lambda text: True),
        ])
    with pytest.raises(ValueError, match="non-empty capability"):
        evaluate(agent, [
            EvaluationCase("case", "task", lambda text: True, " "),
        ])


def test_lesson_promotion_requires_multiple_external_passes(tmp_path):
    from openagi.evaluation import promote_lesson_from_evaluation

    memory = SQLiteMemory(tmp_path / "promotions.sqlite3")
    agent = Agent(model=FixedModel())
    report = evaluate(agent, [
        EvaluationCase(f"units-{i}", f"unit conversion task {i}",
                       lambda text: "42" in text, "quantitative reasoning")
        for i in range(3)
    ])

    promotion = promote_lesson_from_evaluation(
        memory, report,
        capability="quantitative reasoning",
        lesson="Check units before comparing measurements.",
        grader_id="held-out-units-v1",
        case_ids=["units-0", "units-1", "units-2"],
    )

    assert promotion.promoted is True
    assert promotion.lesson_id is not None
    lessons = memory.recall_lessons("measurements units")
    assert len(lessons) == 1
    assert lessons[0]["source"] == "held-out-units-v1"
    assert "3/3 evaluation cases passed" in lessons[0]["evidence"]


def test_lesson_promotion_rejects_failed_mixed_or_insufficient_evidence(tmp_path):
    import pytest
    from openagi.evaluation import promote_lesson_from_evaluation

    memory = SQLiteMemory(tmp_path / "rejected-promotions.sqlite3")
    report = evaluate(Agent(model=FixedModel()), [
        EvaluationCase("pass-1", "task one", lambda text: True, "math"),
        EvaluationCase("pass-2", "task two", lambda text: True, "math"),
        EvaluationCase("fail-1", "task three", lambda text: False, "math"),
        EvaluationCase("logic-1", "task four", lambda text: True, "logic"),
    ])

    args = dict(
        memory=memory, report=report, capability="math",
        lesson="Use a verified arithmetic procedure.",
        grader_id="external-grader-v1",
    )
    with pytest.raises(ValueError, match="not enough distinct"):
        promote_lesson_from_evaluation(**args, case_ids=["pass-1", "pass-2"])
    with pytest.raises(ValueError, match="failed evaluation cases"):
        promote_lesson_from_evaluation(
            **args, case_ids=["pass-1", "pass-2", "fail-1"]
        )
    with pytest.raises(ValueError, match="match the lesson capability"):
        promote_lesson_from_evaluation(
            **args, case_ids=["pass-1", "pass-2", "logic-1"]
        )
    assert memory.recall_lessons("", 10) == []


def test_agent_comparison_reports_paired_candidate_gains_and_regressions():
    from openagi.evaluation import evaluate_agent_comparison

    reference = Agent(model=FixedModel(answer="unknown"), config=AgentConfig(max_tool_calls=0))
    candidate = Agent(model=FixedModel(answer="42"), config=AgentConfig(max_tool_calls=0))
    cases = [
        EvaluationCase("math", "math task", lambda text: "42" in text, "math"),
        EvaluationCase("logic", "logic task", lambda text: "yes" in text, "logic"),
    ]

    report = evaluate_agent_comparison(reference, candidate, cases)

    assert report.improved == 1
    assert report.regressed == 0
    assert report.unchanged == 1
    assert report.accuracy_delta == 0.5
    assert report.by_capability_delta == {"logic": 0.0, "math": 1.0}


def test_agent_comparison_rejects_mismatched_memory_policy():
    import pytest
    from openagi.evaluation import evaluate_agent_comparison

    reference = Agent(model=FixedModel(), config=AgentConfig(memory_enabled=True))
    candidate = Agent(model=FixedModel(), config=AgentConfig(memory_enabled=False))
    with pytest.raises(ValueError, match="same memory-enabled policy"):
        evaluate_agent_comparison(reference, candidate, [])


def test_agent_comparison_bootstrap_interval_is_paired_and_reproducible():
    from openagi.evaluation import evaluate_agent_comparison

    reference = Agent(model=FixedModel(answer="no"), config=AgentConfig(max_tool_calls=0))
    candidate = Agent(model=FixedModel(answer="42"), config=AgentConfig(max_tool_calls=0))
    cases = [
        EvaluationCase(f"case-{i}", f"task {i}", lambda text: "42" in text)
        for i in range(20)
    ]

    first = evaluate_agent_comparison(reference, candidate, cases, bootstrap_samples=500, seed=17)
    second = evaluate_agent_comparison(reference, candidate, cases, bootstrap_samples=500, seed=17)

    assert first.accuracy_delta == 1.0
    assert first.bootstrap_95_ci == (1.0, 1.0)
    assert first.bootstrap_95_ci == second.bootstrap_95_ci


def test_agent_comparison_bootstrap_handles_empty_benchmark_and_bad_protocol():
    import pytest
    from openagi.evaluation import evaluate_agent_comparison

    agent = Agent(model=FixedModel(), config=AgentConfig(max_tool_calls=0))
    empty = evaluate_agent_comparison(agent, agent, [])
    assert empty.bootstrap_95_ci is None
    with pytest.raises(ValueError, match="at least 100"):
        evaluate_agent_comparison(agent, agent, [], bootstrap_samples=99)
    with pytest.raises(ValueError, match="seed must be an integer"):
        evaluate_agent_comparison(agent, agent, [], seed="random")
