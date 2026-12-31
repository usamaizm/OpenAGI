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
