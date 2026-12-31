from openagi.core import Agent, AgentConfig
from openagi.evaluation import EvaluationCase, evaluate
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
