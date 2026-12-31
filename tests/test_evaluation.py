from openagi.core import Agent
from openagi.evaluation import EvaluationCase, evaluate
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
