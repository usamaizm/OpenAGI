import json

import pytest

from openagi.core import Agent, AgentConfig
from openagi.forecasting import ForecastStore
from openagi.memory import SQLiteMemory
from openagi.models import ModelResponse


class ForecastModel:
    def __init__(self, response):
        self.response = response

    def generate(self, system, prompt):
        return ModelResponse(self.response, 0.7)


def test_forecast_is_persisted_and_resolved_once(tmp_path):
    path = tmp_path / "forecast.sqlite3"
    agent = Agent(
        model=ForecastModel(json.dumps({
            "probability": 0.8, "rationale": "The evidence favors the proposition."
        })),
        memory=SQLiteMemory(path),
        config=AgentConfig(max_tool_calls=0),
    )

    forecast = agent.predict_outcome("Will the test pass?", evidence="All checks passed locally.")
    assert forecast.probability == 0.8
    assert forecast.outcome is None

    resolved = agent.resolve_prediction(forecast.forecast_id, True)
    assert resolved.outcome is True
    assert ForecastStore(path).metrics().brier_score == pytest.approx(0.04)
    assert ForecastStore(path).metrics().resolved == 1

    with pytest.raises(ValueError, match="already been resolved"):
        agent.resolve_prediction(forecast.forecast_id, False)


def test_forecast_rejects_malformed_model_output_without_storing(tmp_path):
    path = tmp_path / "bad-forecast.sqlite3"
    agent = Agent(
        model=ForecastModel('{"probability": 4, "rationale": "bad"}'),
        memory=SQLiteMemory(path),
        config=AgentConfig(max_tool_calls=0),
    )
    with pytest.raises(ValueError, match="probability"):
        agent.predict_outcome("Will it happen?")
    assert ForecastStore(path).metrics().total == 0


def test_forecast_store_validates_resolution_and_reports_unresolved(tmp_path):
    store = ForecastStore(tmp_path / "store.sqlite3")
    forecast_id = store.create(
        question="Will it rain?", probability=0.25,
        rationale="Weak signal.", source="test",
    )
    assert store.metrics().brier_score is None
    assert len(store.recall(resolved=False)) == 1
    with pytest.raises(ValueError, match="boolean"):
        store.resolve(forecast_id, 1)
    with pytest.raises(ValueError, match="probability"):
        store.create(question="x", probability=float("nan"), rationale="y", source="z")
    with pytest.raises(KeyError, match="unknown forecast"):
        store.resolve(999, True)
