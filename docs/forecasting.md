# Probabilistic forecasting and outcome feedback

OpenAGI can now create explicit probabilistic forecasts and resolve them against
later observations. This separates predictions from stored facts and makes
prediction quality measurable.

## Basic use

```python
from openagi import Agent

agent = Agent()
forecast = agent.predict_outcome(
    "Will the service recover after the configuration change?",
    evidence="The previous health check failed; the change has been applied.",
)
print(forecast.forecast_id, forecast.probability, forecast.rationale)

# Resolve only after observing the actual outcome.
agent.resolve_prediction(forecast.forecast_id, outcome=True)
print(agent.forecast_store.metrics())
```

Forecasts are stored in the same SQLite database as the agent's memory by
default. An optional `forecast_store` can be injected into `Agent` to use a
separate ledger. Each forecast can be resolved only once. Unresolved forecasts
are excluded from scoring, and malformed model output is rejected rather than
silently converted into a probability.

## Metrics

The store reports the number of forecasts, number resolved, mean predicted
probability, observed event frequency, and Brier score:

`mean((probability - outcome)^2)`

Lower Brier scores are better. Scores should be reported with sample sizes and
sliced by task domain and forecast horizon; aggregate scores can hide poor
calibration in important subgroups.

## Limits and next experiments

This is a forecast ledger and scoring loop, not a learned world model. It does
not automatically update model weights, infer causal structure, or guarantee
that forecasts are calibrated. Forecast quality depends on the model, question
framing, evidence quality, and outcome labels.

Next experiments should compare model-only predictions with predictions that
use retrieved episodes, sourced world facts, and causal hypotheses. Use
time-separated holdouts, preregistered questions, explicit resolution criteria,
and independent outcome sources. Measure Brier score, log loss, calibration,
discrimination, and performance by horizon. Do not tune against the same
forecasts used for final reporting.
