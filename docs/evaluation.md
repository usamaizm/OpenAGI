# Capability evaluation protocol

OpenAGI must not claim progress based on fluent output, self-reported confidence,
or demonstrations selected after seeing model behavior. Use held-out cases and
independent graders.

## Running the harness

The `openagi.evaluation` module accepts an agent and a collection of
`EvaluationCase` objects. Each case has a stable ID, task, capability label,
and grader function. The report includes overall accuracy, per-capability
accuracy, mean reported confidence, and a Brier-style confidence error.

## Experimental discipline

1. Define the capability and success criterion before running the model.
2. Keep a held-out test split that is not used to tune prompts or tools.
3. Record model/checkpoint, adapter version, prompts, tool policy, seed where
   supported, and dataset revision alongside results.
4. Compare against a simple baseline and ablations (for example, memory off).
5. Report failures and uncertainty, not only aggregate scores.
6. Do not treat a model's confidence as calibrated until calibration is
   independently established.
7. Re-run tests after changes and retain prior results for regression analysis.

## What this does not establish

A benchmark score is not proof of AGI. Narrow benchmarks can be gamed, graders
can be wrong, and performance can fail to transfer to unfamiliar tasks. A
credible generality claim requires broad, contamination-resistant evaluations
across domains, adaptation to novel tasks, robust long-horizon behavior, and
independent replication.
