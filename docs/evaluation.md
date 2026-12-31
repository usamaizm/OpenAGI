# Capability evaluation protocol

OpenAGI must not claim progress based on fluent output, self-reported confidence,
or demonstrations selected after seeing model behavior. Use held-out cases and
independent graders.

## Running the harness

The `openagi.evaluation` module accepts an agent and a collection of
`EvaluationCase` objects. Each case has a stable ID, task, capability label,
and grader function. The report includes overall accuracy, per-capability
accuracy, mean reported confidence, a Brier-style confidence error, and the
number of retrieved memory episodes for each case.

## Memory ablation

Set `AgentConfig(memory_enabled=False)` to disable both memory retrieval and
memory writes. This provides a clean no-memory condition for comparisons.
Run the same fixed cases with the same model, prompts, tools, and grading
criteria in both conditions; use separate fresh memory databases and control
the order of runs where possible. Compare paired case outcomes, not only
aggregate accuracy. The `memories_used` field records exposure to retrieved
episodes, not whether the model actually used them.

A valid memory experiment must seed the memory condition with prior experience
that is available before held-out transfer tasks. Do not seed it with answers
to evaluation items. Keep the held-out tasks and graders fixed across both
conditions. A gain on this benchmark would support only the tested transfer
claim, not general learning or AGI.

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


## Paired memory-ablation helper

Use `evaluate_memory_ablation(memory_agent, no_memory_agent, cases)` to run
the same fixed cases in both conditions and obtain paired counts:

- `improved`: cases passed only with memory enabled;
- `regressed`: cases passed only with memory disabled;
- `unchanged`: cases with the same pass/fail outcome;
- `accuracy_delta`: memory-on accuracy minus memory-off accuracy.

Construct the agents with separate memory stores, seed only the memory-enabled
agent before evaluation, and keep model, prompts, tools, and configuration
otherwise identical. The helper rejects shared stores, incorrect memory
settings, and duplicate case IDs. These descriptive counts are not a
significance test; report sample size and replicate across independently
designed task sets before drawing conclusions.


## Semantic memory adapter

The default `SQLiteMemory` remains the dependency-free lexical baseline.
For a controlled semantic-retrieval experiment, inject an implementation of
`EmbeddingProvider` into `SemanticSQLiteMemory`. The provider must implement
`embed(text) -> sequence[float]`; OpenAGI does not choose a model or make
network calls on its own. Episode vectors are persisted at write time and
queries are embedded at recall time, then ranked with cosine similarity.

Use the same embedding model and version for stored episodes and queries.
Vectors must be finite, non-empty, non-zero, and dimensionally consistent.
Changing embedding models requires re-embedding the stored corpus. Compare
semantic and lexical retrieval on the same held-out cases, and report provider
identity, model version, dimensions, latency, and retrieval failures. This
adapter is infrastructure for an experiment, not evidence that the agent has
acquired semantic understanding.


## Retrieval benchmark

Use `evaluate_retrieval(memory, cases, k=5)` to score a retriever against
episode IDs labelled as relevant before the run. Each `RetrievalCase` contains
a stable ID, query, and non-empty set of relevant episode IDs. The report
provides mean precision@k, recall@k, and reciprocal rank (MRR), plus per-query
results. Precision@k divides by k even when fewer than k episodes are returned;
recall@k divides by the full labelled relevant set.

To compare lexical and semantic retrieval, seed separate memory databases with
the same episodes in the same order, record the corresponding episode IDs for
each store, then evaluate the same query set and labels against both. Keep
labels independent of the retriever outputs. Report k, corpus size, provider
and embedding-model version, and latency alongside the retrieval metrics.
This benchmark evaluates retrieval quality only; it does not show that an
agent can use retrieved experience to solve a new task.


## Paired agent comparisons

Use `evaluate_agent_comparison(reference, candidate, cases)` to run the same
case IDs and external graders against two independently configured agents.
The report includes candidate wins, regressions, unchanged cases, overall
accuracy delta, and per-capability deltas. Both agents must use the same memory
enabled policy and retrieval limit; evaluation does not write held-out outcomes
to memory.

This is a descriptive paired comparison, not a significance test. Use enough
pre-registered cases, repeat across seeds where applicable, and report
uncertainty intervals before claiming a reliable improvement.


## Paired agent comparison uncertainty

`evaluate_agent_comparison` also computes a deterministic, paired bootstrap
95% interval for the candidate-minus-reference accuracy delta. Each bootstrap
replicate resamples case-level paired correctness differences, preserving the
comparison structure. Set `bootstrap_samples` (minimum 100) and `seed` to make
the procedure reproducible. Empty benchmarks return no interval. This interval
is descriptive and can be unstable on small or unrepresentative case sets; it
does not correct for benchmark contamination, grader bias, or repeated tuning
against the same held-out set.
