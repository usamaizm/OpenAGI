# OpenAGI research agenda

## Research objective

Investigate architectures that support broad task competence, adaptation, transfer,
long-horizon planning, and learning from experience. AGI is not a solved engineering
specification; this repository makes no claim that its current implementation is AGI.

## Current engineering baseline

The repository now contains several connected, testable research lanes:

- **Metacognitive review:** an optional separately configured reviewer checks answer support and task completion, reports concrete concerns, and fails closed to an unverified status on malformed review output. A second model is not an independent source of truth.
- **Orchestration and action:** a bounded model-driven agent loop with an allowlisted
  tool registry, model-proposed structured plans, DAG validation, dependency-aware
  execution, duplicate suppression, and failure isolation.
- **Memory and learning:** SQLite episodic memory, sourced tool observations,
  externally validated lesson promotion, optional embedding retrieval, and paired
  memory ablations.
- **Prediction and feedback:** a persistent forecast ledger stores probabilistic predictions, resolves outcomes once, and computes Brier scores from observed outcomes. Agent predictions can be logged and later resolved; this is the first measurable prediction-error loop, not yet a learned predictive world model.
- **World state:** a persistent relational fact store that retains source and
  confidence metadata and surfaces contradictory claims instead of overwriting them.
- **Causal hypotheses:** a provenance-aware directed acyclic graph with evidence-type
  labels, confidence metadata, cycle rejection, and bounded effect traversal. Edges are
  supplied hypotheses, not causally discovered or experimentally validated mechanisms.
- **Evaluation:** externally graded capability benchmarks, calibration diagnostics,
  retrieval metrics, and paired reference/candidate comparisons.

These components provide inspectable infrastructure, not proof of general
intelligence. The world-state store is not a predictive causal model; structured
execution is not evidence of reliable autonomous long-horizon planning; and
validated lesson storage is not continual parameter learning.

## Integrated hypothesis

A useful research system needs a closed cognitive cycle:

1. **Perception and task representation** — turn observations into explicit state.
2. **World model** — represent entities, relations, uncertainty, and causal hypotheses.
3. **Reasoning** — combine learned statistical representations with explicit operations.
4. **Planning** — generate candidate actions, predict consequences, and manage dependencies.
5. **Action** — use a narrow, permissioned tool interface.
6. **Evaluation** — compare outcomes with predictions and task criteria.
7. **Memory and learning** — retain episodes and update strategies based on measured feedback.
8. **Metacognition** — estimate uncertainty, detect failure, request evidence, and subject outputs to skeptical review.

The optional reviewer currently critiques final text against the task and recorded tool observations. It does not verify facts against external reality, guarantee independence when both models share weaknesses, or automatically repair a flawed answer. Those require grounded evidence sources and measured reviewer reliability.

The current code implements parts of task orchestration, relational state, tool
execution, memory, and evaluation. Predictive world modeling, multimodal perception,
robust long-horizon search, and principled continual learning remain open research.

## Experimental requirements

- Establish held-out task sets before tuning.
- Measure success rate, calibration, sample efficiency, transfer, recovery from errors,
  and long-horizon completion.
- Compare against model-only baselines and ablations of memory, tools, and planning.
- Record model versions, prompts, datasets, seeds, costs, and failures.
- Do not treat self-reported confidence or fluent explanations as evidence of competence.
- Keep model-generated code and policy changes sandboxed, reviewed, tested, and reversible.
- Report contradictory evidence and negative results, not only aggregate wins.

## Next technical research questions

- Which state representation best supports cross-domain transfer?
- How can supplied causal hypotheses be tested against intervention datasets, calibrated,
  falsified, and used for counterfactual prediction?
- How should a system learn reusable skills from successful and failed episodes?
- Which planning methods improve long-horizon reliability without unbounded search?
- How can evaluations detect contamination and distinguish memorization from transfer?
- How can confidence estimates be calibrated against independent task outcomes?
- How can forecast errors update a predictive state model rather than merely update aggregate scores?
