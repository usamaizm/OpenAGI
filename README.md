# OpenAGI

**An experimental research codebase for investigating general-purpose intelligence.**

OpenAGI is an attempt to build and evaluate an integrated cognitive architecture—not a claim that AGI has been achieved.

## What is in this first implementation

- A single cognitive orchestration loop: task context → model → evaluation metadata → persistent experience.
- A provider-independent language-model interface, with an explicit offline placeholder.
- Persistent SQLite episodic memory with lexical baseline and an injectable semantic embedding adapter.
- Provenance-preserving storage and retrieval of tool observations.
- A separate validated-lesson store that rejects unverified self-reflections and feeds externally verified strategies back into later runs.
- Evidence-gated lesson promotion from multiple externally graded benchmark cases, with grader and case provenance.
- Held-out retrieval evaluation with precision@k, recall@k, and mean reciprocal rank.
- An allowlisted tool registry and a restricted arithmetic tool (no arbitrary shell or code execution).
- A bounded dependency-aware plan executor with DAG validation, explicit output handoffs, duplicate suppression, and failed-step isolation.
- A CLI, packaging metadata, starter tests, and a research agenda.

Validated lessons must be explicitly marked as validated by an external grader or human; the agent cannot promote its own guesses into trusted skills. Evaluation runs remain read-only with respect to experience and observation memory.\n\nThe implementation is deliberately transparent about its limits. The offline model is not an intelligent model, lexical memory is not semantic memory, and the current agent does not yet implement a learned world model, continual parameter learning, model-generated plan synthesis, robust autonomous planning, or multimodal perception.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
```

## Run

```bash
openagi "Develop and compare hypotheses for why a system failed"
```

The default offline adapter demonstrates the orchestration and memory plumbing only. To conduct meaningful capability experiments, implement a `LanguageModel` adapter for a model you can run and evaluate.

## Test

```bash
pytest
```

## Research principles

1. Measure generalization on held-out tasks; do not infer intelligence from fluent output.
2. Track calibration, transfer, sample efficiency, long-horizon success, and recovery from failure.
3. Compare against model-only baselines and component ablations.
4. Keep autonomous actions permissioned and bounded.
5. Sandbox, test, review, and make reversible any model-proposed code or policy changes.

See [docs/planning.md](docs/planning.md) for bounded multi-step execution. See [docs/learning_loop.md](docs/learning_loop.md) for the evidence-gated skill promotion protocol, and [docs/research_agenda.md](docs/research_agenda.md) for the research hypotheses and experimental requirements.

## Status

This is the first engineering foundation, not AGI. The path to general intelligence remains an open scientific problem. Contributions should include reproducible experiments and honest reporting of limitations.
