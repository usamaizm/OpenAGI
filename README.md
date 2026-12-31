# OpenAGI

**An experimental research codebase for investigating general-purpose intelligence.**

OpenAGI is an attempt to build and evaluate an integrated cognitive architecture—not a claim that AGI has been achieved.

## Implemented research infrastructure

- A bounded model-driven agent loop with explicit uncertainty and limitations, plus an optional separate-model reviewer that flags unsupported answers without treating review as proof.
- A provider-independent language-model interface and transparent offline baseline.
- SQLite episodic memory, optional embedding-based retrieval, and memory ablation evaluation.
- Provenance-preserving storage and retrieval of tool observations.
- A persistent probabilistic forecasting ledger with one-time outcome resolution and Brier-score calibration diagnostics.
- An evidence-indexed relational world-state store that preserves conflicting claims and surfaces provenance to agent reasoning.
- A provenance-aware directed acyclic graph of provisional causal hypotheses, with cycle checks and bounded effect traversal (not causal discovery).
- Evidence-gated promotion and retrieval of externally validated lessons.
- A bounded dependency-aware plan executor with DAG validation, explicit output handoffs, duplicate suppression, and failed-step isolation.
- Paired agent comparisons and per-capability benchmark deltas.
- Held-out evaluation with accuracy, confidence/Brier score, precision@k, recall@k, and mean reciprocal rank.
- An allowlisted tool registry and restricted arithmetic tool; no arbitrary shell or code execution.
- A CLI, packaging metadata, tests, and a research agenda.

The implementation is deliberately transparent about its limits. The offline model is not an intelligent model, lexical retrieval is not semantic understanding, and structured plan execution does not itself generate plans or establish long-horizon competence. A real model adapter and independent benchmarks are required for meaningful capability research.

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

The default offline adapter demonstrates orchestration and memory plumbing only. Configure an OpenAI-compatible endpoint using `OPENAGI_API_KEY`, `OPENAGI_MODEL`, and optionally `OPENAGI_BASE_URL`.

## Test

```bash
pytest
```

## Research principles

1. Measure generalization on held-out tasks; do not infer intelligence from fluent output.
2. Track calibration, transfer, sample efficiency, long-horizon success, and recovery from failure.
3. Compare candidate agents against references and component ablations.
4. Keep autonomous actions permissioned and bounded.
5. Sandbox, test, review, and make reversible any model-proposed code or policy changes.

See [docs/forecasting.md](docs/forecasting.md), [docs/world_model.md](docs/world_model.md), [docs/planning.md](docs/planning.md), [docs/evaluation.md](docs/evaluation.md), [docs/learning_loop.md](docs/learning_loop.md), and [docs/research_agenda.md](docs/research_agenda.md).

## Status

This is an evolving engineering and research foundation, not AGI. The path to general intelligence remains an open scientific problem. Contributions should include reproducible experiments and honest reporting of limitations.
