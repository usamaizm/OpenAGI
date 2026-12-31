# OpenAGI research agenda

## Research objective

Investigate architectures that support broad task competence, adaptation, transfer,
long-horizon planning, and learning from experience. AGI is not a solved engineering
specification; this repository makes no claim that its current implementation is AGI.

## Integrated hypothesis

A useful research system needs a closed cognitive cycle:

1. **Perception and task representation** — turn observations into explicit state.
2. **World model** — represent entities, relations, uncertainty, and causal hypotheses.
3. **Reasoning** — combine learned statistical representations with explicit operations.
4. **Planning** — generate candidate actions and predict consequences.
5. **Action** — use a narrow, permissioned tool interface.
6. **Evaluation** — compare outcomes with predictions and task criteria.
7. **Memory and learning** — retain episodes and update strategies based on measured feedback.
8. **Metacognition** — estimate uncertainty, detect failure, and request evidence.

The current code implements only a small, inspectable orchestration baseline, SQLite
episodic memory, a model interface, and a safe arithmetic tool. The other capabilities
are research hypotheses, not completed features.

## Experimental requirements

- Establish held-out task sets before tuning.
- Measure success rate, calibration, sample efficiency, transfer, recovery from errors,
  and long-horizon completion.
- Compare against a model-only baseline and ablations of memory, tools, and planning.
- Record model versions, prompts, datasets, seeds, costs, and failures.
- Do not treat self-reported confidence or fluent explanations as evidence of competence.
- Keep model-generated code and policy changes sandboxed, reviewed, tested, and reversible.

## Next technical research questions

- Which state representation best supports cross-domain transfer?
- How should a system learn reusable skills from successful and failed episodes?
- How can a world model represent causal uncertainty and update from interventions?
- Which planning methods improve long-horizon reliability without unbounded search?
- How can evaluations detect contamination and distinguish memorization from transfer?
