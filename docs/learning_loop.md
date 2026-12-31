# Evidence-gated learning loop

OpenAGI distinguishes three kinds of persistent information:

1. **Episodes** record what the agent answered.
2. **Observations** record outputs from allowlisted tools with task, arguments,
   timestamp, and metadata. These are sourced observations, not automatically
   true statements.
3. **Validated lessons** record reusable strategies only after an external
   evaluator or human has checked supporting evidence.

## Promotion protocol

Use `evaluate` to score outputs with graders that are independent of the model.
Then call `promote_lesson_from_evaluation` with a candidate lesson, a grader
identifier, and the IDs of supporting cases. Promotion is rejected unless:

- At least three distinct cases are supplied by default.
- Every case exists in the evaluation report.
- Every case belongs to the requested capability.
- Every cited case passed its external grader.

The evidence string stored with the lesson records the grader identifier and
supporting case IDs. Later agent runs retrieve relevant validated lessons and
include their evidence and source in the reasoning context.

Example:

```python
from openagi.evaluation import EvaluationCase, evaluate, promote_lesson_from_evaluation

report = evaluate(agent, benchmark_cases)
promotion = promote_lesson_from_evaluation(
    agent.memory,
    report,
    capability="quantitative reasoning",
    lesson="Normalize units before comparing measurements.",
    grader_id="independent-units-benchmark-v1",
    case_ids=["units-01", "units-02", "units-03"],
)
```

The caller is responsible for making the grader genuinely independent and the
benchmark cases genuinely held out. Passing cases does not establish that the
lesson caused the success, generalizes to arbitrary tasks, or improves AGI.
Use paired ablations and fresh transfer benchmarks to test those claims.
Never promote a lesson merely because the agent proposed it or expressed
confidence in it.
