# Bounded dependency-aware planning

OpenAGI's planning module accepts a structured sequence of `PlanStep` values.
Each step names one allowlisted tool, a string argument, and optional prerequisite
step IDs. A later step can consume a prerequisite's output with `{{step_id}}`.

Before any tool runs, validation rejects duplicate IDs, unknown dependencies,
undeclared output references, cycles, malformed steps, and plans over the
configured step limit. Execution follows input order among ready steps. A failed
step blocks its dependants, while independent steps can continue. Identical
tool/argument pairs are suppressed.

```python
from openagi.planning import PlanStep, execute_plan
from openagi.tools import default_tools

report = execute_plan(default_tools(), [
    PlanStep("sum", "calculator", "6 * 7"),
])
```

This is deterministic orchestration, not autonomous long-horizon intelligence.
The module does not infer a plan, guarantee tool correctness, or sandbox a tool
implementation beyond the registry's allowlist. Keep tools narrow and
permissioned; evaluate plans on held-out multi-step tasks.
