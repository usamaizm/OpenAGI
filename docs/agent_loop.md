# Bounded plan / act / observe loop

The agent now asks its model for a single structured tool decision, validates
that decision against the explicitly registered tool allowlist, executes at
most `AgentConfig.max_tool_calls` tools, and supplies observations to a final
answer-generation call. Invalid JSON is treated as a no-op. Unknown tools fail
closed. Tool execution is never delegated to shell commands or model-generated
Python.

This is a small, testable agent-control experiment—not a claim of planning
competence or AGI. The model still supplies the decisions; this loop does not
create new learning algorithms or update model parameters. Tool observations
are placed in the current task context and the completed episode is persisted
in SQLite. Future experiments should compare this loop against a no-tool
baseline on held-out tasks, measure success and cost, and inspect unsafe or
incorrect tool proposals.
