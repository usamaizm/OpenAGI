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


## Optional independent review

Pass a separately configured model as `verifier` when constructing `Agent`.
After the answer is generated, the reviewer receives the task, answer, and tool
observations and must return JSON with a boolean `supported` field and a list
of concrete `issues`. The result is exposed as `AgentResult.verified` and
`AgentResult.verification`.

A missing reviewer leaves verification as `None`. Invalid reviewer output
also leaves the answer unverified and adds a limitation. A negative review
does not silently rewrite the answer; it flags the concern for a subsequent
evidence-gathering or repair step. A positive review means only that the
reviewer found no issue—it is not external factual validation. Use a genuinely
different model/provider where possible and measure false acceptance and
false rejection on independently labelled examples.
