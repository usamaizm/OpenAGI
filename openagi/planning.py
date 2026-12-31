"""Validated dependency-aware plans over the allowlisted tool registry.

Plans are data, not executable code. Dependencies are explicit, execution is
bounded, and a failed prerequisite blocks only its dependants.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from .tools import ToolRegistry

_REFERENCE = re.compile(r"\{\{([A-Za-z0-9_.-]+)\}\}")


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    tool: str
    argument: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class StepResult:
    step_id: str
    status: str
    output: str = ""
    error: str = ""
    tool: str = ""
    argument: str = ""


@dataclass(frozen=True)
class PlanReport:
    results: tuple[StepResult, ...]

    @property
    def succeeded(self) -> bool:
        return bool(self.results) and all(item.status == "succeeded" for item in self.results)

    @property
    def by_id(self) -> dict[str, StepResult]:
        return {item.step_id: item for item in self.results}


def validate_plan(steps: Iterable[PlanStep], *, max_steps: int = 16) -> tuple[PlanStep, ...]:
    """Validate identity, references, dependencies, and acyclicity before execution."""
    fixed = tuple(steps)
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if len(fixed) > max_steps:
        raise ValueError(f"plan exceeds the {max_steps}-step execution limit")

    by_id: dict[str, PlanStep] = {}
    for step in fixed:
        if not isinstance(step, PlanStep):
            raise ValueError("plans must contain PlanStep values")
        if (not isinstance(step.step_id, str) or not step.step_id.strip()
                or not isinstance(step.tool, str) or not step.tool.strip()):
            raise ValueError("each plan step needs a non-empty string id and tool")
        if not isinstance(step.depends_on, tuple) or any(
            not isinstance(dep, str) or not dep.strip() for dep in step.depends_on
        ):
            raise ValueError("dependencies must be a tuple of non-empty step IDs")
        if not isinstance(step.argument, str):
            raise ValueError("step arguments must be strings")
        if step.step_id in by_id:
            raise ValueError(f"duplicate plan step id: {step.step_id}")
        if len(step.depends_on) != len(set(step.depends_on)):
            raise ValueError(f"duplicate dependency in step {step.step_id}")
        if step.step_id in step.depends_on:
            raise ValueError(f"step {step.step_id} cannot depend on itself")
        by_id[step.step_id] = step

    for step in fixed:
        missing = [dep for dep in step.depends_on if dep not in by_id]
        if missing:
            raise ValueError(f"step {step.step_id} has unknown dependencies: {missing}")
        references = _REFERENCE.findall(step.argument)
        undeclared = [ref for ref in references if ref not in step.depends_on]
        if undeclared:
            raise ValueError(
                f"step {step.step_id} references undeclared dependencies: {undeclared}"
            )

    # Kahn's algorithm catches cycles without recursion or unbounded search.
    completed: set[str] = set()
    pending = list(fixed)
    while pending:
        ready = next((step for step in pending
                      if all(dep in completed for dep in step.depends_on)), None)
        if ready is None:
            raise ValueError("plan dependencies contain a cycle")
        completed.add(ready.step_id)
        pending.remove(ready)
    return fixed


def execute_plan(
    registry: ToolRegistry,
    steps: Iterable[PlanStep],
    *,
    max_steps: int = 16,
) -> PlanReport:
    """Execute a validated DAG deterministically with bounded, allowlisted calls."""
    fixed = validate_plan(steps, max_steps=max_steps)
    completed: dict[str, StepResult] = {}
    attempted: set[tuple[str, str]] = set()
    pending = list(fixed)

    while pending:
        progress = False
        for step in tuple(pending):
            if not all(dep in completed for dep in step.depends_on):
                continue
            pending.remove(step)
            progress = True
            failed_dependencies = [
                dep for dep in step.depends_on
                if completed[dep].status != "succeeded"
            ]
            if failed_dependencies:
                completed[step.step_id] = StepResult(
                    step.step_id, "skipped",
                    error=f"blocked by failed dependencies: {failed_dependencies}",
                    tool=step.tool,
                )
                continue

            argument = _REFERENCE.sub(
                lambda match: completed[match.group(1)].output,
                step.argument,
            )
            action = (step.tool, argument)
            if action in attempted:
                completed[step.step_id] = StepResult(
                    step.step_id, "skipped", error="duplicate tool action suppressed",
                    tool=step.tool, argument=argument
                )
                continue
            attempted.add(action)
            try:
                output = registry.execute(step.tool, argument)
            except Exception as exc:
                completed[step.step_id] = StepResult(
                    step.step_id, "failed", error=f"{type(exc).__name__}: {exc}",
                    tool=step.tool, argument=argument
                )
            else:
                completed[step.step_id] = StepResult(
                    step.step_id, "succeeded", output=output,
                    tool=step.tool, argument=argument
                )
        if not progress:
            # validate_plan should make this unreachable; retain a defensive guard.
            raise RuntimeError("validated plan could not make execution progress")

    return PlanReport(tuple(completed[step.step_id] for step in fixed))
