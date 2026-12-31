import pytest

from openagi.planning import PlanStep, execute_plan, validate_plan
from openagi.tools import Tool, ToolRegistry


def registry():
    tools = ToolRegistry()
    tools.register(Tool("double", "Double an integer.", lambda value: str(int(value) * 2)))
    tools.register(Tool("add", "Add two integers.", lambda value: str(sum(map(int, value.split(","))))))
    return tools


def test_plan_executes_dependencies_and_substitutes_outputs():
    report = execute_plan(registry(), [
        PlanStep("first", "double", "21"),
        PlanStep("second", "add", "{{first}},8", ("first",)),
    ])

    assert report.succeeded
    assert report.by_id["first"].output == "42"
    assert report.by_id["second"].output == "50"


def test_failed_dependency_is_skipped_but_independent_lane_runs():
    tools = registry()
    report = execute_plan(tools, [
        PlanStep("bad", "missing", "x"),
        PlanStep("blocked", "double", "{{bad}}", ("bad",)),
        PlanStep("independent", "double", "5"),
    ])

    assert report.by_id["bad"].status == "failed"
    assert report.by_id["blocked"].status == "skipped"
    assert report.by_id["independent"].output == "10"


def test_plan_rejects_cycles_unknown_and_undeclared_references():
    with pytest.raises(ValueError, match="cycle"):
        validate_plan([
            PlanStep("a", "double", "1", ("b",)),
            PlanStep("b", "double", "2", ("a",)),
        ])
    with pytest.raises(ValueError, match="unknown dependencies"):
        validate_plan([PlanStep("a", "double", "1", ("missing",))])
    with pytest.raises(ValueError, match="undeclared dependencies"):
        validate_plan([
            PlanStep("a", "double", "1"),
            PlanStep("b", "double", "{{a}}"),
        ])


def test_plan_rejects_duplicate_ids_and_excessive_size():
    with pytest.raises(ValueError, match="duplicate plan step id"):
        validate_plan([
            PlanStep("same", "double", "1"),
            PlanStep("same", "double", "2"),
        ])
    with pytest.raises(ValueError, match="execution limit"):
        validate_plan([PlanStep(str(i), "double", str(i)) for i in range(3)], max_steps=2)


def test_plan_suppresses_duplicate_actions():
    report = execute_plan(registry(), [
        PlanStep("one", "double", "3"),
        PlanStep("two", "double", "3"),
    ])
    assert report.by_id["one"].status == "succeeded"
    assert report.by_id["two"].status == "skipped"
    assert "duplicate" in report.by_id["two"].error
