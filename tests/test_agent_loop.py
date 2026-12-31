import json

from openagi.core import Agent, AgentConfig
from openagi.memory import SQLiteMemory
from openagi.models import ModelResponse
from openagi.tools import Tool, ToolRegistry


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append((system, prompt))
        return ModelResponse(next(self.outputs), 0.8)


def registry():
    tools = ToolRegistry()
    tools.register(Tool("double", "Double an integer.", lambda value: str(int(value) * 2)))
    return tools


def test_agent_executes_allowlisted_tool_and_uses_observation(tmp_path):
    model = ScriptedModel([
        json.dumps({"tool": "double", "argument": "21"}),
        json.dumps({"tool": None, "argument": ""}),
        "The result is 42.",
    ])
    agent = Agent(
        model=model,
        memory=SQLiteMemory(tmp_path / "memory.sqlite3"),
        tools=registry(),
        config=AgentConfig(max_tool_calls=3),
    )
    result = agent.run("Double 21")

    assert result.response == "The result is 42."
    assert len(result.tool_results) == 1
    assert result.tool_results[0]["result"] == "42"
    assert "42" in model.calls[-1][1]


def test_agent_stops_at_tool_call_limit(tmp_path):
    model = ScriptedModel([
        json.dumps({"tool": "double", "argument": "2"}),
        "Finished.",
    ])
    agent = Agent(
        model=model,
        memory=SQLiteMemory(tmp_path / "memory.sqlite3"),
        tools=registry(),
        config=AgentConfig(max_tool_calls=1),
    )
    result = agent.run("Use the tool")

    assert len(result.tool_results) == 1
    assert result.response == "Finished."
    assert len(model.calls) == 2


def test_agent_does_not_execute_unregistered_tool(tmp_path):
    model = ScriptedModel([
        json.dumps({"tool": "shell", "argument": "rm -rf /"}),
        "I did not run an unregistered tool.",
    ])
    agent = Agent(
        model=model,
        memory=SQLiteMemory(tmp_path / "memory.sqlite3"),
        tools=registry(),
    )
    result = agent.run("Try a tool")
    assert result.tool_results[0]["result"].startswith("Tool error:")


def test_memory_ablation_neither_reads_nor_writes_memory(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    memory.remember("prior task", "private prior result")
    model = ScriptedModel(["Memory-free answer."])
    agent = Agent(
        model=model,
        memory=memory,
        config=AgentConfig(memory_enabled=False, max_tool_calls=0),
    )

    result = agent.run("new task")

    assert result.memories_used == 0
    assert "private prior result" not in model.calls[-1][1]
    assert memory.recall("prior task", 10)[0]["outcome"] == "private prior result"
    assert len(memory.recall("", 10)) == 1


def test_agent_stops_repeated_identical_tool_calls(tmp_path):
    repeated = json.dumps({"tool": "double", "argument": "2"})
    model = ScriptedModel([repeated, repeated, "Stopped duplicate work."])
    agent = Agent(
        model=model,
        memory=SQLiteMemory(tmp_path / "repeat.sqlite3"),
        tools=registry(),
        config=AgentConfig(max_tool_calls=5),
    )

    result = agent.run("Use the tool")

    assert len(result.tool_results) == 1
    assert result.tool_results[0]["result"] == "4"
    assert any("repeated an identical tool call" in item for item in result.limitations)
    assert len(model.calls) == 3


def test_agent_persists_tool_observations_and_reuses_them_on_later_runs(tmp_path):
    memory = SQLiteMemory(tmp_path / "world-state.sqlite3")
    first_model = ScriptedModel([
        json.dumps({"tool": "double", "argument": "21"}),
        "The tool returned 42.",
    ])
    first = Agent(
        model=first_model, memory=memory, tools=registry(),
        config=AgentConfig(max_tool_calls=1),
    )
    first.run("Double 21")

    second_model = ScriptedModel(["I found the earlier tool observation."])
    second = Agent(
        model=second_model, memory=memory, tools=registry(),
        config=AgentConfig(max_tool_calls=0),
    )
    second.run("Double 21")

    assert "Prior sourced observations" in second_model.calls[-1][1]
    assert "42" in second_model.calls[-1][1]
    observations = memory.recall_observations("Double 21")
    assert len(observations) == 1
    assert observations[0]["tool"] == "double"


def test_evaluation_does_not_write_tool_observations(tmp_path):
    memory = SQLiteMemory(tmp_path / "heldout-observations.sqlite3")
    model = ScriptedModel([
        json.dumps({"tool": "double", "argument": "3"}),
        "Result is 6.",
    ])
    agent = Agent(
        model=model, memory=memory, tools=registry(),
        config=AgentConfig(max_tool_calls=1),
    )

    agent.run("held out task", record_experience=False)

    assert memory.recall_observations("held out task") == []


def test_agent_uses_only_externally_validated_relevant_lessons(tmp_path):
    memory = SQLiteMemory(tmp_path / "lesson-context.sqlite3")
    memory.record_lesson(
        capability="arithmetic",
        lesson="Check units before multiplying quantities.",
        evidence="Passed held-out dimensional analysis cases.",
        source="independent-grader-v1",
        validated=True,
    )
    model = ScriptedModel(["I will check units first."])
    agent = Agent(
        model=model, memory=memory,
        config=AgentConfig(max_tool_calls=0),
    )

    agent.run("arithmetic multiplying quantities")

    prompt = model.calls[-1][1]
    assert "Check units before multiplying quantities." in prompt
    assert "independent-grader-v1" in prompt



def test_agent_exposes_bounded_structured_plan_execution(tmp_path):
    from openagi.planning import PlanStep

    agent = Agent(
        model=ScriptedModel(["Done."]),
        memory=SQLiteMemory(tmp_path / "planned.sqlite3"),
        tools=registry(),
    )
    report = agent.run_plan([
        PlanStep("double", "double", "9"),
        PlanStep("again", "double", "{{double}}", ("double",)),
    ])

    assert report.succeeded
    assert report.by_id["double"].output == "18"
    assert report.by_id["again"].output == "36"



def test_agent_uses_sourced_world_facts_and_memory_ablation_hides_them(tmp_path):
    from openagi.world_model import WorldModel

    memory = SQLiteMemory(tmp_path / "world-context.sqlite3")
    world = WorldModel(memory.path)
    world.add_fact(
        subject="Mercury", relation="orbital_period", object="88 Earth days",
        source="astronomical reference", confidence=0.99,
    )
    model = ScriptedModel(["Mercury's orbital period is about 88 Earth days."])
    agent = Agent(
        model=model, memory=memory, world_model=world,
        config=AgentConfig(max_tool_calls=0),
    )
    agent.run("What is Mercury orbital period?")
    assert "astronomical reference" in model.calls[-1][1]
    assert "88 Earth days" in model.calls[-1][1]

    isolated_model = ScriptedModel(["No stored world facts were supplied."])
    isolated = Agent(
        model=isolated_model, memory=memory, world_model=world,
        config=AgentConfig(memory_enabled=False, max_tool_calls=0),
    )
    isolated.run("What is Mercury orbital period?")
    assert "88 Earth days" not in isolated_model.calls[-1][1]


def test_agent_plan_observations_are_persisted_with_step_provenance(tmp_path):
    from openagi.planning import PlanStep

    memory = SQLiteMemory(tmp_path / "plan-observations.sqlite3")
    agent = Agent(
        model=ScriptedModel(["Done."]), memory=memory, tools=registry(),
    )
    agent.run_plan([PlanStep("double", "double", "11")])

    observations = memory.recall_observations("structured plan")
    assert len(observations) == 1
    assert observations[0]["tool"] == "double"
    assert observations[0]["argument"] == "11"
    assert observations[0]["observation"] == "22"


def test_agent_plan_can_disable_observation_writes(tmp_path):
    from openagi.planning import PlanStep

    memory = SQLiteMemory(tmp_path / "plan-readonly.sqlite3")
    agent = Agent(
        model=ScriptedModel(["Done."]), memory=memory, tools=registry(),
    )
    agent.run_plan([PlanStep("double", "double", "11")], record_experience=False)
    assert memory.recall_observations("structured plan") == []



def test_agent_proposes_validated_plan_without_executing_it(tmp_path):
    proposed = json.dumps({"steps": [
        {"id": "first", "tool": "double", "argument": "7", "depends_on": []},
        {"id": "second", "tool": "double", "argument": "{{first}}", "depends_on": ["first"]},
    ]})
    model = ScriptedModel([proposed])
    agent = Agent(
        model=model, memory=SQLiteMemory(tmp_path / "proposal.sqlite3"),
        tools=registry(),
    )

    plan = agent.propose_plan("Double seven twice")

    assert [step.step_id for step in plan] == ["first", "second"]
    assert len(memory_observations(agent.memory)) == 0


def memory_observations(memory):
    return memory.recall_observations("")


def test_agent_rejects_model_proposals_for_unknown_tools_and_invalid_json(tmp_path):
    import pytest

    unknown = json.dumps({"steps": [
        {"id": "bad", "tool": "shell", "argument": "unsafe", "depends_on": []}
    ]})
    agent = Agent(
        model=ScriptedModel([unknown]),
        memory=SQLiteMemory(tmp_path / "unknown-plan.sqlite3"),
        tools=registry(),
    )
    with pytest.raises(ValueError, match="not allowlisted"):
        agent.propose_plan("Do unsafe work")

    malformed = Agent(
        model=ScriptedModel(["not json"]),
        memory=SQLiteMemory(tmp_path / "malformed-plan.sqlite3"),
        tools=registry(),
    )
    with pytest.raises(ValueError, match="invalid plan JSON"):
        malformed.propose_plan("Plan something")


def test_agent_rejects_non_string_proposed_tool_name(tmp_path):
    import pytest

    malformed = json.dumps({"steps": [
        {"id": "bad", "tool": ["double"], "argument": "3", "depends_on": []}
    ]})
    agent = Agent(
        model=ScriptedModel([malformed]),
        memory=SQLiteMemory(tmp_path / "non-string-tool.sqlite3"),
        tools=registry(),
    )
    with pytest.raises(ValueError, match="not allowlisted"):
        agent.propose_plan("Run the tool")


def test_optional_independent_reviewer_flags_unsupported_answer(tmp_path):
    reviewer = ScriptedModel([
        json.dumps({"supported": False, "issues": ["No evidence supports the numeric claim."]})
    ])
    agent = Agent(
        model=ScriptedModel(["The answer is 999."]),
        verifier=reviewer,
        memory=SQLiteMemory(tmp_path / "review.sqlite3"),
        config=AgentConfig(max_tool_calls=0),
    )

    result = agent.run("What is the answer?")

    assert result.response == "The answer is 999."
    assert result.verified is False
    assert "No evidence supports" in result.verification
    assert any("reviewer flagged concerns" in item for item in result.limitations)


def test_optional_reviewer_acceptance_is_not_claimed_without_reviewer(tmp_path):
    agent = Agent(
        model=ScriptedModel(["Answer."]),
        memory=SQLiteMemory(tmp_path / "no-review.sqlite3"),
        config=AgentConfig(max_tool_calls=0),
    )
    result = agent.run("Task")
    assert result.verified is None
    assert result.verification is None


def test_invalid_reviewer_output_leaves_answer_unverified(tmp_path):
    agent = Agent(
        model=ScriptedModel(["Answer."]),
        verifier=ScriptedModel(["not json"]),
        memory=SQLiteMemory(tmp_path / "bad-review.sqlite3"),
        config=AgentConfig(max_tool_calls=0),
    )
    result = agent.run("Task")
    assert result.verified is None
    assert "invalid or unreadable" in result.verification
    assert any("remains unverified" in item for item in result.limitations)
