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
