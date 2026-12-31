from openagi.core import Agent
from openagi.memory import SQLiteMemory
from openagi.tools import safe_calculate
import pytest


def test_agent_persists_experience(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    agent = Agent(memory=memory)
    first = agent.run("Explore causal reasoning")
    second = agent.run("Explore causal reasoning")
    assert first.response
    assert second.memories_used >= 1


def test_empty_task_rejected():
    with pytest.raises(ValueError):
        Agent().run("  ")


def test_safe_calculator():
    assert safe_calculate("(2 + 3) * 4") == "20"
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo unsafe')")
