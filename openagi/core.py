"""Integrated cognitive loop: context -> deliberation -> memory."""
from __future__ import annotations

from dataclasses import dataclass, field

from .memory import SQLiteMemory
from .models import LanguageModel, model_from_env
from .tools import ToolRegistry, default_tools


@dataclass
class AgentConfig:
    system_identity: str = (
        "You are an experimental general-purpose reasoning system. "
        "State assumptions, distinguish evidence from speculation, and report uncertainty."
    )
    max_memory_items: int = 6
    max_tool_calls: int = 3


@dataclass
class AgentResult:
    task: str
    response: str
    confidence: float
    memories_used: int
    tool_results: list[dict[str, str]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


class Agent:
    """A research scaffold, not a claim of AGI."""

    def __init__(
        self,
        model: LanguageModel | None = None,
        memory: SQLiteMemory | None = None,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.model = model if model is not None else model_from_env()
        self.memory = memory or SQLiteMemory()
        self.tools = tools or default_tools()
        self.config = config or AgentConfig()

    def run(self, task: str) -> AgentResult:
        task = task.strip()
        if not task:
            raise ValueError("Task must not be empty")

        episodes = self.memory.recall(task, self.config.max_memory_items)
        memory_context = "\n".join(
            f"- Previous task: {e['task']}\n  Outcome: {e['outcome'][:500]}"
            for e in episodes
        ) or "No relevant prior episodes."
        tool_context = "\n".join(
            f"- {item['name']}: {item['description']}" for item in self.tools.describe()
        ) or "No tools available."
        prompt = (
            f"USER TASK:\n{task}\n\nRELEVANT EXPERIENCE:\n{memory_context}"
            f"\n\nAVAILABLE TOOLS:\n{tool_context}"
            "\n\nRespond with a useful solution. Explain uncertainty and what would verify the result."
        )
        response = self.model.generate(self.config.system_identity, prompt)
        limitations = []
        if response.confidence < 0.5:
            limitations.append("Confidence is not independently calibrated; verify important claims.")
        if type(self.model).__name__ == "OfflineModel":
            limitations.append("OfflineModel is a placeholder baseline, not a capable reasoning model.")

        self.memory.remember(
            task, response.text,
            {"confidence": response.confidence, "model": type(self.model).__name__},
        )
        return AgentResult(
            task=task,
            response=response.text,
            confidence=max(0.0, min(1.0, response.confidence)),
            memories_used=len(episodes),
            limitations=limitations,
        )
