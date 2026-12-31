"""OpenAGI: experimental cognitive architecture research."""

from .core import Agent, AgentConfig, AgentResult
from .memory import SQLiteMemory

__all__ = ["Agent", "AgentConfig", "AgentResult", "SQLiteMemory"]
__version__ = "0.1.0"
