"""OpenAGI: experimental cognitive architecture research."""

from .core import Agent, AgentConfig, AgentResult
from .memory import EmbeddingProvider, SemanticSQLiteMemory, SQLiteMemory

__all__ = [
    "Agent",
    "AgentConfig",
    "AgentResult",
    "SQLiteMemory",
    "SemanticSQLiteMemory",
    "EmbeddingProvider",
]
__version__ = "0.1.0"
