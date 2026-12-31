"""Command-line entry point."""
from __future__ import annotations

import argparse
from .core import Agent
from .memory import SQLiteMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OpenAGI research scaffold.")
    parser.add_argument("task", help="Task or question for the agent")
    parser.add_argument("--memory", default="openagi_memory.sqlite3", help="SQLite memory path")
    args = parser.parse_args()
    result = Agent(memory=SQLiteMemory(args.memory)).run(args.task)
    print(result.response)
    print(f"\n[confidence={result.confidence:.2f}; memories_used={result.memories_used}]")
    for limitation in result.limitations:
        print(f"[limitation] {limitation}")


if __name__ == "__main__":
    main()
