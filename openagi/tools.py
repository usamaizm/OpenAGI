"""Explicitly registered tools; no arbitrary shell or code execution."""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[str], str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def describe(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def execute(self, name: str, argument: str) -> str:
        if name not in self._tools:
            raise KeyError(f"Tool is not allowlisted: {name}")
        return self._tools[name].run(argument)


_ALLOWED_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> str:
    """Evaluate bounded arithmetic without eval(), names, or function calls."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string")
    if len(expression) > 256:
        raise ValueError("Expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 64:
        raise ValueError("Expression is too complex")

    def checked(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Only real numeric arithmetic is supported")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite numeric values are not supported")
        if abs(value) > 1e100:
            raise ValueError("Result is too large")
        return value

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return checked(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                if not isinstance(right, int) or abs(right) > 8:
                    raise ValueError("Exponent must be an integer with magnitude at most 8")
            return checked(_ALLOWED_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return checked(_ALLOWED_UNARY[type(node.op)](visit(node.operand)))
        raise ValueError("Only basic numeric arithmetic is supported")

    return str(visit(tree))


def default_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate basic numeric arithmetic.", safe_calculate))
    return registry
