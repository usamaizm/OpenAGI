"""Explicit causal hypotheses with bounded graph queries.

Edges are researcher/model-supplied hypotheses, not discovered causal truths.
The module rejects cycles and keeps provenance on every edge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time


@dataclass(frozen=True)
class CausalEdge:
    edge_id: int
    cause: str
    effect: str
    source: str
    confidence: float
    evidence_type: str
    created_at: float


class CausalModel:
    """Persist a directed acyclic graph of provisional causal hypotheses."""

    def __init__(self, path: str | Path = "openagi_memory.sqlite3") -> None:
        self.path = str(path)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS causal_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cause TEXT NOT NULL,
                    effect TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
                    evidence_type TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(cause, effect, source, evidence_type)
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_causal_edges_cause ON causal_edges(cause)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _edge(row: sqlite3.Row) -> CausalEdge:
        return CausalEdge(
            int(row["id"]), row["cause"], row["effect"], row["source"],
            float(row["confidence"]), row["evidence_type"], float(row["created_at"]),
        )

    def _reachable(self, db: sqlite3.Connection, start: str, target: str) -> bool:
        pending, visited = [start], set()
        while pending:
            node = pending.pop()
            if node == target:
                return True
            if node in visited:
                continue
            visited.add(node)
            pending.extend(row[0] for row in db.execute(
                "SELECT effect FROM causal_edges WHERE cause = ?", (node,)
            ))
        return False

    def add_hypothesis(
        self, *, cause: str, effect: str, source: str,
        confidence: float = 0.5, evidence_type: str = "observational",
    ) -> int:
        """Add a sourced edge; evidence_type is observational or interventional."""
        fields = (cause, effect, source, evidence_type)
        if not all(isinstance(v, str) and v.strip() for v in fields):
            raise ValueError("cause, effect, source, and evidence_type are required")
        cause, effect, source, evidence_type = (v.strip() for v in fields)
        if cause.casefold() == effect.casefold():
            raise ValueError("self-causation is not allowed")
        if evidence_type not in {"observational", "interventional", "experimental"}:
            raise ValueError("unsupported evidence_type")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be finite and between 0 and 1")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and between 0 and 1")
        with self._connect() as db:
            if self._reachable(db, effect, cause):
                raise ValueError("edge would create a causal cycle")
            cursor = db.execute(
                """INSERT OR IGNORE INTO causal_edges
                   (cause, effect, source, confidence, evidence_type, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (cause, effect, source, confidence, evidence_type, time.time()),
            )
            if cursor.lastrowid:
                return int(cursor.lastrowid)
            row = db.execute(
                """SELECT id FROM causal_edges
                   WHERE cause=? AND effect=? AND source=? AND evidence_type=?""",
                (cause, effect, source, evidence_type),
            ).fetchone()
            return int(row["id"])

    def effects_of(self, cause: str, max_depth: int = 8) -> tuple[CausalEdge, ...]:
        """Return reachable edges in breadth-first order, bounded by max_depth."""
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        with self._connect() as db:
            rows = db.execute("SELECT * FROM causal_edges ORDER BY id").fetchall()
        adjacency: dict[str, list[CausalEdge]] = {}
        for row in rows:
            edge = self._edge(row)
            adjacency.setdefault(edge.cause, []).append(edge)
        queue, seen_nodes, seen_edges, result = [(cause, 0)], set(), set(), []
        while queue:
            node, depth = queue.pop(0)
            if node in seen_nodes or depth >= max_depth:
                continue
            seen_nodes.add(node)
            for edge in adjacency.get(node, []):
                if edge.edge_id not in seen_edges:
                    result.append(edge)
                    seen_edges.add(edge.edge_id)
                queue.append((edge.effect, depth + 1))
        return tuple(result)

    def edges(self) -> tuple[CausalEdge, ...]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM causal_edges ORDER BY id").fetchall()
        return tuple(self._edge(row) for row in rows)
