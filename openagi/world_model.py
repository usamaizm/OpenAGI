"""Evidence-indexed relational world state with explicit provenance.

This is a lightweight fact store, not a learned causal or predictive world model.
Contradictory claims are retained side by side rather than silently overwritten.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class WorldFact:
    fact_id: int
    created_at: float
    subject: str
    relation: str
    object: str
    source: str
    confidence: float


class WorldModel:
    """Persist sourced relational claims and expose disagreements explicitly."""

    def __init__(self, path: str | Path = "openagi_memory.sqlite3") -> None:
        self.path = str(path)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS world_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    subject TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    object TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1)
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_world_facts_subject_relation "
                "ON world_facts(subject, relation)"
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _fact(row: sqlite3.Row) -> WorldFact:
        return WorldFact(
            fact_id=int(row["id"]),
            created_at=float(row["created_at"]),
            subject=row["subject"],
            relation=row["relation"],
            object=row["object"],
            source=row["source"],
            confidence=float(row["confidence"]),
        )

    def add_fact(
        self, *, subject: str, relation: str, object: str,
        source: str, confidence: float = 0.5,
    ) -> int:
        """Append a sourced claim; never replace a conflicting prior claim."""
        fields = (subject, relation, object, source)
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise ValueError("subject, relation, object, and source are required")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a finite number between 0 and 1")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a finite number between 0 and 1")
        with self._connect() as db:
            cursor = db.execute(
                """INSERT INTO world_facts
                   (created_at, subject, relation, object, source, confidence)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (time.time(), subject.strip(), relation.strip(), object.strip(),
                 source.strip(), confidence),
            )
            return int(cursor.lastrowid)

    def recall(self, query: str = "", limit: int = 8) -> list[WorldFact]:
        """Retrieve relevant claims; equal triples from different sources remain distinct."""
        if limit <= 0:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM world_facts ORDER BY id DESC"
            ).fetchall()
        terms = set(_TOKEN.findall(query.lower()))
        if not terms:
            return [self._fact(row) for row in rows[:limit]]
        ranked = []
        for row in rows:
            searchable = set(_TOKEN.findall(
                " ".join(row[key] for key in ("subject", "relation", "object", "source")).lower()
            ))
            score = len(terms & searchable)
            if score:
                ranked.append((score, row["id"], self._fact(row)))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    def conflicts_for(self, subject: str, relation: str) -> tuple[tuple[WorldFact, WorldFact], ...]:
        """Return pairs of claims that disagree on the same subject/relation."""
        with self._connect() as db:
            rows = db.execute(
                """SELECT * FROM world_facts
                   WHERE lower(subject) = lower(?) AND lower(relation) = lower(?)
                   ORDER BY id DESC""",
                (subject.strip(), relation.strip()),
            ).fetchall()
        facts = [self._fact(row) for row in rows]
        pairs = []
        for index, left in enumerate(facts):
            for right in facts[index + 1:]:
                if left.object.casefold() != right.object.casefold():
                    pairs.append((left, right))
        return tuple(pairs)
