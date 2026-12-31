""""SQLite episodic memory with lexical and optional embedding retrieval."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol, Sequence


_TOKEN = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Small adapter contract; implementations may use local or hosted models."""

    def embed(self, text: str) -> Sequence[float]:
        """Return a finite, non-empty vector for text."""
        ...


class SQLiteMemory:
    def __init__(self, path: str | Path = "openagi_memory.sqlite3") -> None:
        self.path = str(path)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    task TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_episodes_created ON episodes(created_at)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def record_observation(
        self, *, task: str, tool: str, argument: str, observation: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist a sourced environment observation separately from agent conclusions."""
        if not all(isinstance(value, str) and value.strip()
                   for value in (task, tool, observation)):
            raise ValueError("task, tool, and observation must be non-empty strings")
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    task TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    argument TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)
            cur = db.execute(
                """INSERT INTO observations
                   (created_at, task, tool, argument, observation, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (time.time(), task, tool, argument, observation,
                 json.dumps(metadata or {}, sort_keys=True)),
            )
            return int(cur.lastrowid)

    def recall_observations(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Retrieve prior tool observations with provenance, never as verified facts."""
        if limit <= 0:
            return []
        terms = set(_TOKEN.findall(query.lower()))
        with self._connect() as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'"
            ).fetchone()
            if not exists:
                return []
            rows = db.execute(
                """SELECT id, created_at, task, tool, argument, observation, metadata
                   FROM observations ORDER BY id DESC"""
            ).fetchall()
        if not terms:
            return [dict(row) for row in rows[:limit]]
        ranked = []
        for row in rows:
            text = " ".join(str(row[key]) for key in
                            ("task", "tool", "argument", "observation"))
            score = len(terms & set(_TOKEN.findall(text.lower())))
            if score:
                ranked.append((score, row["id"], dict(row)))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    def record_lesson(
        self, *, capability: str, lesson: str, evidence: str,
        source: str, validated: bool = False,
    ) -> int:
        """Store a lesson only when an external evaluator or human validates it."""
        if not validated:
            raise ValueError("lessons require explicit external validation")
        if not all(isinstance(value, str) and value.strip()
                   for value in (capability, lesson, evidence, source)):
            raise ValueError("capability, lesson, evidence, and source are required")
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS validated_lessons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    capability TEXT NOT NULL,
                    lesson TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    source TEXT NOT NULL
                )
            """)
            cur = db.execute(
                """INSERT INTO validated_lessons
                   (created_at, capability, lesson, evidence, source)
                   VALUES (?, ?, ?, ?, ?)""",
                (time.time(), capability, lesson, evidence, source),
            )
            return int(cur.lastrowid)

    def recall_lessons(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Retrieve externally validated lessons; unverified reflections are excluded."""
        if limit <= 0:
            return []
        terms = set(_TOKEN.findall(query.lower()))
        with self._connect() as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='validated_lessons'"
            ).fetchone()
            if not exists:
                return []
            rows = db.execute(
                """SELECT id, created_at, capability, lesson, evidence, source
                   FROM validated_lessons ORDER BY id DESC"""
            ).fetchall()
        if not terms:
            return [dict(row) for row in rows[:limit]]
        ranked = []
        for row in rows:
            haystack = set(_TOKEN.findall(
                (row["capability"] + " " + row["lesson"] + " " +
                 row["evidence"] + " " + row["source"]).lower()
            ))
            score = len(terms & haystack)
            if score:
                ranked.append((score, row["id"], dict(row)))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    def remember(self, task: str, outcome: str, metadata: dict[str, Any] | None = None) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO episodes(created_at, task, outcome, metadata) VALUES (?, ?, ?, ?)",
                (time.time(), task, outcome, json.dumps(metadata or {}, sort_keys=True)),
            )
            return int(cur.lastrowid)

    def recall(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Return recent episodes for an empty query, otherwise lexical matches."""
        if limit <= 0:
            return []
        terms = set(_TOKEN.findall(query.lower()))
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, created_at, task, outcome, metadata FROM episodes ORDER BY id DESC"
            ).fetchall()

        if not terms:
            return [dict(row) for row in rows[:limit]]

        scored = []
        for row in rows:
            haystack = set(_TOKEN.findall((row["task"] + " " + row["outcome"]).lower()))
            score = len(terms & haystack)
            if score:
                scored.append((score, row["id"], dict(row)))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]


class SemanticSQLiteMemory(SQLiteMemory):
    """SQLite episodic memory ranked by cosine similarity from an injected embedder.

    Embeddings are computed once when an episode is stored. The episode and its
    vector are committed in one SQLite transaction, preventing partially indexed
    memories. No model, network, or third-party package is selected implicitly.
    """

    def __init__(
        self,
        path: str | Path = "openagi_memory.sqlite3",
        *,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.embedding_provider = embedding_provider
        super().__init__(path)
        with self._connect() as db:
            # Explicitly begin before DDL: sqlite3's connection context manager
            # otherwise may not start a transaction until the first DML write.
            db.execute("BEGIN")
            db.execute("""
                CREATE TABLE IF NOT EXISTS episode_embeddings (
                    episode_id INTEGER PRIMARY KEY REFERENCES episodes(id) ON DELETE CASCADE,
                    vector TEXT NOT NULL,
                    dimensions INTEGER NOT NULL
                )
            """)
            # Migrate episodes written by SQLiteMemory before semantic retrieval
            # was enabled. The whole backfill is transactional: a provider error
            # cannot leave a database with only some legacy episodes indexed.
            legacy_rows = db.execute("""
                SELECT e.id, e.task, e.outcome
                FROM episodes AS e
                LEFT JOIN episode_embeddings AS v ON v.episode_id = e.id
                WHERE v.episode_id IS NULL
                ORDER BY e.id
            """).fetchall()
            for row in legacy_rows:
                vector = self._validated_vector(
                    self.embedding_provider.embed(row["task"] + "\n" + row["outcome"])
                )
                existing_dimensions = db.execute(
                    "SELECT DISTINCT dimensions FROM episode_embeddings"
                ).fetchall()
                if existing_dimensions and any(
                    item["dimensions"] != len(vector) for item in existing_dimensions
                ):
                    raise ValueError("embedding provider returned inconsistent vector dimensions")
                db.execute(
                    "INSERT INTO episode_embeddings(episode_id, vector, dimensions) VALUES (?, ?, ?)",
                    (row["id"], json.dumps(vector), len(vector)),
                )

    @staticmethod
    def _validated_vector(values: Sequence[float]) -> list[float]:
        vector = [float(value) for value in values]
        if not vector or any(not math.isfinite(value) for value in vector):
            raise ValueError("embeddings must be non-empty and contain only finite values")
        if not any(vector):
            raise ValueError("zero-vector embeddings cannot be ranked by cosine similarity")
        return vector

    def remember(self, task: str, outcome: str, metadata: dict[str, Any] | None = None) -> int:
        vector = self._validated_vector(self.embedding_provider.embed(task + "\n" + outcome))
        with self._connect() as db:
            dimensions = db.execute(
                "SELECT DISTINCT dimensions FROM episode_embeddings"
            ).fetchall()
            if dimensions and any(item["dimensions"] != len(vector) for item in dimensions):
                raise ValueError("embedding provider returned inconsistent vector dimensions")
            cur = db.execute(
                "INSERT INTO episodes(created_at, task, outcome, metadata) VALUES (?, ?, ?, ?)",
                (time.time(), task, outcome, json.dumps(metadata or {}, sort_keys=True)),
            )
            episode_id = int(cur.lastrowid)
            db.execute(
                "INSERT INTO episode_embeddings(episode_id, vector, dimensions) VALUES (?, ?, ?)",
                (episode_id, json.dumps(vector), len(vector)),
            )
            return episode_id

    def recall(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        if not query.strip():
            return super().recall(query, limit)
        query_vector = self._validated_vector(self.embedding_provider.embed(query))
        with self._connect() as db:
            rows = db.execute("""
                SELECT e.id, e.created_at, e.task, e.outcome, e.metadata,
                       v.vector, v.dimensions
                FROM episodes AS e
                JOIN episode_embeddings AS v ON v.episode_id = e.id
                ORDER BY e.id DESC
            """).fetchall()

        ranked: list[tuple[float, int, dict[str, Any]]] = []
        query_norm = math.sqrt(sum(value * value for value in query_vector))
        for row in rows:
            if row["dimensions"] != len(query_vector):
                raise ValueError(
                    f"embedding dimension mismatch: query has {len(query_vector)}, "
                    f"stored episode {row['id']} has {row['dimensions']}"
                )
            vector = json.loads(row["vector"])
            norm = math.sqrt(sum(value * value for value in vector))
            similarity = sum(a * b for a, b in zip(query_vector, vector)) / (query_norm * norm)
            ranked.append((similarity, row["id"], {
                key: row[key] for key in ("id", "created_at", "task", "outcome", "metadata")
            }))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit] if item[0] > 0.0]
