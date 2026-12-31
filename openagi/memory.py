"""Small persistent episodic memory backed by SQLite."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any


_TOKEN = re.compile(r"[a-z0-9]+")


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
        return db

    def remember(self, task: str, outcome: str, metadata: dict[str, Any] | None = None) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO episodes(created_at, task, outcome, metadata) VALUES (?, ?, ?, ?)",
                (time.time(), task, outcome, json.dumps(metadata or {}, sort_keys=True)),
            )
            return int(cur.lastrowid)

    def recall(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:
        """Return recent episodes for an empty query, otherwise lexical matches.

        This intentionally remains a transparent lexical baseline, not semantic
        memory. Unlike the original implementation, unrelated zero-score
        episodes are excluded and older matching episodes are not hidden by a
        fixed recent-row candidate window.
        """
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
