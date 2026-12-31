"""Persistent probabilistic forecasts and outcome-based calibration.

Forecasts are explicit predictions, not facts. Resolved outcomes are retained
so prediction quality can be measured rather than inferred from confidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import time


@dataclass(frozen=True)
class Forecast:
    forecast_id: int
    created_at: float
    question: str
    probability: float
    rationale: str
    source: str
    outcome: bool | None
    resolved_at: float | None


@dataclass(frozen=True)
class ForecastMetrics:
    total: int
    resolved: int
    brier_score: float | None
    mean_probability: float | None
    observed_frequency: float | None


class ForecastStore:
    """Append-only forecast ledger with one-time outcome resolution."""

    def __init__(self, path: str | Path = "openagi_memory.sqlite3") -> None:
        self.path = str(path)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    question TEXT NOT NULL,
                    probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1),
                    rationale TEXT NOT NULL,
                    source TEXT NOT NULL,
                    outcome INTEGER CHECK(outcome IN (0, 1)),
                    resolved_at REAL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_forecasts_created ON forecasts(created_at)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _record(row: sqlite3.Row) -> Forecast:
        return Forecast(
            forecast_id=int(row["id"]), created_at=float(row["created_at"]),
            question=row["question"], probability=float(row["probability"]),
            rationale=row["rationale"], source=row["source"],
            outcome=None if row["outcome"] is None else bool(row["outcome"]),
            resolved_at=None if row["resolved_at"] is None else float(row["resolved_at"]),
        )

    def create(self, *, question: str, probability: float, rationale: str,
               source: str) -> int:
        if not all(isinstance(v, str) and v.strip()
                   for v in (question, rationale, source)):
            raise ValueError("question, rationale, and source are required")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise ValueError("probability must be a finite number between 0 and 1")
        probability = float(probability)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("probability must be a finite number between 0 and 1")
        with self._connect() as db:
            cursor = db.execute(
                """INSERT INTO forecasts
                   (created_at, question, probability, rationale, source)
                   VALUES (?, ?, ?, ?, ?)""",
                (time.time(), question.strip(), probability, rationale.strip(), source.strip()),
            )
            return int(cursor.lastrowid)

    def resolve(self, forecast_id: int, outcome: bool) -> Forecast:
        if isinstance(forecast_id, bool) or not isinstance(forecast_id, int) or forecast_id <= 0:
            raise ValueError("forecast_id must be a positive integer")
        if not isinstance(outcome, bool):
            raise ValueError("outcome must be a boolean")
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE forecasts SET outcome=?, resolved_at=?
                   WHERE id=? AND outcome IS NULL""",
                (int(outcome), time.time(), forecast_id),
            )
            if cursor.rowcount != 1:
                exists = db.execute("SELECT 1 FROM forecasts WHERE id=?", (forecast_id,)).fetchone()
                if not exists:
                    raise KeyError(f"unknown forecast id: {forecast_id}")
                raise ValueError("forecast has already been resolved")
            row = db.execute("SELECT * FROM forecasts WHERE id=?", (forecast_id,)).fetchone()
        return self._record(row)

    def get(self, forecast_id: int) -> Forecast:
        with self._connect() as db:
            row = db.execute("SELECT * FROM forecasts WHERE id=?", (forecast_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown forecast id: {forecast_id}")
        return self._record(row)

    def recall(self, *, resolved: bool | None = None, limit: int = 100) -> tuple[Forecast, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return ()
        query = "SELECT * FROM forecasts"
        params: tuple[object, ...] = ()
        if resolved is True:
            query += " WHERE outcome IS NOT NULL"
        elif resolved is False:
            query += " WHERE outcome IS NULL"
        query += " ORDER BY id DESC LIMIT ?"
        params += (limit,)
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return tuple(self._record(row) for row in rows)

    def metrics(self) -> ForecastMetrics:
        with self._connect() as db:
            rows = db.execute(
                "SELECT probability, outcome FROM forecasts WHERE outcome IS NOT NULL ORDER BY id"
            ).fetchall()
            total = int(db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0])
        if not rows:
            return ForecastMetrics(total, 0, None, None, None)
        probabilities = [float(row["probability"]) for row in rows]
        outcomes = [int(row["outcome"]) for row in rows]
        return ForecastMetrics(
            total=total, resolved=len(rows),
            brier_score=sum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / len(rows),
            mean_probability=sum(probabilities) / len(rows),
            observed_frequency=sum(outcomes) / len(rows),
        )
