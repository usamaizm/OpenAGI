from openagi.memory import SQLiteMemory


def test_recall_excludes_unrelated_episodes(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    memory.remember("Plan a garden", "Plant tomatoes and herbs")
    memory.remember("Debug a network", "Inspect router logs")

    matches = memory.recall("tomatoes garden")

    assert len(matches) == 1
    assert matches[0]["task"] == "Plan a garden"


def test_recall_finds_old_relevant_episode_beyond_recent_window(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    memory.remember("Study orbital mechanics", "Review transfer trajectories")
    for index in range(30):
        memory.remember(f"Unrelated task {index}", "Discuss cooking recipes")

    matches = memory.recall("orbital transfer")

    assert len(matches) == 1
    assert matches[0]["task"] == "Study orbital mechanics"


def test_recall_empty_query_returns_recent_and_nonpositive_limit_is_empty(tmp_path):
    memory = SQLiteMemory(tmp_path / "memory.sqlite3")
    memory.remember("First task", "First outcome")
    memory.remember("Second task", "Second outcome")

    assert [item["task"] for item in memory.recall(limit=1)] == ["Second task"]
    assert memory.recall(limit=0) == []
    assert memory.recall(limit=-1) == []


class TinySemanticEmbedder:
    def embed(self, text):
        lowered = text.lower()
        if "zero" in lowered:
            return [0.0, 0.0]
        if "wide" in lowered:
            return [1.0, 0.0, 0.0]
        if any(word in lowered for word in ("car", "automobile", "vehicle")):
            return [1.0, 0.0]
        return [0.0, 1.0]


def test_semantic_memory_retrieves_synonyms_and_persists_embeddings(tmp_path):
    from openagi.memory import SemanticSQLiteMemory

    path = tmp_path / "semantic.sqlite3"
    memory = SemanticSQLiteMemory(path, embedding_provider=TinySemanticEmbedder())
    memory.remember("Car maintenance", "Rotate the tires")
    memory.remember("Dinner recipe", "Prepare vegetable soup")

    matches = memory.recall("automobile repair")

    assert [item["task"] for item in matches] == ["Car maintenance"]
    reopened = SemanticSQLiteMemory(path, embedding_provider=TinySemanticEmbedder())
    assert reopened.recall("vehicle service")[0]["task"] == "Car maintenance"


def test_semantic_memory_rejects_invalid_and_mismatched_vectors(tmp_path):
    import pytest
    from openagi.memory import SemanticSQLiteMemory

    memory = SemanticSQLiteMemory(
        tmp_path / "semantic.sqlite3", embedding_provider=TinySemanticEmbedder()
    )
    with pytest.raises(ValueError, match="zero-vector"):
        memory.remember("zero episode", "not rankable")

    memory.remember("Car maintenance", "Rotate the tires")
    with pytest.raises(ValueError, match="dimension mismatch"):
        memory.recall("wide automobile")


def test_semantic_memory_rolls_back_episode_when_embedding_insert_fails(tmp_path):
    import sqlite3
    import pytest
    from openagi.memory import SemanticSQLiteMemory

    path = tmp_path / "atomic.sqlite3"
    memory = SemanticSQLiteMemory(path, embedding_provider=TinySemanticEmbedder())
    with sqlite3.connect(path) as db:
        db.execute("""
            CREATE TRIGGER reject_embedding BEFORE INSERT ON episode_embeddings
            BEGIN
                SELECT RAISE(ABORT, 'simulated embedding write failure');
            END
        """)

    with pytest.raises(sqlite3.IntegrityError, match="simulated embedding write failure"):
        memory.remember("Car maintenance", "Rotate the tires")

    # The episode and its vector share one transaction: neither may survive alone.
    assert memory.recall("", 10) == []


def test_semantic_memory_backfills_episodes_from_lexical_memory(tmp_path):
    from openagi.memory import SemanticSQLiteMemory

    path = tmp_path / "upgrade.sqlite3"
    lexical = SQLiteMemory(path)
    lexical.remember("Car maintenance", "Rotate the tires")
    lexical.remember("Dinner recipe", "Prepare vegetable soup")

    semantic = SemanticSQLiteMemory(path, embedding_provider=TinySemanticEmbedder())

    assert [item["task"] for item in semantic.recall("automobile repair")] == [
        "Car maintenance"
    ]
    assert [item["task"] for item in semantic.recall("dinner soup")] == [
        "Dinner recipe"
    ]


def test_semantic_memory_backfill_is_atomic_when_provider_fails(tmp_path):
    import pytest
    from openagi.memory import SemanticSQLiteMemory

    class FailingEmbedder:
        def embed(self, text):
            if "Dinner" in text:
                raise RuntimeError("embedding service unavailable")
            return [1.0, 0.0]

    path = tmp_path / "failed-upgrade.sqlite3"
    lexical = SQLiteMemory(path)
    lexical.remember("Car maintenance", "Rotate the tires")
    lexical.remember("Dinner recipe", "Prepare vegetable soup")

    with pytest.raises(RuntimeError, match="embedding service unavailable"):
        SemanticSQLiteMemory(path, embedding_provider=FailingEmbedder())

    # Schema creation and vector backfill share one transaction, so a failed
    # migration leaves no partially initialized semantic index behind.
    import sqlite3
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='episode_embeddings'"
        ).fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 2


def test_semantic_memory_rejects_dimension_drift_before_writing_episode(tmp_path):
    import pytest
    from openagi.memory import SemanticSQLiteMemory

    memory = SemanticSQLiteMemory(
        tmp_path / "dimensions.sqlite3", embedding_provider=TinySemanticEmbedder()
    )
    memory.remember("Car maintenance", "Rotate the tires")

    with pytest.raises(ValueError, match="inconsistent vector dimensions"):
        memory.remember("wide vehicle maintenance", "change tires")

    assert len(memory.recall("", 10)) == 1


def test_semantic_memory_foreign_key_cascade_removes_orphaned_vectors(tmp_path):
    import sqlite3
    from openagi.memory import SemanticSQLiteMemory

    path = tmp_path / "cascade.sqlite3"
    memory = SemanticSQLiteMemory(path, embedding_provider=TinySemanticEmbedder())
    episode_id = memory.remember("Car maintenance", "Rotate the tires")

    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))
        remaining = db.execute(
            "SELECT COUNT(*) FROM episode_embeddings WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()[0]

    assert remaining == 0


def test_observation_memory_preserves_tool_provenance_and_filters_queries(tmp_path):
    memory = SQLiteMemory(tmp_path / "observations.sqlite3")
    observation_id = memory.record_observation(
        task="Check weather station",
        tool="weather_lookup",
        argument="Stockton",
        observation="Station reports light rain",
        metadata={"source": "allowlisted_tool"},
    )

    matches = memory.recall_observations("Stockton rain")

    assert len(matches) == 1
    assert matches[0]["id"] == observation_id
    assert matches[0]["tool"] == "weather_lookup"
    assert matches[0]["observation"] == "Station reports light rain"
    assert matches[0]["metadata"] == '{"source": "allowlisted_tool"}'
    assert memory.recall_observations("orbital mechanics") == []
    assert memory.recall_observations("Stockton", limit=0) == []


def test_only_externally_validated_lessons_are_stored_and_recalled(tmp_path):
    import pytest

    memory = SQLiteMemory(tmp_path / "lessons.sqlite3")
    with pytest.raises(ValueError, match="explicit external validation"):
        memory.record_lesson(
            capability="reasoning", lesson="Check units", evidence="failed example",
            source="agent reflection",
        )

    lesson_id = memory.record_lesson(
        capability="quantitative reasoning",
        lesson="Normalize units before comparing measurements",
        evidence="Passed 18 of 20 held-out unit conversion cases",
        source="evaluation-suite-v1",
        validated=True,
    )
    matches = memory.recall_lessons("unit measurements")

    assert len(matches) == 1
    assert matches[0]["id"] == lesson_id
    assert matches[0]["source"] == "evaluation-suite-v1"
    assert memory.recall_lessons("unrelated astronomy") == []
