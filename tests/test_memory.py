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
