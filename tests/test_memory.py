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
