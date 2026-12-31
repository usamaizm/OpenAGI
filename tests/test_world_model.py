import pytest

from openagi.world_model import WorldModel


def test_world_model_preserves_provenance_and_conflicting_claims(tmp_path):
    world = WorldModel(tmp_path / "world.sqlite3")
    first = world.add_fact(
        subject="Acme", relation="headquarters", object="Stockton",
        source="company filing", confidence=0.9,
    )
    second = world.add_fact(
        subject="Acme", relation="headquarters", object="Oakland",
        source="news report", confidence=0.6,
    )

    recalled = world.recall("Acme headquarters")
    conflicts = world.conflicts_for("Acme", "headquarters")

    assert {fact.fact_id for fact in recalled} == {first, second}
    assert len(conflicts) == 1
    assert {conflicts[0][0].object, conflicts[0][1].object} == {"Stockton", "Oakland"}
    assert {conflicts[0][0].source, conflicts[0][1].source} == {
        "company filing", "news report"
    }


def test_world_model_validates_claims_and_confidence(tmp_path):
    world = WorldModel(tmp_path / "validation.sqlite3")
    with pytest.raises(ValueError, match="required"):
        world.add_fact(subject=" ", relation="located_in", object="Earth", source="test")
    for value in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="confidence"):
            world.add_fact(
                subject="Mars", relation="has_water", object="unknown",
                source="test", confidence=value,
            )


def test_world_model_recall_limit_and_empty_query(tmp_path):
    world = WorldModel(tmp_path / "limits.sqlite3")
    world.add_fact(subject="A", relation="is", object="one", source="test")
    world.add_fact(subject="B", relation="is", object="two", source="test")
    assert len(world.recall("", 1)) == 1
    assert world.recall("", 0) == []
    assert world.recall("no matching entity") == []
