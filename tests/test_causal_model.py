import pytest

from openagi.causal_model import CausalModel


def test_causal_model_tracks_provenance_and_transitive_effects(tmp_path):
    model = CausalModel(tmp_path / "causal.sqlite3")
    first = model.add_hypothesis(
        cause="rain", effect="wet_roads", source="controlled study",
        confidence=0.9, evidence_type="experimental",
    )
    model.add_hypothesis(
        cause="wet_roads", effect="traffic_slowdown", source="field data",
        confidence=0.7,
    )
    edges = model.effects_of("rain")
    assert [edge.edge_id for edge in edges] == [first, 2]
    assert edges[0].evidence_type == "experimental"
    assert model.effects_of("rain", max_depth=1) == (edges[0],)


def test_causal_model_rejects_cycles_and_self_edges(tmp_path):
    model = CausalModel(tmp_path / "cycles.sqlite3")
    model.add_hypothesis(cause="A", effect="B", source="study")
    model.add_hypothesis(cause="B", effect="C", source="study")
    with pytest.raises(ValueError, match="cycle"):
        model.add_hypothesis(cause="C", effect="A", source="study")
    with pytest.raises(ValueError, match="self"):
        model.add_hypothesis(cause="A", effect="A", source="study")


def test_causal_model_validation_and_idempotency(tmp_path):
    model = CausalModel(tmp_path / "validation.sqlite3")
    first = model.add_hypothesis(cause="A", effect="B", source="study")
    again = model.add_hypothesis(cause="A", effect="B", source="study")
    assert first == again
    with pytest.raises(ValueError, match="confidence"):
        model.add_hypothesis(cause="B", effect="C", source="study", confidence=float("nan"))
    with pytest.raises(ValueError, match="evidence_type"):
        model.add_hypothesis(
            cause="B", effect="C", source="study", evidence_type="guess"
        )
