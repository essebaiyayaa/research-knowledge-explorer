"""Tests synthétiques : garbled_text et catégories de conflits d'orientation."""

from __future__ import annotations

from rke.ingestion.filtering import orientation_conflicts
from rke.ingestion.names import is_garbled_text


def test_garbled_text_positive_and_negative_cases() -> None:
    assert is_garbled_text("I J H C o O t", ["I", "J", "H", "C", "o", "O", "t"])
    assert is_garbled_text("J A T", ["J", "A", "T"])
    assert is_garbled_text("H j k l", ["H", "j", "k", "l"])
    assert not is_garbled_text("ID", ["ID"])
    assert not is_garbled_text("NER", ["NER"])
    assert not is_garbled_text("BERT", ["BERT"])
    assert not is_garbled_text("relation extraction", ["relation", "extraction"])
    assert not is_garbled_text("LLMs", ["LLMs"])


def test_orientation_conflict_categories() -> None:
    relations = [
        {"head_entity_id": "a", "tail_entity_id": "b", "label": "CONJUNCTION", "score": 0.9},
        {"head_entity_id": "b", "tail_entity_id": "a", "label": "CONJUNCTION", "score": 0.8},
        {"head_entity_id": "c", "tail_entity_id": "d", "label": "USED-FOR", "score": 0.7},
        {"head_entity_id": "d", "tail_entity_id": "c", "label": "USED-FOR", "score": 0.6},
        {"head_entity_id": "e", "tail_entity_id": "f", "label": "USED-FOR", "score": 0.9},
        {"head_entity_id": "f", "tail_entity_id": "e", "label": "PART-OF", "score": 0.8},
        {"head_entity_id": "g", "tail_entity_id": "h", "label": "USED-FOR", "score": 0.9},
    ]
    conflicts = orientation_conflicts(relations, symmetric_labels={"COMPARE", "CONJUNCTION"})
    by_category = {item["category"]: item for item in conflicts}
    assert set(by_category) == {
        "a_symmetric_both_directions",
        "b_oriented_both_directions",
        "c_different_labels",
    }
    assert len(conflicts) == 3
