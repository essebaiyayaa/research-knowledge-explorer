from __future__ import annotations

from copy import deepcopy

import pytest

from rke.data.ner import bio_to_spans, build_ner_examples, spans_to_bio, validate_declared_entity_types
from rke.data.validate import validate_ner_example


def _sentence() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "corpus": "scierc",
        "split": "train",
        "doc_id": "doc-1",
        "source_doc_id": "doc-1",
        "sentence_id": "0",
        "tokens": ["long", "entity", "tail"],
    }


def _entities() -> list[dict[str, object]]:
    return [
        {"entity_id": "scierc/train/doc-1/0#e0", "doc_id": "doc-1", "sentence_id": "0", "token_start": 0, "token_end": 3, "type": "Task"},
        {"entity_id": "scierc/train/doc-1/0#e1", "doc_id": "doc-1", "sentence_id": "0", "token_start": 1, "token_end": 2, "type": "Method"},
    ]


def test_bio_round_trip_restores_flat_entities() -> None:
    entities = [{"token_start": 0, "token_end": 2, "type": "Task"}]
    tags = spans_to_bio(["two", "tokens", "."], entities)
    assert tags == ["B-Task", "I-Task", "O"]
    assert bio_to_spans(tags) == entities


def test_build_ner_uses_public_longest_selection_and_traces_drop() -> None:
    examples, dropped = build_ner_examples([_sentence()], _entities())
    example = examples[0]
    assert example["bio_tags"] == ["B-Task", "I-Task", "I-Task"]
    assert [entity["entity_id"] for entity in example["entities"]] == ["scierc/train/doc-1/0#e0"]
    assert dropped[0]["entity_id"] == "scierc/train/doc-1/0#e1"
    assert dropped[0]["containing_entity_id"] == "scierc/train/doc-1/0#e0"
    validate_ner_example(example)


def test_rejects_partial_crossing_with_explicit_message() -> None:
    entities = _entities()
    entities[1]["token_start"] = 2
    entities[1]["token_end"] = 4
    with pytest.raises(ValueError, match="croisement partiel"):
        build_ner_examples([_sentence()], entities)


def test_rejects_inventory_declared_different_from_observed() -> None:
    with pytest.raises(ValueError, match="inventaire déclaré"):
        validate_declared_entity_types({"Task", "Method"}, ["Task"])


@pytest.mark.parametrize("mutation, message", [
    (lambda record: record.update({"bio_tags": ["O"]}), "même longueur"),
    (lambda record: record["entities"][0].update({"entity_id": "scierc/train/other/0#e0"}), "ne correspond pas"),
    (lambda record: record["bio_tags"].__setitem__(0, "O"), "sans B"),
    (lambda record: record["dropped_entities"].append(deepcopy(record["entities"][0]) | {"containing_entity_id": "scierc/train/doc-1/0#e0", "reason": "overlap_longest_span"}), "à la fois"),
])
def test_ner_validation_rejects_invalid_records(mutation, message: str) -> None:
    example, _ = build_ner_examples([_sentence()], _entities())
    record = deepcopy(example[0])
    mutation(record)
    with pytest.raises(ValueError, match=message):
        validate_ner_example(record)
