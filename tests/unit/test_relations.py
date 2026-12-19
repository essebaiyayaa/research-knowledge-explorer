from __future__ import annotations

from copy import deepcopy

import pytest

from rke.data.relations import build_pair_records
from rke.data.validate import validate_pair_record
from rke.ids import build_entity_id, build_relation_id


RELATION_LABELS = {"USED-FOR", "COMPARE"}
SYMMETRIC_LABELS = {"COMPARE"}


def _sentence() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "corpus": "scierc",
        "split": "train",
        "doc_id": "fixture",
        "source_doc_id": "fixture",
        "sentence_id": "0",
        "tokens": ["A", "between", "B", "tail"],
        "text": "A between B tail",
    }


def _entities() -> list[dict[str, object]]:
    values = [(0, 1, "Method"), (2, 3, "Task"), (2, 4, "Material")]
    return [
        {
            "entity_id": build_entity_id("scierc", "train", "fixture", "0", index),
            "doc_id": "fixture",
            "sentence_id": "0",
            "text": " ".join(_sentence()["tokens"][start:end]),
            "type": label,
            "token_start": start,
            "token_end": end,
        }
        for index, (start, end, label) in enumerate(values)
    ]


def _relations() -> list[dict[str, object]]:
    entities = _entities()
    return [
        {
            "relation_id": build_relation_id("scierc", "train", "fixture", "0", 0),
            "head_entity_id": entities[0]["entity_id"],
            "tail_entity_id": entities[1]["entity_id"],
            "label": "USED-FOR",
        },
        {
            "relation_id": build_relation_id("scierc", "train", "fixture", "0", 1),
            "head_entity_id": entities[1]["entity_id"],
            "tail_entity_id": entities[2]["entity_id"],
            "label": "COMPARE",
        },
    ]


def test_exhaustive_oriented_pairs_preserve_gold_and_overlap() -> None:
    sentence, entities, relations = _sentence(), _entities(), _relations()
    records, _ = build_pair_records([sentence], entities, relations, {entity["entity_id"] for entity in entities}, RELATION_LABELS, SYMMETRIC_LABELS)
    assert len(records) == 3 * 2
    by_direction = {(record["head"]["entity_id"], record["tail"]["entity_id"]): record for record in records}
    oriented = by_direction[(entities[0]["entity_id"], entities[1]["entity_id"])]
    inverted = by_direction[(entities[1]["entity_id"], entities[0]["entity_id"])]
    assert oriented["label"] == "USED-FOR"
    assert inverted["label"] == "no_relation"
    assert oriented["gold_relation_id"] is not None
    symmetric_forward = by_direction[(entities[1]["entity_id"], entities[2]["entity_id"])]
    symmetric_reverse = by_direction[(entities[2]["entity_id"], entities[1]["entity_id"])]
    assert (symmetric_forward["label"], symmetric_reverse["label"]) == ("COMPARE", "COMPARE")
    assert symmetric_forward["spans_overlap"] is True
    assert symmetric_forward["distance"] == 0
    assert symmetric_forward["tokens_between"] == []
    assert oriented["distance"] == 1
    assert oriented["tokens_between"] == ["between"]
    for relation in relations:
        assert any(
            row["label"] == relation["label"]
            and row["head"]["entity_id"] == relation["head_entity_id"]
            and row["tail"]["entity_id"] == relation["tail_entity_id"]
            for row in records
        )
    validate_pair_record(oriented, entities, sentence, RELATION_LABELS, SYMMETRIC_LABELS)


def test_pair_validation_rejects_invalid_label() -> None:
    sentence, entities, relations = _sentence(), _entities(), _relations()
    records, _ = build_pair_records([sentence], entities, relations, set(), RELATION_LABELS, SYMMETRIC_LABELS)
    record = deepcopy(records[0])
    record["label"] = "UNKNOWN"
    with pytest.raises(ValueError, match="inventaire"):
        validate_pair_record(record, entities, sentence, RELATION_LABELS, SYMMETRIC_LABELS)


