from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]
GRAPH_ROOT = ROOT / "data" / "processed" / "scierc" / "v1" / "graph"


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.skipif(not GRAPH_ROOT.exists(), reason="export graphe SciERC local absent")
def test_scierc_graph_export_validates_and_filters_generic() -> None:
    names = {"document": "documents", "sentence": "sentences", "entity": "entities", "relation": "relations"}
    records = {
        singular: _records(GRAPH_ROOT / f"{plural}.jsonl")
        for singular, plural in names.items()
    }
    for singular, values in records.items():
        schema = json.loads((ROOT / "schemas" / f"graph_{singular}_record.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        assert all(not list(validator.iter_errors(value)) for value in values)
    entity_ids = {record["entity_id"] for record in records["entity"]}
    assert all(record["original_type"] != "Generic" for record in records["entity"])
    assert all("-" not in record["graph_label"] for record in records["relation"])
    assert all(record["head_entity_id"] in entity_ids and record["tail_entity_id"] in entity_ids for record in records["relation"])
    keys = {(record["head_entity_id"], record["tail_entity_id"], record["original_label"]) for record in records["relation"]}
    assert len(keys) == len(records["relation"])
    full_length_to_shortstr2 = [
        record
        for record in records["relation"]
        if record["head_entity_id"] == "scierc/train/IJCAI_2013_5_abs/7#e3"
        and record["tail_entity_id"] == "scierc/train/IJCAI_2013_5_abs/7#e0"
        and record["original_label"] == "USED-FOR"
    ]
    assert len(full_length_to_shortstr2) == 1
