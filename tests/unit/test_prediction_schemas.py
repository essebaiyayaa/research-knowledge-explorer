"""Les formats de prédiction documentés sont validables par JSON Schema."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]


def test_synthetic_prediction_fixtures_validate_their_declared_schema() -> None:
    ner_schema = Draft202012Validator(json.loads((ROOT / "schemas" / "ner_prediction.json").read_text(encoding="utf-8")))
    re_schema = Draft202012Validator(json.loads((ROOT / "schemas" / "re_pair_prediction.json").read_text(encoding="utf-8")))
    fixture = ROOT / "tests" / "fixtures" / "predictions"
    ner = json.loads((fixture / "ner_valid.jsonl").read_text(encoding="utf-8"))
    re = json.loads((fixture / "re_valid.jsonl").read_text(encoding="utf-8"))
    assert list(ner_schema.iter_errors(ner)) == []
    assert list(re_schema.iter_errors(re)) == []
    entity_schema = Draft202012Validator(json.loads((ROOT / "schemas" / "entity_record.json").read_text(encoding="utf-8")))
    relation_schema = Draft202012Validator(json.loads((ROOT / "schemas" / "relation_record.json").read_text(encoding="utf-8")))
    pipeline_entities = [json.loads(line) for line in (fixture / "pipeline_entities_valid.jsonl").read_text(encoding="utf-8").splitlines()]
    pipeline_relations = [json.loads(line) for line in (fixture / "pipeline_relations_valid.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(not list(entity_schema.iter_errors(row)) for row in pipeline_entities)
    assert all(not list(relation_schema.iter_errors(row)) for row in pipeline_relations)
