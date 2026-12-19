from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "schemas"
FIXTURE_DIR = ROOT / "tests" / "fixtures"

FIXTURES = {
    "sentence_record": "minimal_sentences.jsonl",
    "entity_record": "minimal_entities.jsonl",
    "relation_record": "minimal_relations.jsonl",
    "document_record": "minimal_documents.jsonl",
    "resolved_entity_record": "minimal_resolved_entities.jsonl",
}


def _records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_all_fixture_records_validate_against_their_schema() -> None:
    for schema_name, fixture_name in FIXTURES.items():
        schema = json.loads((SCHEMA_DIR / f"{schema_name}.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        for record in _records(FIXTURE_DIR / fixture_name):
            assert list(validator.iter_errors(record)) == []


@pytest.mark.parametrize("field", ["score", "model_name", "model_version"])
def test_predicted_entity_requires_prediction_metadata(field: str) -> None:
    schema = json.loads((SCHEMA_DIR / "entity_record.json").read_text(encoding="utf-8"))
    record = _records(FIXTURE_DIR / "minimal_entities.jsonl")[0]
    record["is_gold"] = False
    record[field] = None
    assert list(Draft202012Validator(schema).iter_errors(record))


@pytest.mark.parametrize("field", ["score", "model_name", "model_version"])
def test_predicted_relation_requires_prediction_metadata(field: str) -> None:
    schema = json.loads((SCHEMA_DIR / "relation_record.json").read_text(encoding="utf-8"))
    record = _records(FIXTURE_DIR / "minimal_relations.jsonl")[0]
    record["is_gold"] = False
    record[field] = None
    assert list(Draft202012Validator(schema).iter_errors(record))


def test_sentence_inference_split_is_valid() -> None:
    schema = json.loads((SCHEMA_DIR / "sentence_record.json").read_text(encoding="utf-8"))
    record = _records(FIXTURE_DIR / "minimal_sentences.jsonl")[0]
    record.update({"corpus": "ingestion", "split": "inference"})
    assert list(Draft202012Validator(schema).iter_errors(record)) == []


def test_inference_split_requires_ingestion_corpus() -> None:
    schema = json.loads((SCHEMA_DIR / "sentence_record.json").read_text(encoding="utf-8"))
    record = _records(FIXTURE_DIR / "minimal_sentences.jsonl")[0]
    record["split"] = "inference"
    assert list(Draft202012Validator(schema).iter_errors(record))
