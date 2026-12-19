from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from rke.data.adapters import SciercAdapter, analyze_scierc_overlaps


ROOT = Path(__file__).resolve().parents[2]


def _documents(filename: str) -> list[dict[str, object]]:
    path = ROOT / "tests" / "fixtures" / filename
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_converts_global_inclusive_spans_to_local_exclusive_records() -> None:
    result = SciercAdapter().adapt_documents(_documents("synthetic_scierc_dygie.jsonl"), "train")
    assert [record["sentence_id"] for record in result["sentences"]] == ["0", "1"]
    assert result["sentences"][0]["text"] == "A model"
    assert result["sentences"][1]["sentence_token_offset"] == 2
    first, last = result["entities"][0], result["entities"][1]
    assert (first["token_start"], first["token_end"]) == (0, 2)
    assert (last["source_token_start"], last["source_token_end_inclusive"]) == (2, 2)
    assert (last["token_start"], last["token_end"]) == (0, 1)
    assert last["text"] == "tests"


def test_emits_oriented_relation_and_schema_valid_records() -> None:
    result = SciercAdapter().adapt_documents(_documents("synthetic_scierc_dygie.jsonl"), "train")
    relation = result["relations"][0]
    assert relation["label"] == "USED-FOR"
    assert relation["head_entity_id"].endswith("/1#e0")
    assert relation["tail_entity_id"].endswith("/1#e1")
    schema = json.loads((ROOT / "schemas" / "entity_record.json").read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(result["entities"][0])) == []
    sentence_schema = json.loads((ROOT / "schemas" / "sentence_record.json").read_text(encoding="utf-8"))
    relation_schema = json.loads((ROOT / "schemas" / "relation_record.json").read_text(encoding="utf-8"))
    assert list(Draft202012Validator(sentence_schema).iter_errors(result["sentences"][0])) == []
    assert list(Draft202012Validator(relation_schema).iter_errors(relation)) == []


def test_detects_nesting_crossing_and_same_span_overlap() -> None:
    analysis = analyze_scierc_overlaps(_documents("synthetic_scierc_overlaps.jsonl"))
    assert analysis["pair_counts_by_nature"] == {
        "strict_nesting": 1,
        "partial_crossing": 1,
        "same_span_different_types": 1,
        "same_span_same_type": 0,
    }
    assert analysis["candidate_rules"]["multi_layer"]["entities_removed"] == 0
