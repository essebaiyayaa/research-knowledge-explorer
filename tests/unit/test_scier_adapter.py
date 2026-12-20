"""Adaptateur SciER sur une mini-fixture synthétique, sans phrase du corpus."""

from __future__ import annotations

import json
from pathlib import Path

from rke.data.adapters import ScierAdapter
from rke.data.ner import bio_to_spans, build_ner_examples
from rke.data.relations import build_pair_records
from rke.ids import safe_source_id


ROOT = Path(__file__).resolve().parents[2]
LABELS = json.loads((ROOT / "configs" / "datasets" / "scier_labels.json").read_text(encoding="utf-8"))


def _documents() -> list[dict[str, object]]:
    path = ROOT / "tests" / "fixtures" / "synthetic_scier_adapter.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_converts_global_inclusive_spans_to_local_exclusive_and_keeps_source_doc_id() -> None:
    result = ScierAdapter().adapt_documents(_documents(), "train")
    sentence = result["sentences"][0]
    assert sentence["source_doc_id"] == "Paper (1)"
    assert sentence["doc_id"] == safe_source_id("Paper (1)")
    assert sentence["doc_id"] != sentence["source_doc_id"]
    first, last = result["entities"][0], result["entities"][1]
    assert (first["source_token_start"], first["source_token_end_inclusive"]) == (0, 1)
    assert (first["token_start"], first["token_end"]) == (0, 2)
    assert result["sentences"][1]["sentence_token_offset"] == 2
    assert (last["source_token_start"], last["source_token_end_inclusive"]) == (2, 2)
    assert (last["token_start"], last["token_end"]) == (0, 1)
    assert last["text"] == "tests"
    assert last["type"] == "Task"


def test_ood_split_stays_distinct_from_test() -> None:
    adapter = ScierAdapter()
    test_rows = adapter.adapt_documents(_documents(), "test")
    ood_rows = adapter.adapt_documents(_documents(), "test_ood")
    assert {row["split"] for row in test_rows["sentences"]} == {"test"}
    assert {row["split"] for row in ood_rows["sentences"]} == {"test_ood"}
    assert test_rows["sentences"][0]["sentence_id"] == ood_rows["sentences"][0]["sentence_id"]
    assert test_rows["entities"][0]["entity_id"] != ood_rows["entities"][0]["entity_id"]
    assert "/test/" in test_rows["entities"][0]["entity_id"]
    assert "/test_ood/" in ood_rows["entities"][0]["entity_id"]


def test_bio_round_trip_keeps_every_synthetic_entity() -> None:
    adapted = ScierAdapter().adapt_documents(_documents(), "dev")
    examples, dropped = build_ner_examples(adapted["sentences"], adapted["entities"])
    assert dropped == []
    assert sum(len(example["entities"]) for example in examples) == len(adapted["entities"])
    for example in examples:
        decoded = bio_to_spans(example["bio_tags"])
        projected = [
            {"token_start": entity["token_start"], "token_end": entity["token_end"], "type": entity["type"]}
            for entity in example["entities"]
        ]
        assert decoded == projected


def test_symmetric_pairs_keep_gold_relations_and_reject_false_no_relation() -> None:
    adapted = ScierAdapter().adapt_documents(_documents(), "dev")
    bio_ids = {entity["entity_id"] for entity in adapted["entities"]}
    records, details = build_pair_records(
        adapted["sentences"],
        adapted["entities"],
        adapted["relations"],
        bio_ids,
        set(LABELS["relation_labels"]),
        set(LABELS["symmetric_relation_labels"]),
    )
    gold_ids = {relation["relation_id"] for relation in adapted["relations"]}
    paired_ids = {record["gold_relation_id"] for record in records if record["gold_relation_id"]}
    assert paired_ids == gold_ids
    by_direction = {(record["head"]["entity_id"], record["tail"]["entity_id"]): record for record in records}
    oriented = next(relation for relation in adapted["relations"] if relation["label"] == "Used-For")
    inverse = by_direction[(oriented["tail_entity_id"], oriented["head_entity_id"])]
    assert inverse["label"] == "no_relation"
    symmetric = next(relation for relation in adapted["relations"] if relation["label"] == "Compare-With")
    forward = by_direction[(symmetric["head_entity_id"], symmetric["tail_entity_id"])]
    reverse = by_direction[(symmetric["tail_entity_id"], symmetric["head_entity_id"])]
    assert (forward["label"], reverse["label"]) == ("Compare-With", "Compare-With")
    assert forward["is_symmetric_label"] is True and reverse["is_symmetric_label"] is True
    false_negatives = [
        record
        for record in records
        if record["label"] == "no_relation"
        and (record["head"]["entity_id"], record["tail"]["entity_id"])
        in {
            (relation["head_entity_id"], relation["tail_entity_id"])
            for relation in details["deduplicated_relations"]
        }
    ]
    assert false_negatives == []
