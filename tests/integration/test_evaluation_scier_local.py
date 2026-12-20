"""Oracles SciER locaux : sautés si les fichiers préparés sont absents."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.evaluation.ner import evaluate_ner_records
from rke.evaluation.relations import evaluate_re_gold_pairs, evaluate_re_pipeline


ROOT = Path(__file__).resolve().parents[2]
NER_ROOT = ROOT / "data" / "processed" / "scier" / "v1" / "ner"
REL_ROOT = ROOT / "data" / "processed" / "scier" / "v1" / "relations"
INTERIM = ROOT / "data" / "interim" / "scier"
pytestmark = pytest.mark.integration


def _rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _missing() -> bool:
    return not NER_ROOT.is_dir() or not REL_ROOT.is_dir()


@pytest.mark.skipif(_missing(), reason="sorties SciER locales absentes")
def test_oracle_ner_gold_flat_and_full_dev_test_ood() -> None:
    for split in ("dev", "test", "test_ood"):
        gold = _rows(NER_ROOT / f"{split}.jsonl")
        predictions = [
            {"example_id": row["example_id"], "bio_tags": row["bio_tags"], "model_name": "oracle", "model_version": "1"}
            for row in gold
        ]
        flat, _, _ = evaluate_ner_records(gold, predictions)
        assert flat["f1"] == 1.0 and flat["recall"] == 1.0
        full_by_sentence: dict[tuple[str, str], list[dict[str, object]]] = {}
        for entity in _rows(INTERIM / split / "entities.jsonl"):
            full_by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
        full_gold = [{**row, "entities": full_by_sentence.get((row["doc_id"], row["sentence_id"]), [])} for row in gold]
        full, _, _ = evaluate_ner_records(full_gold, predictions)
        assert full["f1"] == 1.0 and full["recall"] == 1.0
        assert sum(len(row["entities"]) for row in gold) == sum(len(row["entities"]) for row in full_gold)


@pytest.mark.skipif(_missing(), reason="sorties SciER locales absentes")
def test_oracle_re_gold_unique_counts_and_all_no_relation() -> None:
    # Gold unique après dédoublonnage et conflits de labels. Comptes bruts d'audit : 8743, 1132, 1626, 582.
    expected = {"train": 8736, "dev": 1129, "test": 1625, "test_ood": 582}
    for split, unique in expected.items():
        pairs = _rows(REL_ROOT / f"{split}.jsonl")
        predictions = [
            {"pair_id": row["pair_id"], "label": row["label"], "score": 1.0, "model_name": "oracle", "model_version": "1"}
            for row in pairs
        ]
        metrics, _, metadata = evaluate_re_gold_pairs(pairs, predictions)
        assert metadata["gold_relations"] == unique
        assert metrics["strict"]["f1"] == 1.0 and metrics["bounds_only"]["f1"] == 1.0
        empty, _, _ = evaluate_re_gold_pairs(pairs, [{**row, "label": "no_relation"} for row in predictions])
        assert empty["strict"]["recall"] == 0.0 and empty["strict"]["f1"] == 0.0


@pytest.mark.skipif(_missing(), reason="sorties SciER locales absentes")
def test_oracle_pipeline_gold_entities_and_inversions() -> None:
    for split in ("dev", "test", "test_ood"):
        pairs = _rows(REL_ROOT / f"{split}.jsonl")
        predicted_entities = []
        for row in _rows(NER_ROOT / f"{split}.jsonl"):
            for entity in row["entities"]:
                predicted_entities.append(
                    {
                        "entity_id": entity["entity_id"],
                        "doc_id": row["doc_id"],
                        "sentence_id": row["sentence_id"],
                        "token_start": entity["token_start"],
                        "token_end": entity["token_end"],
                        "type": entity["type"],
                        "score": 1.0,
                        "model_name": "oracle",
                        "model_version": "1",
                        "is_gold": False,
                    }
                )
        gold_relation_ids = {row["gold_relation_id"] for row in pairs if row["gold_relation_id"]}
        predicted_relations = [
            {**row, "score": 1.0, "model_name": "oracle", "model_version": "1", "is_gold": False}
            for row in _rows(INTERIM / split / "relations.jsonl")
            if row["relation_id"] in gold_relation_ids
        ]
        metrics, _, _ = evaluate_re_pipeline(pairs, predicted_entities, predicted_relations)
        assert metrics["strict"]["precision"] == 1.0 and metrics["strict"]["recall"] == 1.0
    pairs = _rows(REL_ROOT / "dev.jsonl")
    oriented = next(row for row in pairs if row["label"] not in {"no_relation", "Compare-With", "Synonym-Of"})
    inverse = next(
        row
        for row in pairs
        if row["head"]["entity_id"] == oriented["tail"]["entity_id"] and row["tail"]["entity_id"] == oriented["head"]["entity_id"]
    )
    inverted, _, _ = evaluate_re_gold_pairs(
        pairs,
        [{"pair_id": inverse["pair_id"], "label": oriented["label"], "score": 1.0, "model_name": "oracle", "model_version": "1"}],
    )
    assert inverted["strict"]["f1"] < 1.0
    symmetric = next(row for row in pairs if row["label"] in {"Compare-With", "Synonym-Of"})
    symmetric_inverse = next(
        row
        for row in pairs
        if row["head"]["entity_id"] == symmetric["tail"]["entity_id"]
        and row["tail"]["entity_id"] == symmetric["head"]["entity_id"]
    )
    flipped = []
    for row in pairs:
        label = row["label"]
        pair_id = row["pair_id"]
        if row["gold_relation_id"] == symmetric["gold_relation_id"]:
            if pair_id == symmetric["pair_id"]:
                label = "no_relation"
            elif pair_id == symmetric_inverse["pair_id"]:
                label = symmetric["label"]
        flipped.append({"pair_id": pair_id, "label": label, "score": 1.0, "model_name": "oracle", "model_version": "1"})
    symmetric_metrics, _, metadata = evaluate_re_gold_pairs(pairs, flipped)
    assert metadata["gold_relations"] > 0
    assert symmetric_metrics["strict"]["f1"] == 1.0
