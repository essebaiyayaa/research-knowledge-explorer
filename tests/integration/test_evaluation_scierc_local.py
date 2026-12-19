"""Oracles SciERC locaux : valeurs calculées avant l'évaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.evaluation.ner import evaluate_ner_records
from rke.evaluation.relations import evaluate_re_gold_pairs, evaluate_re_pipeline


ROOT = Path(__file__).resolve().parents[2]
NER_ROOT = ROOT / "data" / "processed" / "scierc" / "v1" / "ner"
REL_ROOT = ROOT / "data" / "processed" / "scierc" / "v1" / "relations"
INTERIM = ROOT / "data" / "interim" / "scierc"


def _rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.skipif(not NER_ROOT.is_dir() or not REL_ROOT.is_dir(), reason="sorties SciERC locales absentes")
def test_oracle_ner_gold_flat_and_full_dev_test() -> None:
    """Gold BIO => 1 ; vérité complète => 804/811 en dev et 1665/1685 en test."""

    for split, numerator, denominator in (("dev", 804, 811), ("test", 1665, 1685)):
        gold = _rows(NER_ROOT / f"{split}.jsonl")
        predictions = [{"example_id": row["example_id"], "bio_tags": row["bio_tags"], "model_name": "oracle", "model_version": "1"} for row in gold]
        flat, _, _ = evaluate_ner_records(gold, predictions)
        assert flat["f1"] == 1.0
        full_by_sentence: dict[tuple[str, str], list[dict[str, object]]] = {}
        for entity in _rows(INTERIM / split / "entities.jsonl"):
            full_by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
        full_gold = [{**row, "entities": full_by_sentence.get((row["doc_id"], row["sentence_id"]), [])} for row in gold]
        full, _, _ = evaluate_ner_records(full_gold, predictions)
        assert full["precision"] == 1.0
        assert full["recall"] == pytest.approx(numerator / denominator)


@pytest.mark.skipif(not NER_ROOT.is_dir() or not REL_ROOT.is_dir(), reason="sorties SciERC locales absentes")
def test_oracle_re_gold_dev_test_and_all_no_relation() -> None:
    """Toutes les paires gold => F1=1 ; tout no_relation => rappel et F1 nuls."""

    for split, expected in (("dev", 455), ("test", 974)):
        pairs = _rows(REL_ROOT / f"{split}.jsonl")
        predictions = [{"pair_id": row["pair_id"], "label": row["label"], "score": 1.0, "model_name": "oracle", "model_version": "1"} for row in pairs]
        metrics, _, metadata = evaluate_re_gold_pairs(pairs, predictions)
        assert metadata["gold_relations"] == expected
        assert metrics["strict"]["f1"] == 1.0 and metrics["bounds_only"]["f1"] == 1.0
        no_relation = [{**row, "label": "no_relation"} for row in predictions]
        empty_metrics, _, _ = evaluate_re_gold_pairs(pairs, no_relation)
        assert empty_metrics["strict"]["recall"] == 0.0 and empty_metrics["strict"]["f1"] == 0.0


@pytest.mark.skipif(not NER_ROOT.is_dir() or not REL_ROOT.is_dir(), reason="sorties SciERC locales absentes")
def test_oracle_pipeline_flat_bio_entities_and_oriented_inverse_dev_test() -> None:
    """BIO plat + gold relations : P=1 et R=(455-8)/455, (974-8)/974 ; inversion orientée est fausse."""

    for split, total, unavailable in (("dev", 455, 8), ("test", 974, 8)):
        pairs = _rows(REL_ROOT / f"{split}.jsonl")
        predicted_entities = []
        for row in _rows(NER_ROOT / f"{split}.jsonl"):
            for entity in row["entities"]:
                predicted_entities.append({
                    "entity_id": entity["entity_id"], "doc_id": row["doc_id"], "sentence_id": row["sentence_id"], "token_start": entity["token_start"], "token_end": entity["token_end"], "type": entity["type"], "score": 1.0, "model_name": "oracle", "model_version": "1", "is_gold": False,
                })
        predicted_relations = [
            {**row, "score": 1.0, "model_name": "oracle", "model_version": "1", "is_gold": False}
            for row in _rows(INTERIM / split / "relations.jsonl")
        ]
        metrics, _, _ = evaluate_re_pipeline(pairs, predicted_entities, predicted_relations)
        assert metrics["strict"]["precision"] == 1.0
        assert metrics["strict"]["recall"] == pytest.approx((total - unavailable) / total)
        assert metrics["gold_relations_with_endpoint_outside_flat_bio"] == unavailable
    pairs = _rows(REL_ROOT / "dev.jsonl")
    oriented = next(row for row in pairs if row["label"] not in {"no_relation", "COMPARE", "CONJUNCTION"})
    inverse = next(row for row in pairs if row["head"]["entity_id"] == oriented["tail"]["entity_id"] and row["tail"]["entity_id"] == oriented["head"]["entity_id"])
    metrics, _, _ = evaluate_re_gold_pairs(pairs, [{"pair_id": inverse["pair_id"], "label": oriented["label"], "score": 1.0, "model_name": "oracle", "model_version": "1"}])
    assert metrics["strict"]["f1"] == 0.0
