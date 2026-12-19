"""Cas NER calculables à la main et conformité seqeval stricte."""

from __future__ import annotations

import random

import pytest
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from rke.evaluation.ner import decode_iob2_strict, evaluate_ner_records


def _gold(example_id: str = "scierc/dev/doc/0") -> dict[str, object]:
    # Gold Method sur [0,2) ; une prédiction O I-Method doit être FN=1, FP=0.
    return {"example_id": example_id, "tokens": ["a", "model", "."], "bio_tags": ["B-Method", "I-Method", "O"], "entities": [{"token_start": 0, "token_end": 2, "type": "Method"}]}


def _pred(tags: list[str], example_id: str = "scierc/dev/doc/0") -> dict[str, object]:
    return {"example_id": example_id, "bio_tags": tags, "model_name": "synthetic", "model_version": "1"}


def test_invalid_iob2_fragment_is_missed_not_false_positive() -> None:
    """Gold [0,2) Method contre `O I-Method` : TP=0, FP=0, FN=1."""
    metrics, errors, _ = evaluate_ner_records([_gold()], [_pred(["O", "I-Method", "O"])])
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (0, 0, 1)
    assert any(error["kind"] == "invalid_bio" for error in errors)


def test_b_task_i_method_keeps_only_the_valid_task_fragment() -> None:
    """`B-Task I-Method` conserve [0,1) Task et ignore le second token."""
    spans, invalid = decode_iob2_strict(["B-Task", "I-Method", "O"])
    assert spans == [{"token_start": 0, "token_end": 1, "type": "Task"}]
    assert invalid == [{"token_index": 1, "tag": "I-Method", "reason": "invalid_iob2_fragment"}]


def test_missing_phrase_empty_file_and_length_error() -> None:
    """Fichier vide : une entité gold devient FN=1, donc F1=0."""
    metrics, errors, _ = evaluate_ner_records([_gold()], [])
    assert metrics["f1"] == 0.0 and metrics["missing_prediction_phrases"] == 1
    assert errors[0]["kind"] == "missing_prediction"
    with pytest.raises(ValueError, match="Longueur bio_tags"):
        evaluate_ner_records([_gold()], [_pred(["O"])])


def test_unknown_example_duplicate_and_mixed_split_are_rejected() -> None:
    """Un identifiant non gold, contradictoire ou d'un autre split bloque la jointure."""
    with pytest.raises(ValueError, match="inconnu"):
        evaluate_ner_records([_gold()], [_pred(["O", "O", "O"], "scierc/dev/other/0")])
    duplicate = _pred(["B-Method", "I-Method", "O"])
    metrics, errors, _ = evaluate_ner_records([_gold()], [duplicate, duplicate])
    assert metrics["f1"] == 1.0 and errors[0]["kind"] == "exact_duplicate"
    contradictory = _pred(["O", "O", "O"])
    with pytest.raises(ValueError, match="contradictoire"):
        evaluate_ner_records([_gold()], [duplicate, contradictory])
    with pytest.raises(ValueError, match="autre split"):
        evaluate_ner_records([_gold()], [_pred(["O", "O", "O"], "scierc/test/doc/0")])


def test_wrong_bounds_wrong_type_and_test_ood_are_separate() -> None:
    # [1,3) Method : mauvaises bornes => FP+FN ; bon span Task : mauvais type => FP+FN.
    bounds = {**_pred(["O", "B-Method", "I-Method"]), "entities": [{"token_start": 1, "token_end": 3, "type": "Method", "score": 1.0}]}
    bounds_metrics, _, _ = evaluate_ner_records([_gold()], [bounds])
    assert (bounds_metrics["fp"], bounds_metrics["fn"]) == (1, 1)
    mismatch = {**_pred(["B-Method", "I-Method", "O"]), "entities": [{"token_start": 1, "token_end": 3, "type": "Method", "score": 1.0}]}
    with pytest.raises(ValueError, match="divergent"):
        evaluate_ner_records([_gold()], [mismatch])
    wrong_type = _pred(["B-Task", "I-Task", "O"])
    metrics, _, _ = evaluate_ner_records([_gold()], [wrong_type])
    assert (metrics["fp"], metrics["fn"]) == (1, 1)
    ood_gold = _gold("scierc/test_ood/doc/0")
    ood_metrics, _, metadata = evaluate_ner_records([ood_gold], [_pred(["B-Method", "I-Method", "O"], ood_gold["example_id"])])
    assert ood_metrics["f1"] == 1.0 and metadata["gold_examples"] == 1


def test_entity_list_requires_a_score() -> None:
    """Le format entities sans score est incomplet et doit être refusé."""
    prediction = {"example_id": "scierc/dev/doc/0", "entities": [{"token_start": 0, "token_end": 2, "type": "Method"}], "model_name": "x", "model_version": "1"}
    with pytest.raises(ValueError, match="Score obligatoire"):
        evaluate_ner_records([_gold()], [prediction])


def test_min_score_filters_entity_list_only() -> None:
    """Une entité score=0,2 sous seuil 0,5 devient absente : F1=0."""
    prediction = {"example_id": "scierc/dev/doc/0", "entities": [{"token_start": 0, "token_end": 2, "type": "Method", "score": 0.2}], "model_name": "x", "model_version": "1"}
    metrics, _, _ = evaluate_ner_records([_gold()], [prediction], min_score=0.5)
    assert metrics["f1"] == 0.0


def test_strict_converter_matches_seqeval_on_1000_seeded_sequences() -> None:
    """1 000 séquences aléatoires : P/R/F1 micro doit égaler seqeval strict IOB2."""

    rng = random.Random(314159)
    tags = ["O", "B-Method", "I-Method", "B-Task", "I-Task"]
    gold_tags = [[rng.choice(tags) for _ in range(rng.randint(1, 16))] for _ in range(1000)]
    pred_tags = [[rng.choice(tags) for _ in row] for row in gold_tags]
    gold_rows, pred_rows = [], []
    for index, (gold_row, pred_row) in enumerate(zip(gold_tags, pred_tags)):
        spans, _ = decode_iob2_strict(gold_row)
        example_id = f"scierc/dev/doc-{index}/0"
        gold_rows.append({"example_id": example_id, "tokens": ["x"] * len(gold_row), "bio_tags": gold_row, "entities": spans})
        pred_rows.append(_pred(pred_row, example_id))
    metrics, _, _ = evaluate_ner_records(gold_rows, pred_rows)
    assert metrics["precision"] == pytest.approx(precision_score(gold_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0))
    assert metrics["recall"] == pytest.approx(recall_score(gold_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0))
    assert metrics["f1"] == pytest.approx(f1_score(gold_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0))
