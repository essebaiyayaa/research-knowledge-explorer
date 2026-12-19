"""Cas RE calculables à la main : orientation, symétrie et négatifs."""

from __future__ import annotations

import pytest

from rke.evaluation.relations import evaluate_re_gold_pairs


def _pair(pair_id: str, head: tuple[int, int, str], tail: tuple[int, int, str], label: str, relation_id: str | None) -> dict[str, object]:
    return {"pair_id": pair_id, "example_id": "scierc/dev/doc/0", "label": label, "gold_relation_id": relation_id, "head": {"token_start": head[0], "token_end": head[1], "type": head[2]}, "tail": {"token_start": tail[0], "token_end": tail[1], "type": tail[2]}}


def _pred(pair_id: str, label: str, seed: int = 1) -> dict[str, object]:
    return {"pair_id": pair_id, "label": label, "score": 1.0, "model_name": "fixture", "model_version": "1", "seed": seed}


def _pairs() -> list[dict[str, object]]:
    # r0 est orientée A->B ; r1 est symétrique B<->C et partage son relation_id.
    return [
        _pair("scierc/dev/doc/0#p0-1", (0, 1, "Method"), (2, 3, "Task"), "USED-FOR", "scierc/dev/doc/0#r0"),
        _pair("scierc/dev/doc/0#p1-0", (2, 3, "Task"), (0, 1, "Method"), "no_relation", None),
        _pair("scierc/dev/doc/0#p1-2", (2, 3, "Task"), (4, 5, "Task"), "COMPARE", "scierc/dev/doc/0#r1"),
        _pair("scierc/dev/doc/0#p2-1", (4, 5, "Task"), (2, 3, "Task"), "COMPARE", "scierc/dev/doc/0#r1"),
    ]


def test_orientation_symmetry_and_absent_pair_are_scored_by_relation() -> None:
    """Deux gold : orientation correcte et symétrie inversée donnent TP=2; inverse orientée donne F1=0."""
    metrics, _, metadata = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p0-1", "USED-FOR"), _pred("scierc/dev/doc/0#p2-1", "COMPARE")])
    assert metadata["gold_relations"] == 2 and metrics["strict"]["f1"] == 1.0
    inverted, _, _ = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p1-0", "USED-FOR")])
    assert inverted["strict"]["f1"] == 0.0
    no_relation, _, _ = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p0-1", "no_relation")])
    assert no_relation["strict"]["recall"] == 0.0 and no_relation["strict"]["f1"] == 0.0


def test_unknown_label_and_two_seeds_are_separate_runs() -> None:
    """UNKNOWN produit FP=1; deux appels avec seeds distinctes ne se mélangent pas."""
    metrics, errors, _ = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p0-1", "UNKNOWN")])
    assert metrics["strict"]["fp"] == 1 and any(error["kind"] == "unknown_relation_label" for error in errors)
    first, _, _ = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p0-1", "USED-FOR", 1)])
    second, _, _ = evaluate_re_gold_pairs(_pairs(), [_pred("scierc/dev/doc/0#p0-1", "USED-FOR", 2)])
    assert first == second


def test_re_prediction_duplicates_and_other_split_are_rejected() -> None:
    """Le doublon exact compte une fois, le contradictoire et le split test bloquent."""
    prediction = _pred("scierc/dev/doc/0#p0-1", "USED-FOR")
    metrics, errors, _ = evaluate_re_gold_pairs(_pairs(), [prediction, prediction])
    assert metrics["strict"]["f1"] > 0.0 and errors[0]["kind"] == "exact_duplicate"
    with pytest.raises(ValueError, match="contradictoire"):
        evaluate_re_gold_pairs(_pairs(), [prediction, {**prediction, "label": "no_relation"}])
    with pytest.raises(ValueError, match="autre split"):
        evaluate_re_gold_pairs(_pairs(), [{**prediction, "pair_id": "scierc/test/doc/0#p0-1"}])


def test_min_score_filters_relation_prediction() -> None:
    """Une relation score=0,2 sous seuil 0,5 devient no_relation : F1=0."""
    prediction = {**_pred("scierc/dev/doc/0#p0-1", "USED-FOR"), "score": 0.2}
    metrics, _, _ = evaluate_re_gold_pairs(_pairs(), [prediction], min_score=0.5)
    assert metrics["strict"]["f1"] == 0.0
