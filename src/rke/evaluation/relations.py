"""Évaluation des relations sur entités gold et en pipeline."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from rke.evaluation.datasets import load_dataset_labels
from rke.evaluation.io import id_split, stable_deduplicate


def _symmetric_labels(corpus: str, pairs: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """Lit les relations symétriques dans la configuration du corpus gold."""

    config = load_dataset_labels(corpus)
    symmetric = set(config["symmetric_relation_labels"])
    declared_types = set(config["entity_types"])
    allowed_labels = set(config["relation_labels"]) | {"no_relation"}
    for row in pairs.values():
        if row["label"] not in allowed_labels:
            raise ValueError(f"Label de paire hors inventaire {corpus} : {row['label']}.")
        for endpoint in (row["head"], row["tail"]):
            if endpoint["type"] not in declared_types:
                raise ValueError(f"Type d'entité hors inventaire {corpus} : {endpoint['type']}.")
        if "is_symmetric_label" in row and bool(row["is_symmetric_label"]) != (row["label"] in symmetric):
            raise ValueError(f"is_symmetric_label incohérent avec la configuration {corpus} : {row.get('pair_id')}.")
    return symmetric


def _endpoint(entity: Mapping[str, Any], strict: bool) -> tuple[Any, ...]:
    base = (entity["token_start"], entity["token_end"])
    return (*base, entity["type"]) if strict else base


def relation_key(example_id: str, head: Mapping[str, Any], tail: Mapping[str, Any], label: str, strict: bool, symmetric_labels: set[str]) -> tuple[Any, ...]:
    head_key, tail_key = _endpoint(head, strict), _endpoint(tail, strict)
    if label in symmetric_labels:
        head_key, tail_key = sorted((head_key, tail_key))
    return example_id, head_key, label, tail_key


def _scores(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]]) -> dict[str, Any]:
    tp, fp, fn = len(gold & predicted), len(predicted - gold), len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def _gold_relation_views(pair_rows: Iterable[Mapping[str, Any]], symmetric_labels: set[str]) -> tuple[dict[str, Mapping[str, Any]], set[str]]:
    gold_by_relation: dict[str, Mapping[str, Any]] = {}
    labels: set[str] = set()
    for row in pair_rows:
        label = row["label"]
        if label == "no_relation":
            continue
        relation_id = row["gold_relation_id"]
        if not relation_id:
            raise ValueError(f"Paire positive sans gold_relation_id : {row['pair_id']}.")
        labels.add(label)
        current = gold_by_relation.get(relation_id)
        if current is None or row["pair_id"] < current["pair_id"]:
            gold_by_relation[relation_id] = row
    return gold_by_relation, labels


def evaluate_re_gold_pairs(
    pair_rows: Iterable[Mapping[str, Any]], prediction_rows: Iterable[Mapping[str, Any]], min_score: float | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Évalue des labels prédits sur les paires gold, par relation unique."""

    pairs, _ = stable_deduplicate(pair_rows, "pair_id")
    predictions, duplicate_warnings = stable_deduplicate(prediction_rows, "pair_id")
    errors: list[dict[str, Any]] = [*duplicate_warnings]
    sample_pair = next(iter(pairs.values()), None)
    if sample_pair is None:
        return {"strict": _scores(set(), set()), "bounds_only": _scores(set(), set()), "missing_pairs": 0}, errors, {}
    corpus, split = id_split(sample_pair["pair_id"])
    allowed_labels = {row["label"] for row in pairs.values()}
    symmetric_labels = _symmetric_labels(corpus, pairs)
    for pair_id, prediction in predictions.items():
        if id_split(pair_id) != (corpus, split):
            raise ValueError(f"Prédiction dans un autre split : {pair_id}.")
        if pair_id not in pairs:
            raise ValueError(f"pair_id inconnu du gold : {pair_id}.")
        if not prediction.get("model_name") or not prediction.get("model_version"):
            raise ValueError(f"model_name et model_version sont obligatoires : {pair_id}.")
    gold_by_relation, relation_labels = _gold_relation_views(pairs.values(), symmetric_labels)
    gold_strict = {relation_key(row["example_id"], row["head"], row["tail"], row["label"], True, symmetric_labels) for row in gold_by_relation.values()}
    gold_bounds = {relation_key(row["example_id"], row["head"], row["tail"], row["label"], False, symmetric_labels) for row in gold_by_relation.values()}
    pred_strict: set[tuple[Any, ...]] = set()
    pred_bounds: set[tuple[Any, ...]] = set()
    confusion: dict[str, Counter[str]] = {label: Counter() for label in sorted(allowed_labels)}
    missing_pairs = 0
    for pair_id, pair in pairs.items():
        prediction = predictions.get(pair_id)
        label = "no_relation"
        if prediction is None:
            missing_pairs += 1
        elif min_score is None or prediction.get("score", 1.0) >= min_score:
            label = prediction["label"]
        confusion[pair["label"]][label] += 1
        if label == "no_relation":
            continue
        if label not in relation_labels:
            errors.append({"kind": "unknown_relation_label", "pair_id": pair_id, "label": label})
        pred_strict.add(relation_key(pair["example_id"], pair["head"], pair["tail"], label, True, symmetric_labels))
        pred_bounds.add(relation_key(pair["example_id"], pair["head"], pair["tail"], label, False, symmetric_labels))
    strict, bounds = _scores(gold_strict, pred_strict), _scores(gold_bounds, pred_bounds)
    for variant, gold, pred in (("strict", gold_strict, pred_strict), ("bounds_only", gold_bounds, pred_bounds)):
        for item in pred - gold:
            errors.append({"kind": "relation_false_positive", "variant": variant, "key": repr(item)})
        for item in gold - pred:
            reversed_orientation = any(
                candidate[0] == item[0]
                and candidate[2] == item[2]
                and candidate[1] == item[3]
                and candidate[3] == item[1]
                and item[2] not in symmetric_labels
                for candidate in pred
            )
            errors.append({"kind": "orientation_inverted" if reversed_orientation else "relation_missed", "variant": variant, "key": repr(item)})
    by_label = {}
    for label in sorted(relation_labels):
        label_gold = {key for key in gold_strict if key[2] == label}
        label_pred = {key for key in pred_strict if key[2] == label}
        by_label[label] = _scores(label_gold, label_pred)
    return {
        "strict": strict,
        "bounds_only": bounds,
        "per_label": by_label,
        "macro_f1_secondary": sum(item["f1"] for item in by_label.values()) / len(by_label) if by_label else 0.0,
        "pair_confusion": {gold: dict(values) for gold, values in confusion.items()},
        "missing_pairs": missing_pairs,
    }, errors, {"corpus": corpus, "split": split, "gold_relations": len(gold_by_relation)}


def evaluate_re_pipeline(
    pair_rows: Iterable[Mapping[str, Any]], predicted_entities: Iterable[Mapping[str, Any]], predicted_relations: Iterable[Mapping[str, Any]], min_score: float | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Évalue des relations dont les extrémités sont des entités prédites."""

    pairs, _ = stable_deduplicate(pair_rows, "pair_id")
    entities, entity_warnings = stable_deduplicate(predicted_entities, "entity_id")
    relations, relation_warnings = stable_deduplicate(predicted_relations, "relation_id")
    errors: list[dict[str, Any]] = [*entity_warnings, *relation_warnings]
    sample = next(iter(pairs.values()), None)
    if sample is None:
        return {"strict": _scores(set(), set()), "bounds_only": _scores(set(), set())}, errors, {}
    corpus, split = id_split(sample["pair_id"])
    symmetric_labels = _symmetric_labels(corpus, pairs)
    gold_by_relation, labels = _gold_relation_views(pairs.values(), symmetric_labels)
    gold_strict = {relation_key(row["example_id"], row["head"], row["tail"], row["label"], True, symmetric_labels) for row in gold_by_relation.values()}
    gold_bounds = {relation_key(row["example_id"], row["head"], row["tail"], row["label"], False, symmetric_labels) for row in gold_by_relation.values()}
    kept_entities = {
        entity_id: entity for entity_id, entity in entities.items()
        if min_score is None or entity.get("score", 1.0) >= min_score
    }
    for entity_id, entity in entities.items():
        if id_split(entity_id) != (corpus, split):
            raise ValueError(f"Entité prédite dans un autre split : {entity_id}.")
        if entity.get("is_gold") is not False or entity.get("score") is None or not entity.get("model_name") or not entity.get("model_version"):
            raise ValueError(f"entity_record prédit invalide : {entity_id}.")
    for relation_id, relation in relations.items():
        if id_split(relation_id) != (corpus, split):
            raise ValueError(f"Relation prédite dans un autre split : {relation_id}.")
        if relation.get("is_gold") is not False or relation.get("score") is None or not relation.get("model_name") or not relation.get("model_version"):
            raise ValueError(f"relation_record prédit invalide : {relation_id}.")
    pred_strict: set[tuple[Any, ...]] = set()
    pred_bounds: set[tuple[Any, ...]] = set()
    for relation_id, relation in relations.items():
        if min_score is not None and relation.get("score", 1.0) < min_score:
            continue
        label = relation["label"]
        if label == "no_relation":
            errors.append({"kind": "pipeline_no_relation_ignored", "relation_id": relation_id})
            continue
        if label not in labels:
            errors.append({"kind": "unknown_relation_label", "relation_id": relation_id, "label": label})
        try:
            head, tail = kept_entities[relation["head_entity_id"]], kept_entities[relation["tail_entity_id"]]
        except KeyError:
            errors.append({"kind": "relation_without_kept_endpoint", "relation_id": relation_id})
            continue
        example_id = "/".join((corpus, split, head["doc_id"], head["sentence_id"]))
        pred_strict.add(relation_key(example_id, head, tail, label, True, symmetric_labels))
        pred_bounds.add(relation_key(example_id, head, tail, label, False, symmetric_labels))
    strict, bounds = _scores(gold_strict, pred_strict), _scores(gold_bounds, pred_bounds)
    for variant, gold, pred in (("strict", gold_strict, pred_strict), ("bounds_only", gold_bounds, pred_bounds)):
        errors.extend({"kind": "relation_false_positive", "variant": variant, "key": repr(item)} for item in pred - gold)
        errors.extend({"kind": "relation_missed", "variant": variant, "key": repr(item)} for item in gold - pred)
    flat_ids = {entity_id for row in pairs.values() for entity_id, present in ((row["head"]["entity_id"], row["head_in_bio"]), (row["tail"]["entity_id"], row["tail_in_bio"])) if present}
    outside_flat = [
        relation_id for relation_id, row in gold_by_relation.items()
        if row["head"]["entity_id"] not in flat_ids or row["tail"]["entity_id"] not in flat_ids
    ]
    return {
        "strict": strict,
        "bounds_only": bounds,
        "gold_relations_with_endpoint_outside_flat_bio": len(outside_flat),
        "comparison_to_gold_entities": None,
    }, errors, {"corpus": corpus, "split": split, "gold_relations": len(gold_by_relation)}
