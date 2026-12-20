"""Métriques NER strictes au niveau des tokens du corpus."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

from rke.evaluation.datasets import load_dataset_labels
from rke.evaluation.io import id_split, stable_deduplicate


def decode_iob2_strict(tags: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Décode IOB2 strict en ignorant chaque fragment `I-` invalide.

    Comme `seqeval` en mode strict/IOB2, `O I-X` ne crée pas de faux positif.
    `B-X I-Y` ferme X puis ignore le fragment I-Y invalide.
    """

    spans: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    start: int | None = None
    active_type: str | None = None

    def close(end: int) -> None:
        nonlocal start, active_type
        if start is not None:
            spans.append({"token_start": start, "token_end": end, "type": active_type})
        start, active_type = None, None

    for index, tag in enumerate([*tags, "O"]):
        if tag == "O":
            prefix, entity_type = "O", None
        elif len(tag) > 2 and tag[0] in {"B", "I"} and tag[1] == "-" and tag[2:]:
            prefix, entity_type = tag[0], tag[2:]
        else:
            close(index)
            invalid.append({"token_index": index, "tag": tag, "reason": "invalid_tag"})
            continue
        if prefix == "O":
            close(index)
        elif prefix == "B":
            close(index)
            start, active_type = index, entity_type
        elif start is not None and active_type == entity_type:
            continue
        else:
            close(index)
            invalid.append({"token_index": index, "tag": tag, "reason": "invalid_iob2_fragment"})
    return spans, invalid


def _span_key(example_id: str, span: Mapping[str, Any]) -> tuple[str, int, int, str]:
    return example_id, int(span["token_start"]), int(span["token_end"]), str(span["type"])


def _scores(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]]) -> dict[str, float | int]:
    true_positive = len(gold & predicted)
    false_positive = len(predicted - gold)
    false_negative = len(gold - predicted)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": true_positive, "fp": false_positive, "fn": false_negative, "precision": precision, "recall": recall, "f1": f1}


def _per_type(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]]) -> dict[str, dict[str, float | int]]:
    types = sorted({item[3] for item in gold | predicted})
    return {
        entity_type: _scores({item for item in gold if item[3] == entity_type}, {item for item in predicted if item[3] == entity_type})
        for entity_type in types
    }


def evaluate_ner_records(
    gold_rows: Iterable[Mapping[str, Any]], prediction_rows: Iterable[Mapping[str, Any]], min_score: float | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Évalue les prédictions NER et retourne métriques, erreurs, métadonnées."""

    gold_by_id, _ = stable_deduplicate(gold_rows, "example_id")
    predictions, duplicate_warnings = stable_deduplicate(prediction_rows, "example_id")
    errors: list[dict[str, Any]] = [*duplicate_warnings]
    gold_corpus_split = {(id_split(identifier)) for identifier in gold_by_id}
    corpora = {corpus for corpus, _split in gold_corpus_split}
    if len(corpora) != 1:
        raise ValueError(f"Les fichiers gold NER mélangent plusieurs corpus : {sorted(corpora)}.")
    declared_types = set(load_dataset_labels(next(iter(corpora)))["entity_types"])
    for gold in gold_by_id.values():
        for entity in gold["entities"]:
            if entity["type"] not in declared_types:
                raise ValueError(f"Type d'entité hors inventaire : {entity['type']}.")
    for identifier, prediction in predictions.items():
        if id_split(identifier) not in gold_corpus_split:
            raise ValueError(f"Prédiction dans un autre split : {identifier}.")
        if identifier not in gold_by_id:
            raise ValueError(f"example_id inconnu du gold : {identifier}.")
        if not prediction.get("model_name") or not prediction.get("model_version"):
            raise ValueError(f"model_name et model_version sont obligatoires : {identifier}.")

    gold_spans: set[tuple[Any, ...]] = set()
    predicted_spans: set[tuple[Any, ...]] = set()
    gold_tags: list[str] = []
    predicted_tags: list[str] = []
    missing_phrases = 0
    for identifier, gold in gold_by_id.items():
        tokens = gold["tokens"]
        gold_entities = gold["entities"]
        gold_spans.update(_span_key(identifier, entity) for entity in gold_entities)
        gold_tags.extend(gold["bio_tags"])
        prediction = predictions.get(identifier)
        if prediction is None:
            missing_phrases += 1
            predicted_tags.extend(["O"] * len(tokens))
            errors.append({"kind": "missing_prediction", "example_id": identifier})
            continue
        has_tags = "bio_tags" in prediction
        has_entities = "entities" in prediction
        if not has_tags and not has_entities:
            raise ValueError(f"bio_tags ou entities absent : {identifier}.")
        if has_tags:
            tags = prediction["bio_tags"]
            if len(tags) != len(tokens):
                raise ValueError(f"Longueur bio_tags différente des tokens : {identifier}.")
            spans, invalid = decode_iob2_strict(tags)
            predicted_tags.extend(tags)
            if invalid:
                errors.extend({"kind": "invalid_bio", "example_id": identifier, **item} for item in invalid)
            if has_entities:
                entities = prediction["entities"]
                supplied = {_span_key(identifier, entity) for entity in entities}
                decoded = {_span_key(identifier, entity) for entity in spans}
                if supplied != decoded:
                    raise ValueError(f"bio_tags et entities divergent : {identifier}.")
        else:
            spans = prediction["entities"]
            predicted_tags.extend(["O"] * len(tokens))
        for span in spans:
            if not has_tags and ("score" not in span or span["score"] is None):
                raise ValueError(f"Score obligatoire pour une entité prédite : {identifier}.")
            score = span.get("score")
            if not has_tags and min_score is not None and score < min_score:
                continue
            if not (0 <= span["token_start"] < span["token_end"] <= len(tokens)):
                raise ValueError(f"Span prédit hors bornes : {identifier}.")
            predicted_spans.add(_span_key(identifier, span))

    metrics = _scores(gold_spans, predicted_spans)
    per_type = _per_type(gold_spans, predicted_spans)
    metrics["per_type"] = per_type
    metrics["macro_f1_secondary"] = sum(item["f1"] for item in per_type.values()) / len(per_type) if per_type else 0.0
    metrics["missing_prediction_phrases"] = missing_phrases
    metrics["confusion_tags"] = {
        gold_tag: dict(counter)
        for gold_tag, counter in sorted(
            ((tag, Counter(predicted_tags[index] for index, actual in enumerate(gold_tags) if actual == tag)) for tag in sorted(set(gold_tags))),
            key=lambda item: item[0],
        )
    }
    for item in predicted_spans - gold_spans:
        same_bounds = [gold for gold in gold_spans if gold[:3] == item[:3]]
        kind = "wrong_type" if same_bounds else "false_positive"
        errors.append({"kind": kind, "example_id": item[0], "span": list(item[1:])})
    for item in gold_spans - predicted_spans:
        same_type = [pred for pred in predicted_spans if pred[0] == item[0] and pred[3] == item[3]]
        same_bounds = [pred for pred in predicted_spans if pred[:3] == item[:3]]
        kind = "wrong_type" if same_bounds else ("wrong_bounds" if same_type else "missed")
        errors.append({"kind": kind, "example_id": item[0], "span": list(item[1:])})
    return metrics, errors, {"gold_examples": len(gold_by_id), "prediction_examples": len(predictions)}
