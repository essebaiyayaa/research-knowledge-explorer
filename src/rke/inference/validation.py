"""Validation des sorties de prédicteurs externes avant écriture du paquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator

from rke.baselines.candidates import candidate_pairs_from_entities
from rke.ids import build_example_id


class PredictorOutputError(ValueError):
    """La sortie d'un prédicteur externe est invalide."""


def _validator(project: Path, name: str) -> Draft202012Validator:
    schema = json.loads((project / "schemas" / f"{name}.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _first_error(validator: Draft202012Validator, record: Mapping[str, Any]) -> str | None:
    errors = list(validator.iter_errors(record))
    if not errors:
        return None
    return errors[0].message


def stamp_predictor_identity(records: list[dict[str, Any]], predictor: Any) -> list[dict[str, Any]]:
    """Reprend model_name et model_version du prédicteur s'ils sont définis."""

    model_name = getattr(predictor, "model_name", None)
    model_version = getattr(predictor, "model_version", None)
    stamped = []
    for record in records:
        row = dict(record)
        if model_name:
            row["model_name"] = model_name
        if model_version:
            row["model_version"] = model_version
        stamped.append(row)
    return stamped


def validate_external_ner_output(
    project: Path,
    sentences: Sequence[Mapping[str, Any]],
    entities: Any,
) -> list[dict[str, Any]]:
    if not isinstance(entities, list):
        raise PredictorOutputError("La sortie NerPredictor doit être une liste d'entity_record.")
    entity_validator = _validator(project, "entity_record")
    ner_validator = _validator(project, "ner_prediction")
    cleaned: list[dict[str, Any]] = []
    for index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            raise PredictorOutputError(f"entity_record #{index} n'est pas un objet.")
        if entity.get("score") is None:
            raise PredictorOutputError(f"entity_record #{index} : score manquant.")
        if not entity.get("model_name"):
            raise PredictorOutputError(f"entity_record #{index} : model_name manquant.")
        if not entity.get("model_version"):
            raise PredictorOutputError(f"entity_record #{index} : model_version manquant.")
        message = _first_error(entity_validator, entity)
        if message:
            raise PredictorOutputError(f"entity_record #{index} invalide : {message}")
        cleaned.append(entity)

    by_sentence: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entity in cleaned:
        by_sentence.setdefault((str(entity["doc_id"]), str(entity["sentence_id"])), []).append(entity)

    for sentence in sentences:
        key = (str(sentence["doc_id"]), str(sentence["sentence_id"]))
        rows = by_sentence.get(key, [])
        example_id = build_example_id(
            str(sentence["corpus"]),
            str(sentence["split"]),
            str(sentence["doc_id"]),
            str(sentence["sentence_id"]),
        )
        model_name = rows[0]["model_name"] if rows else "unknown"
        model_version = rows[0]["model_version"] if rows else "unknown"
        prediction = {
            "example_id": example_id,
            "entities": [
                {
                    "token_start": row["token_start"],
                    "token_end": row["token_end"],
                    "type": row["type"],
                    "score": row["score"],
                }
                for row in rows
            ],
            "model_name": model_name,
            "model_version": model_version,
        }
        message = _first_error(ner_validator, prediction)
        if message:
            raise PredictorOutputError(f"ner_prediction invalide pour {example_id} : {message}")
    return cleaned


def validate_external_relation_output(
    project: Path,
    sentence: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]],
    relations: Any,
) -> list[dict[str, Any]]:
    if not isinstance(relations, list):
        raise PredictorOutputError("La sortie RelationPredictor doit être une liste de relation_record.")
    relation_validator = _validator(project, "relation_record")
    pair_validator = _validator(project, "re_pair_prediction")
    pairs = candidate_pairs_from_entities(sentence, entities)
    pair_by_ends = {
        (pair["head"]["entity_id"], pair["tail"]["entity_id"]): pair["pair_id"] for pair in pairs
    }
    cleaned: list[dict[str, Any]] = []
    for index, relation in enumerate(relations):
        if not isinstance(relation, dict):
            raise PredictorOutputError(f"relation_record #{index} n'est pas un objet.")
        if relation.get("score") is None:
            raise PredictorOutputError(f"relation_record #{index} : score manquant.")
        if not relation.get("model_name"):
            raise PredictorOutputError(f"relation_record #{index} : model_name manquant.")
        if not relation.get("model_version"):
            raise PredictorOutputError(f"relation_record #{index} : model_version manquant.")
        message = _first_error(relation_validator, relation)
        if message:
            raise PredictorOutputError(f"relation_record #{index} invalide : {message}")
        pair_id = pair_by_ends.get((relation["head_entity_id"], relation["tail_entity_id"]))
        if pair_id is None:
            raise PredictorOutputError(
                f"relation_record #{index} : paire inconnue {relation['head_entity_id']} -> {relation['tail_entity_id']}."
            )
        prediction = {
            "pair_id": pair_id,
            "label": relation["label"],
            "score": relation["score"],
            "model_name": relation["model_name"],
            "model_version": relation["model_version"],
        }
        pair_message = _first_error(pair_validator, prediction)
        if pair_message:
            raise PredictorOutputError(f"re_pair_prediction invalide pour {pair_id} : {pair_message}")
        cleaned.append(relation)
    return cleaned
