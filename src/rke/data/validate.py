"""Vérifications de cohérence entre enregistrements du contrat de données."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def validate_entity_against_sentence(
    entity: Mapping[str, Any], sentence: Mapping[str, Any]
) -> None:
    """Vérifie les bornes token et caractère d'une entité dans une phrase."""

    tokens = sentence["tokens"]
    start = entity["token_start"]
    end = entity["token_end"]
    if not isinstance(start, int) or not isinstance(end, int) or start >= end:
        raise ValueError("token_start doit être strictement inférieur à token_end.")
    if start < 0 or end > len(tokens):
        raise ValueError("token_end doit rester dans les bornes de la phrase.")

    char_start = entity.get("char_start")
    char_end = entity.get("char_end")
    if (char_start is None) != (char_end is None):
        raise ValueError("char_start et char_end doivent être tous deux définis ou nuls.")
    if char_start is None:
        return

    offsets = sentence["token_char_offsets"]
    if len(offsets) != len(tokens):
        raise ValueError("Le nombre d'offsets caractères ne correspond pas aux tokens.")
    expected_start = offsets[start][0]
    expected_end = offsets[end - 1][1]
    if char_start != expected_start or char_end != expected_end:
        raise ValueError("char_start et char_end doivent correspondre aux bornes token.")


def validate_relation_entities(
    relation: Mapping[str, Any], entities: Sequence[Mapping[str, Any]]
) -> None:
    """Vérifie que les deux entités existent et appartiennent à la même phrase."""

    by_id = {entity["entity_id"]: entity for entity in entities}
    try:
        head = by_id[relation["head_entity_id"]]
        tail = by_id[relation["tail_entity_id"]]
    except KeyError as error:
        raise ValueError("Une entité de la relation est absente.") from error
    if (head["doc_id"], head["sentence_id"]) != (tail["doc_id"], tail["sentence_id"]):
        raise ValueError("Les entités d'une relation doivent appartenir à la même phrase.")
