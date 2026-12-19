"""Vérifications de cohérence entre enregistrements du contrat de données."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rke.ids import build_example_id, build_pair_id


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

    if relation.get("label") == "no_relation":
        raise ValueError("no_relation est interdit dans un relation_record.")

    by_id = {entity["entity_id"]: entity for entity in entities}
    try:
        head = by_id[relation["head_entity_id"]]
        tail = by_id[relation["tail_entity_id"]]
    except KeyError as error:
        raise ValueError("Une entité de la relation est absente.") from error
    if (head["doc_id"], head["sentence_id"]) != (tail["doc_id"], tail["sentence_id"]):
        raise ValueError("Les entités d'une relation doivent appartenir à la même phrase.")


def validate_pair_record(
    pair: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    sentence: Mapping[str, Any],
    relation_labels: set[str],
    symmetric_labels: set[str],
) -> None:
    """Vérifie les invariants d'une paire de candidats orientée."""

    by_id = entities if isinstance(entities, Mapping) else {entity["entity_id"]: entity for entity in entities}
    try:
        head = by_id[pair["head"]["entity_id"]]
        tail = by_id[pair["tail"]["entity_id"]]
    except KeyError as error:
        raise ValueError("La tête ou la queue de la paire est absente.") from error
    if head["entity_id"] == tail["entity_id"]:
        raise ValueError("Une paire doit contenir deux entités distinctes.")
    if (head["doc_id"], head["sentence_id"]) != (sentence["doc_id"], sentence["sentence_id"]):
        raise ValueError("La tête n'appartient pas à la phrase de la paire.")
    if (tail["doc_id"], tail["sentence_id"]) != (sentence["doc_id"], sentence["sentence_id"]):
        raise ValueError("La queue n'appartient pas à la phrase de la paire.")
    expected_example_id = build_example_id(
        sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"]
    )
    if pair["example_id"] != expected_example_id:
        raise ValueError("example_id de la paire incohérent.")
    head_index = int(head["entity_id"].rsplit("#e", 1)[1])
    tail_index = int(tail["entity_id"].rsplit("#e", 1)[1])
    expected_pair_id = build_pair_id(
        sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], head_index, tail_index
    )
    if pair["pair_id"] != expected_pair_id:
        raise ValueError("pair_id incohérent.")
    for key in ("entity_id", "text", "type", "token_start", "token_end"):
        if pair["head"][key] != head[key] or pair["tail"][key] != tail[key]:
            raise ValueError("Les détails de la paire ne correspondent pas aux entités canoniques.")
    if pair["tokens"] != sentence["tokens"] or pair["text"] != sentence["text"]:
        raise ValueError("Les tokens ou le texte de la paire ne correspondent pas à la phrase.")
    overlap = max(head["token_start"], tail["token_start"]) < min(head["token_end"], tail["token_end"])
    if pair["spans_overlap"] != overlap:
        raise ValueError("spans_overlap incohérent.")
    if pair["e1_before_e2"] != (head["token_start"] < tail["token_start"]):
        raise ValueError("e1_before_e2 incohérent.")
    left, right = sorted((head, tail), key=lambda entity: entity["token_start"])
    expected_distance = max(0, right["token_start"] - left["token_end"])
    expected_between = [] if overlap else sentence["tokens"][left["token_end"] : right["token_start"]]
    if pair["distance"] != expected_distance or pair["tokens_between"] != expected_between:
        raise ValueError("distance ou tokens_between incohérent.")
    allowed = relation_labels | {"no_relation"}
    if pair["label"] not in allowed:
        raise ValueError("Le label de la paire est absent de l'inventaire.")
    if pair["is_symmetric_label"] != (pair["label"] in symmetric_labels):
        raise ValueError("is_symmetric_label incohérent.")
    if pair["label"] == "no_relation" and pair["gold_relation_id"] is not None:
        raise ValueError("Une paire no_relation ne possède pas de relation gold.")
    if pair["label"] != "no_relation" and not pair["gold_relation_id"]:
        raise ValueError("Une paire positive doit référencer une relation gold.")


def validate_entity_identity(entity: Mapping[str, Any]) -> None:
    """Vérifie que les composants d'une entité sont cohérents avec son identifiant."""

    expected_prefix = build_example_id(
        entity["entity_id"].split("/", 3)[0],
        entity["entity_id"].split("/", 3)[1],
        entity["doc_id"],
        entity["sentence_id"],
    )
    if not entity["entity_id"].startswith(f"{expected_prefix}#e"):
        raise ValueError("doc_id ou sentence_id ne correspond pas à entity_id.")


def validate_ner_example(example: Mapping[str, Any]) -> None:
    """Vérifie les invariants inter-champs d'un record NER BIO plat."""

    expected_example_id = build_example_id(
        example["corpus"], example["split"], example["doc_id"], example["sentence_id"]
    )
    if example["example_id"] != expected_example_id:
        raise ValueError("example_id ne correspond pas au corpus, split, document et phrase.")
    tokens = example["tokens"]
    tags = example["bio_tags"]
    if len(tokens) != len(tags):
        raise ValueError("bio_tags doit avoir la même longueur que tokens.")
    entity_ids: set[str] = set()
    expected_entities: list[dict[str, Any]] = []
    for entity in example["entities"]:
        entity_id = entity["entity_id"]
        if not entity_id.startswith(f"{example['example_id']}#e"):
            raise ValueError("doc_id ou sentence_id d'une entité ne correspond pas à entity_id.")
        entity_ids.add(entity_id)
        expected_entities.append(
            {
                "token_start": entity["token_start"],
                "token_end": entity["token_end"],
                "type": entity["type"],
            }
        )
    decoded = bio_to_spans_for_validation(tags)
    if decoded != sorted(expected_entities, key=lambda item: (item["token_start"], item["token_end"], item["type"])):
        raise ValueError("Les tags BIO ne correspondent pas exactement aux entités retenues.")
    dropped_ids: set[str] = set()
    for entity in example["dropped_entities"]:
        if not entity["entity_id"].startswith(f"{example['example_id']}#e"):
            raise ValueError("doc_id ou sentence_id d'une entité supprimée ne correspond pas à entity_id.")
        if not entity["containing_entity_id"].startswith(f"{example['example_id']}#e"):
            raise ValueError("L'entité extérieure ne correspond pas à la même phrase.")
        dropped_ids.add(entity["entity_id"])
    if entity_ids & dropped_ids:
        raise ValueError("Une entité ne peut pas être à la fois retenue et supprimée.")


def bio_to_spans_for_validation(tags: Sequence[str]) -> list[dict[str, Any]]:
    """Décode un BIO IOB2 strict sans dépendre de la préparation NER."""

    spans: list[dict[str, Any]] = []
    start: int | None = None
    entity_type: str | None = None
    for index, tag in enumerate([*tags, "O"]):
        if tag == "O":
            prefix, current_type = "O", None
        elif len(tag) > 2 and tag[1] == "-" and tag[0] in {"B", "I"}:
            prefix, current_type = tag[0], tag[2:]
        else:
            raise ValueError(f"Tag BIO invalide : {tag}")
        if start is not None and (prefix != "I" or current_type != entity_type):
            spans.append({"token_start": start, "token_end": index, "type": entity_type})
            start, entity_type = None, None
        if prefix == "B":
            start, entity_type = index, current_type
        elif prefix == "I" and start is None:
            raise ValueError(f"I-{current_type} sans B- correspondant.")
    return spans
