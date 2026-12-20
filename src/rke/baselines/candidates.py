"""Paires candidates intra-phrase, selon la politique gelée."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rke.ids import build_example_id, build_pair_id


def _entity_index(entity_id: str) -> int:
    return int(str(entity_id).rsplit("#e", 1)[1])


def between_tokens(
    tokens: Sequence[str], head: Mapping[str, Any], tail: Mapping[str, Any]
) -> tuple[int, list[str], bool]:
    """Distance, tokens intermédiaires et recouvrement, comme `candidate_policy.md`."""

    overlap = max(int(head["token_start"]), int(tail["token_start"])) < min(
        int(head["token_end"]), int(tail["token_end"])
    )
    left, right = sorted((head, tail), key=lambda entity: int(entity["token_start"]))
    distance = max(0, int(right["token_start"]) - int(left["token_end"]))
    between = [] if overlap else list(tokens[int(left["token_end"]) : int(right["token_start"])])
    return distance, between, overlap


def candidate_pairs_from_entities(
    sentence: Mapping[str, Any], entities: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Toutes les paires ordonnées d'entités distinctes d'une phrase."""

    ordered = sorted(entities, key=lambda entity: _entity_index(str(entity["entity_id"])))
    tokens = list(sentence["tokens"])
    text = str(sentence.get("text") or " ".join(tokens))
    pairs: list[dict[str, Any]] = []
    for head in ordered:
        for tail in ordered:
            if head["entity_id"] == tail["entity_id"]:
                continue
            distance, between, overlap = between_tokens(tokens, head, tail)
            pairs.append(
                {
                    "pair_id": build_pair_id(
                        sentence["corpus"],
                        sentence["split"],
                        sentence["doc_id"],
                        sentence["sentence_id"],
                        _entity_index(str(head["entity_id"])),
                        _entity_index(str(tail["entity_id"])),
                    ),
                    "example_id": build_example_id(
                        sentence["corpus"],
                        sentence["split"],
                        sentence["doc_id"],
                        sentence["sentence_id"],
                    ),
                    "corpus": sentence["corpus"],
                    "split": sentence["split"],
                    "doc_id": sentence["doc_id"],
                    "sentence_id": sentence["sentence_id"],
                    "text": text,
                    "tokens": tokens,
                    "head": {
                        "entity_id": head["entity_id"],
                        "text": head["text"],
                        "type": head["type"],
                        "token_start": head["token_start"],
                        "token_end": head["token_end"],
                    },
                    "tail": {
                        "entity_id": tail["entity_id"],
                        "text": tail["text"],
                        "type": tail["type"],
                        "token_start": tail["token_start"],
                        "token_end": tail["token_end"],
                    },
                    "distance": distance,
                    "e1_before_e2": int(head["token_start"]) < int(tail["token_start"]),
                    "tokens_between": between,
                    "spans_overlap": overlap,
                }
            )
    return pairs
