"""Features des baselines, sans accès aux labels gold."""

from __future__ import annotations

import string
from typing import Any, Mapping

import spacy
from spacy.tokens import Doc


GOLD_FIELD_NAMES = frozenset(
    {
        "label",
        "gold_relation_id",
        "is_symmetric_label",
        "head_in_bio",
        "tail_in_bio",
        "is_gold",
        "source",
    }
)


def refuse_gold_feature(name: str) -> None:
    """Refuse toute feature dont le nom désigne un champ gold."""

    if name in GOLD_FIELD_NAMES:
        raise ValueError(f"Feature interdite qui lit le gold : {name}.")


def corpus_doc(nlp: spacy.language.Language, tokens: list[str]) -> Doc:
    """Applique spaCy aux tokens fournis sans jamais les retokeniser."""

    doc = Doc(nlp.vocab, words=tokens)
    for name, proc in nlp.pipeline:
        if name != "ner":
            doc = proc(doc)
    return doc


def token_shape(token: str) -> str:
    """Forme compacte : `ddd`, `XXX`, `Xxxx`, `xxx` ou `mixte`."""

    if token.isdigit():
        return "ddd"
    if token.isupper() and any(character.isalpha() for character in token):
        return "XXX"
    if token.istitle():
        return "Xxxx"
    if token.islower():
        return "xxx"
    return "mixte"


def crf_sentence_features(tokens: list[str], nlp: spacy.language.Language) -> list[dict[str, Any]]:
    """Features lexicales et POS, fenêtre ±2, frontières de phrase."""

    doc = corpus_doc(nlp, tokens)
    features: list[dict[str, Any]] = []
    for index, token in enumerate(tokens):
        row: dict[str, Any] = {
            "word.lower": token.lower(),
            "shape": token_shape(token),
            "prefix2": token[:2].lower(),
            "prefix3": token[:3].lower(),
            "prefix4": token[:4].lower(),
            "suffix2": token[-2:].lower(),
            "suffix3": token[-3:].lower(),
            "suffix4": token[-4:].lower(),
            "has_digit": any(character.isdigit() for character in token),
            "has_hyphen": "-" in token,
            "has_punct": any(character in string.punctuation for character in token),
            "pos": doc[index].pos_ or "",
            "is_first": index == 0,
            "is_last": index == len(tokens) - 1,
        }
        for offset in (-2, -1, 1, 2):
            other = index + offset
            key = f"{offset:+d}"
            if 0 <= other < len(tokens):
                row[f"word{key}.lower"] = tokens[other].lower()
                row[f"pos{key}"] = doc[other].pos_ or ""
                row[f"shape{key}"] = token_shape(tokens[other])
            else:
                row[f"BND{key}"] = True
        features.append(row)
    return features


def distance_bin(distance: int) -> str:
    if distance <= 0:
        return "0"
    if distance == 1:
        return "1"
    if distance <= 3:
        return "2-3"
    if distance <= 7:
        return "4-7"
    return "8+"


def _masked_tokens(pair: Mapping[str, Any]) -> list[str]:
    tokens = list(pair["tokens"])
    spans = [
        (int(pair["head"]["token_start"]), int(pair["head"]["token_end"]), f"[HEAD_{pair['head']['type']}]"),
        (int(pair["tail"]["token_start"]), int(pair["tail"]["token_end"]), f"[TAIL_{pair['tail']['type']}]"),
    ]
    spans.sort(key=lambda item: (item[0], item[1]))
    masked: list[str] = []
    cursor = 0
    for start, end, marker in spans:
        if start < cursor:
            continue
        masked.extend(tokens[cursor:start])
        masked.append(marker)
        cursor = end
    masked.extend(tokens[cursor:])
    return masked


def relation_text(pair: Mapping[str, Any]) -> str:
    """Texte TF-IDF : tokens entre les entités et phrase masquée, sans label."""

    between = " ".join(pair["tokens_between"]) if pair["tokens_between"] else "<EMPTY>"
    masked = " ".join(_masked_tokens(pair))
    return f"BETWEEN {between} CONTEXT {masked}"


def relation_structural_features(pair: Mapping[str, Any]) -> dict[str, Any]:
    """Features structurées dérivées uniquement de la paire candidate."""

    head_type = str(pair["head"]["type"])
    tail_type = str(pair["tail"]["type"])
    distance = int(pair["distance"])
    return {
        "head_type": head_type,
        "tail_type": tail_type,
        "type_pair": f"{head_type}|{tail_type}",
        "distance": distance,
        "distance_bin": distance_bin(distance),
        "e1_before_e2": str(bool(pair["e1_before_e2"])),
        "spans_overlap": str(bool(pair["spans_overlap"])),
        "sentence_length": len(pair["tokens"]),
        "orientation": "head_before_tail" if pair["e1_before_e2"] else "tail_before_head",
    }


def relation_feature_row(pair: Mapping[str, Any]) -> dict[str, Any]:
    """Ligne de features pour le ColumnTransformer, sans lecture du gold."""

    row = {"text": relation_text(pair), **relation_structural_features(pair)}
    for name in row:
        refuse_gold_feature(name)
    return row
