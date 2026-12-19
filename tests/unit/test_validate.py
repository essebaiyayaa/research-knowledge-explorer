from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from rke.data.validate import validate_entity_against_sentence, validate_relation_entities


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"


def _records(filename: str) -> list[dict[str, object]]:
    path = FIXTURES / filename
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_validates_span_against_tokens_and_character_offsets() -> None:
    sentence = _records("minimal_sentences.jsonl")[0]
    entity = _records("minimal_entities.jsonl")[0]
    validate_entity_against_sentence(entity, sentence)


def test_rejects_empty_or_out_of_range_token_span() -> None:
    sentence = _records("minimal_sentences.jsonl")[0]
    entity = _records("minimal_entities.jsonl")[0]
    empty_span = deepcopy(entity)
    empty_span["token_end"] = empty_span["token_start"]
    with pytest.raises(ValueError, match="token_start"):
        validate_entity_against_sentence(empty_span, sentence)
    out_of_range = deepcopy(entity)
    out_of_range["token_end"] = len(sentence["tokens"]) + 1
    with pytest.raises(ValueError, match="token_end"):
        validate_entity_against_sentence(out_of_range, sentence)


def test_rejects_incoherent_character_offsets() -> None:
    sentence = _records("minimal_sentences.jsonl")[0]
    entity = deepcopy(_records("minimal_entities.jsonl")[0])
    entity["char_start"] = entity["char_start"] + 1
    with pytest.raises(ValueError, match="char_start"):
        validate_entity_against_sentence(entity, sentence)


def test_relation_entities_must_exist_and_share_a_sentence() -> None:
    relation = _records("minimal_relations.jsonl")[0]
    entities = _records("minimal_entities.jsonl")
    validate_relation_entities(relation, entities)
    missing = deepcopy(relation)
    missing["head_entity_id"] = "fixture/train/fixture-doc/0#e99"
    with pytest.raises(ValueError, match="absente"):
        validate_relation_entities(missing, entities)
    cross_sentence = deepcopy(relation)
    cross_sentence["tail_entity_id"] = "fixture/train/fixture-doc/1#e0"
    with pytest.raises(ValueError, match="même phrase"):
        validate_relation_entities(cross_sentence, entities)
    negative = deepcopy(relation)
    negative["label"] = "no_relation"
    with pytest.raises(ValueError, match="interdit"):
        validate_relation_entities(negative, entities)
