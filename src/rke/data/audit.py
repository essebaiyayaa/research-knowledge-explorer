"""Audit non destructif des fichiers bruts SciER au format PLM."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


INDEX_HYPOTHESES = (
    "local_inclusive",
    "local_exclusive",
    "global_inclusive",
    "global_exclusive",
)


def _new_split_audit() -> dict[str, Any]:
    return {
        "documents": 0,
        "sentences": 0,
        "tokens": 0,
        "entities_by_type": Counter(),
        "relations_by_type": Counter(),
        "relations_missing_entity_in_same_sentence": 0,
        "spans_out_of_bounds": 0,
        "overlap_pairs": 0,
        "duplicate_entities": 0,
        "relations_inter_sentence": 0,
        "malformed_documents": 0,
        "index_hypotheses": {
            "entities": {name: {"valid": 0, "total": 0} for name in INDEX_HYPOTHESES},
            "relations": {name: {"valid": 0, "total": 0} for name in INDEX_HYPOTHESES},
        },
    }


def _span_hypotheses(start: int, end: int, sentence_length: int, offset: int) -> dict[str, bool]:
    return {
        "local_inclusive": 0 <= start <= end < sentence_length,
        "local_exclusive": 0 <= start < end <= sentence_length,
        "global_inclusive": offset <= start <= end < offset + sentence_length,
        "global_exclusive": offset <= start < end <= offset + sentence_length,
    }


def _count_span_hypotheses(target: dict[str, Any], values: Iterable[dict[str, bool]]) -> None:
    for result in values:
        for name, valid in result.items():
            target[name]["total"] += 1
            target[name]["valid"] += int(valid)


def audit_scier_documents(documents: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audite des documents SciER PLM sans les modifier.

    Les annotations attendues emploient les offsets globaux de document avec
    borne de fin incluse. L'audit calcule aussi les trois hypothèses rivales.
    """

    audit = _new_split_audit()
    for document in documents:
        audit["documents"] += 1
        sentences = document.get("sentences")
        ner = document.get("ner")
        relations = document.get("relations")
        tokens = document.get("doc_tokens")
        if not all(isinstance(value, list) for value in (sentences, ner, relations, tokens)):
            audit["malformed_documents"] += 1
            continue
        if len(sentences) != len(ner) or len(sentences) != len(relations):
            audit["malformed_documents"] += 1
            continue
        if tokens != [token for sentence in sentences for token in sentence]:
            audit["malformed_documents"] += 1

        offsets: list[int] = []
        offset = 0
        for sentence in sentences:
            offsets.append(offset)
            offset += len(sentence)
        audit["sentences"] += len(sentences)
        audit["tokens"] += len(tokens)

        all_spans: dict[tuple[int, int], set[int]] = {}
        for sentence_id, (sentence, entities) in enumerate(zip(sentences, ner)):
            if not isinstance(entities, list):
                audit["malformed_documents"] += 1
                continue
            sentence_offset = offsets[sentence_id]
            seen: set[tuple[int, int, str]] = set()
            spans: list[tuple[int, int, str]] = []
            for entity in entities:
                if not isinstance(entity, list) or len(entity) != 3:
                    audit["malformed_documents"] += 1
                    continue
                start, end, label = entity
                if not isinstance(start, int) or not isinstance(end, int) or not isinstance(label, str):
                    audit["malformed_documents"] += 1
                    continue
                audit["entities_by_type"][label] += 1
                hypotheses = _span_hypotheses(start, end, len(sentence), sentence_offset)
                _count_span_hypotheses(audit["index_hypotheses"]["entities"], [hypotheses])
                if not hypotheses["global_inclusive"]:
                    audit["spans_out_of_bounds"] += 1
                if (start, end, label) in seen:
                    audit["duplicate_entities"] += 1
                seen.add((start, end, label))
                spans.append((start, end, label))
                all_spans.setdefault((start, end), set()).add(sentence_id)
            for index, first in enumerate(spans):
                for second in spans[index + 1 :]:
                    if max(first[0], second[0]) <= min(first[1], second[1]):
                        audit["overlap_pairs"] += 1

        for sentence_id, (sentence, sentence_relations) in enumerate(zip(sentences, relations)):
            if not isinstance(sentence_relations, list):
                audit["malformed_documents"] += 1
                continue
            sentence_offset = offsets[sentence_id]
            sentence_spans = {(start, end) for start, end, _ in ner[sentence_id] if isinstance(start, int) and isinstance(end, int)}
            for relation in sentence_relations:
                if not isinstance(relation, list) or len(relation) != 5:
                    audit["malformed_documents"] += 1
                    continue
                head_start, head_end, tail_start, tail_end, label = relation
                if not all(isinstance(value, int) for value in (head_start, head_end, tail_start, tail_end)) or not isinstance(label, str):
                    audit["malformed_documents"] += 1
                    continue
                audit["relations_by_type"][label] += 1
                endpoints = ((head_start, head_end), (tail_start, tail_end))
                endpoint_hypotheses = [
                    _span_hypotheses(start, end, len(sentence), sentence_offset)
                    for start, end in endpoints
                ]
                relation_hypotheses = {
                    name: all(result[name] for result in endpoint_hypotheses)
                    for name in INDEX_HYPOTHESES
                }
                _count_span_hypotheses(
                    audit["index_hypotheses"]["relations"], [relation_hypotheses]
                )
                missing = any(endpoint not in sentence_spans for endpoint in endpoints)
                if missing:
                    audit["relations_missing_entity_in_same_sentence"] += 1
                    if any(all_spans.get(endpoint, set()) - {sentence_id} for endpoint in endpoints):
                        audit["relations_inter_sentence"] += 1

    audit["entities_by_type"] = dict(sorted(audit["entities_by_type"].items()))
    audit["relations_by_type"] = dict(sorted(audit["relations_by_type"].items()))
    return audit


def audit_scier_directory(plm_directory: Path) -> dict[str, Any]:
    """Lit les quatre splits PLM SciER et retourne un audit par split."""

    expected_splits = ("train", "dev", "test", "test_ood")
    audit: dict[str, Any] = {
        "corpus": "scier",
        "format": "PLM JSONL",
        "index_convention_observed": "global_inclusive",
        "splits": {},
    }
    for split in expected_splits:
        path = plm_directory / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Split SciER introuvable : {path}")
        import json

        documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        audit["splits"][split] = audit_scier_documents(documents)
    return audit


def audit_scierc_documents(documents: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Audite les documents JSON SciERC sans conversion ni correction."""

    audit = _new_split_audit()
    audit["coreference_clusters"] = 0
    for document in documents:
        audit["documents"] += 1
        sentences = document.get("sentences")
        ner = document.get("ner")
        relations = document.get("relations")
        clusters = document.get("clusters")
        if not all(isinstance(value, list) for value in (sentences, ner, relations, clusters)):
            audit["malformed_documents"] += 1
            continue
        if len(sentences) != len(ner) or len(sentences) != len(relations):
            audit["malformed_documents"] += 1
            continue
        audit["coreference_clusters"] += len(clusters)
        offsets: list[int] = []
        offset = 0
        for sentence in sentences:
            offsets.append(offset)
            offset += len(sentence)
        audit["sentences"] += len(sentences)
        audit["tokens"] += offset

        all_spans: dict[tuple[int, int], set[int]] = {}
        for sentence_id, (sentence, entities) in enumerate(zip(sentences, ner)):
            if not isinstance(entities, list):
                audit["malformed_documents"] += 1
                continue
            sentence_offset = offsets[sentence_id]
            seen: set[tuple[int, int, str]] = set()
            spans: list[tuple[int, int, str]] = []
            for entity in entities:
                if not isinstance(entity, list) or len(entity) != 3:
                    audit["malformed_documents"] += 1
                    continue
                start, end, label = entity
                if not isinstance(start, int) or not isinstance(end, int) or not isinstance(label, str):
                    audit["malformed_documents"] += 1
                    continue
                audit["entities_by_type"][label] += 1
                hypotheses = _span_hypotheses(start, end, len(sentence), sentence_offset)
                _count_span_hypotheses(audit["index_hypotheses"]["entities"], [hypotheses])
                if not hypotheses["global_inclusive"]:
                    audit["spans_out_of_bounds"] += 1
                if (start, end, label) in seen:
                    audit["duplicate_entities"] += 1
                seen.add((start, end, label))
                spans.append((start, end, label))
                all_spans.setdefault((start, end), set()).add(sentence_id)
            for index, first in enumerate(spans):
                for second in spans[index + 1 :]:
                    if max(first[0], second[0]) <= min(first[1], second[1]):
                        audit["overlap_pairs"] += 1

        for sentence_id, (sentence, sentence_relations) in enumerate(zip(sentences, relations)):
            if not isinstance(sentence_relations, list):
                audit["malformed_documents"] += 1
                continue
            sentence_offset = offsets[sentence_id]
            sentence_spans = {
                (start, end)
                for start, end, _ in ner[sentence_id]
                if isinstance(start, int) and isinstance(end, int)
            }
            for relation in sentence_relations:
                if not isinstance(relation, list) or len(relation) != 5:
                    audit["malformed_documents"] += 1
                    continue
                head_start, head_end, tail_start, tail_end, label = relation
                if not all(isinstance(value, int) for value in (head_start, head_end, tail_start, tail_end)) or not isinstance(label, str):
                    audit["malformed_documents"] += 1
                    continue
                audit["relations_by_type"][label] += 1
                endpoints = ((head_start, head_end), (tail_start, tail_end))
                endpoint_hypotheses = [
                    _span_hypotheses(start, end, len(sentence), sentence_offset)
                    for start, end in endpoints
                ]
                relation_hypotheses = {
                    name: all(result[name] for result in endpoint_hypotheses)
                    for name in INDEX_HYPOTHESES
                }
                _count_span_hypotheses(
                    audit["index_hypotheses"]["relations"], [relation_hypotheses]
                )
                if any(endpoint not in sentence_spans for endpoint in endpoints):
                    audit["relations_missing_entity_in_same_sentence"] += 1
                    if any(all_spans.get(endpoint, set()) - {sentence_id} for endpoint in endpoints):
                        audit["relations_inter_sentence"] += 1
    audit["entities_by_type"] = dict(sorted(audit["entities_by_type"].items()))
    audit["relations_by_type"] = dict(sorted(audit["relations_by_type"].items()))
    return audit


def audit_scierc_directory(json_directory: Path) -> dict[str, Any]:
    """Lit les splits JSON SciERC extraits sans les modifier."""

    expected_splits = ("train", "dev", "test")
    audit: dict[str, Any] = {
        "corpus": "scierc",
        "format": "DyGIE JSONL avec extension .json",
        "index_convention_observed": "global_inclusive",
        "splits": {},
    }
    import json

    for split in expected_splits:
        path = json_directory / f"{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Split SciERC introuvable : {path}")
        documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        audit["splits"][split] = audit_scierc_documents(documents)
    return audit
