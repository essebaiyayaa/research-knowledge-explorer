"""Adaptateurs non-BIO des corpus vers le contrat canonique."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from rke.ids import build_entity_id, build_relation_id, safe_record_component


SCIERC_EXPECTED_COUNTS = {
    "train": {"documents": 350, "sentences": 1861, "entities": 5598, "relations": 3219},
    "dev": {"documents": 50, "sentences": 275, "entities": 811, "relations": 455},
    "test": {"documents": 100, "sentences": 551, "entities": 1685, "relations": 974},
}
SCIER_EXPECTED_COUNTS = {
    "train": {"documents": 80, "sentences": 5575, "entities": 18041, "relations": 8743},
    "dev": {"documents": 10, "sentences": 713, "entities": 2234, "relations": 1132},
    "test": {"documents": 10, "sentences": 854, "entities": 2948, "relations": 1626},
    "test_ood": {"documents": 6, "sentences": 580, "entities": 1295, "relations": 582},
}
SCIER_SPLITS = ("train", "dev", "test", "test_ood")
PRIORITY_BY_TYPE = {
    "Method": 0,
    "Task": 1,
    "Material": 2,
    "Metric": 3,
    "OtherScientificTerm": 4,
    "Generic": 5,
}


def reconstructed_text_and_offsets(tokens: list[str]) -> tuple[str, list[list[int]]]:
    """Joint les tokens avec un espace et retourne les offsets sur ce texte."""

    offsets: list[list[int]] = []
    cursor = 0
    for token in tokens:
        offsets.append([cursor, cursor + len(token)])
        cursor += len(token) + 1
    return " ".join(tokens), offsets


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


class SciercAdapter:
    """Convertit SciERC DyGIE avec indices globaux inclusifs en records canoniques."""

    corpus = "scierc"

    def adapt_documents(self, documents: Iterable[Mapping[str, Any]], split: str) -> dict[str, Any]:
        sentences_out: list[dict[str, Any]] = []
        entities_out: list[dict[str, Any]] = []
        relations_out: list[dict[str, Any]] = []
        clusters_out: list[dict[str, Any]] = []
        resolution = {"unresolved_relation_endpoints": 0, "ambiguous_relation_endpoints": 0}
        documents_count = 0

        for document in documents:
            documents_count += 1
            source_doc_id = document["doc_key"]
            doc_id = safe_record_component(source_doc_id)
            sentence_lists = document["sentences"]
            ner_lists = document["ner"]
            relation_lists = document["relations"]
            clusters = document["clusters"]
            if not (len(sentence_lists) == len(ner_lists) == len(relation_lists)):
                raise ValueError(f"{source_doc_id}: longueurs sentences/ner/relations incohérentes.")
            clusters_out.append(
                {
                    "schema_version": "1.0",
                    "doc_id": doc_id,
                    "source_doc_id": source_doc_id,
                    "clusters": clusters,
                }
            )
            sentence_offsets: list[int] = []
            offset = 0
            for tokens in sentence_lists:
                sentence_offsets.append(offset)
                offset += len(tokens)

            span_to_entity_ids: dict[tuple[int, int, int], list[str]] = defaultdict(list)
            for sentence_index, (tokens, raw_entities) in enumerate(zip(sentence_lists, ner_lists)):
                sentence_id = str(sentence_index)
                sentence_offset = sentence_offsets[sentence_index]
                text, char_offsets = reconstructed_text_and_offsets(tokens)
                sentences_out.append(
                    {
                        "schema_version": "1.0",
                        "corpus": self.corpus,
                        "split": split,
                        "doc_id": doc_id,
                        "source_doc_id": source_doc_id,
                        "sentence_id": sentence_id,
                        "tokens": tokens,
                        "text": text,
                        "token_char_offsets": char_offsets,
                        "section": None,
                        "page": None,
                        "source": "SciERC processed_data/json",
                        "sentence_token_offset": sentence_offset,
                    }
                )
                for entity_index, raw_entity in enumerate(raw_entities):
                    source_start, source_end_inclusive, label = raw_entity
                    token_start = source_start - sentence_offset
                    token_end = source_end_inclusive - sentence_offset + 1
                    if not (0 <= token_start < token_end <= len(tokens)):
                        raise ValueError(
                            f"{source_doc_id}/{sentence_id}: span hors phrase {raw_entity}."
                        )
                    entity_id = build_entity_id(
                        self.corpus, split, doc_id, sentence_id, entity_index
                    )
                    span_to_entity_ids[(sentence_index, source_start, source_end_inclusive)].append(entity_id)
                    entities_out.append(
                        {
                            "schema_version": "1.0",
                            "entity_id": entity_id,
                            "canonical_id": None,
                            "doc_id": doc_id,
                            "source_doc_id": source_doc_id,
                            "sentence_id": sentence_id,
                            "text": " ".join(tokens[token_start:token_end]),
                            "type": label,
                            "token_start": token_start,
                            "token_end": token_end,
                            "source_token_start": source_start,
                            "source_token_end_inclusive": source_end_inclusive,
                            "sentence_token_offset": sentence_offset,
                            "char_start": char_offsets[token_start][0],
                            "char_end": char_offsets[token_end - 1][1],
                            "score": None,
                            "model_name": None,
                            "model_version": None,
                            "is_gold": True,
                        }
                    )

            for sentence_index, raw_relations in enumerate(relation_lists):
                sentence_id = str(sentence_index)
                text = sentences_out[-len(sentence_lists) + sentence_index]["text"]
                for relation_index, raw_relation in enumerate(raw_relations):
                    head_start, head_end, tail_start, tail_end, label = raw_relation
                    head_ids = span_to_entity_ids[(sentence_index, head_start, head_end)]
                    tail_ids = span_to_entity_ids[(sentence_index, tail_start, tail_end)]
                    if not head_ids or not tail_ids:
                        resolution["unresolved_relation_endpoints"] += int(not head_ids) + int(not tail_ids)
                        continue
                    if len(head_ids) != 1 or len(tail_ids) != 1:
                        resolution["ambiguous_relation_endpoints"] += int(len(head_ids) != 1) + int(len(tail_ids) != 1)
                        continue
                    relations_out.append(
                        {
                            "schema_version": "1.0",
                            "relation_id": build_relation_id(
                                self.corpus, split, doc_id, sentence_id, relation_index
                            ),
                            "head_entity_id": head_ids[0],
                            "tail_entity_id": tail_ids[0],
                            "label": label,
                            "score": None,
                            "evidence_sentence": text,
                            "page": None,
                            "model_name": None,
                            "model_version": None,
                            "is_gold": True,
                        }
                    )

        return {
            "sentences": sentences_out,
            "entities": entities_out,
            "relations": relations_out,
            "clusters": clusters_out,
            "manifest": {
                "documents": documents_count,
                "sentences": len(sentences_out),
                "entities": len(entities_out),
                "relations": len(relations_out),
                "coreference_documents": len(clusters_out),
                "coreference_clusters": sum(len(record["clusters"]) for record in clusters_out),
                **resolution,
            },
        }

    def write_split(self, result: Mapping[str, Any], output_directory: Path) -> None:
        _write_jsonl(output_directory / "sentences.jsonl", result["sentences"])
        _write_jsonl(output_directory / "entities.jsonl", result["entities"])
        _write_jsonl(output_directory / "relations.jsonl", result["relations"])
        _write_jsonl(output_directory / "clusters.jsonl", result["clusters"])
        (output_directory / "MANIFEST.json").write_text(
            json.dumps(result["manifest"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def scier_doc_id(source_doc_id: str) -> str:
    """Conserve un identifiant simple, sinon applique `safe_source_id`."""

    return safe_record_component(source_doc_id)


class ScierAdapter:
    """Convertit SciER PLM avec indices globaux inclusifs en records canoniques."""

    corpus = "scier"

    def adapt_documents(self, documents: Iterable[Mapping[str, Any]], split: str) -> dict[str, Any]:
        if split not in SCIER_SPLITS:
            raise ValueError(f"Split SciER inconnu : {split}.")
        sentences_out: list[dict[str, Any]] = []
        entities_out: list[dict[str, Any]] = []
        relations_out: list[dict[str, Any]] = []
        resolution = {"unresolved_relation_endpoints": 0, "ambiguous_relation_endpoints": 0}
        documents_count = 0

        for document in documents:
            documents_count += 1
            source_doc_id = str(document["doc_id"])
            doc_id = scier_doc_id(source_doc_id)
            sentence_lists = document["sentences"]
            ner_lists = document["ner"]
            relation_lists = document["relations"]
            if not (len(sentence_lists) == len(ner_lists) == len(relation_lists)):
                raise ValueError(f"{source_doc_id}: longueurs sentences/ner/relations incohérentes.")
            sentence_offsets: list[int] = []
            offset = 0
            for tokens in sentence_lists:
                sentence_offsets.append(offset)
                offset += len(tokens)

            span_to_entity_ids: dict[tuple[int, int, int], list[str]] = defaultdict(list)
            for sentence_index, (tokens, raw_entities) in enumerate(zip(sentence_lists, ner_lists)):
                sentence_id = str(sentence_index)
                sentence_offset = sentence_offsets[sentence_index]
                text, char_offsets = reconstructed_text_and_offsets(tokens)
                sentences_out.append(
                    {
                        "schema_version": "1.0",
                        "corpus": self.corpus,
                        "split": split,
                        "doc_id": doc_id,
                        "source_doc_id": source_doc_id,
                        "sentence_id": sentence_id,
                        "tokens": tokens,
                        "text": text,
                        "token_char_offsets": char_offsets,
                        "section": None,
                        "page": None,
                        "source": "SciER PLM",
                        "sentence_token_offset": sentence_offset,
                    }
                )
                for entity_index, raw_entity in enumerate(raw_entities):
                    source_start, source_end_inclusive, label = raw_entity
                    token_start = source_start - sentence_offset
                    token_end = source_end_inclusive - sentence_offset + 1
                    if not (0 <= token_start < token_end <= len(tokens)):
                        raise ValueError(
                            f"{source_doc_id}/{sentence_id}: span hors phrase {raw_entity}."
                        )
                    entity_id = build_entity_id(
                        self.corpus, split, doc_id, sentence_id, entity_index
                    )
                    span_to_entity_ids[(sentence_index, source_start, source_end_inclusive)].append(entity_id)
                    entities_out.append(
                        {
                            "schema_version": "1.0",
                            "entity_id": entity_id,
                            "canonical_id": None,
                            "doc_id": doc_id,
                            "source_doc_id": source_doc_id,
                            "sentence_id": sentence_id,
                            "text": " ".join(tokens[token_start:token_end]),
                            "type": label,
                            "token_start": token_start,
                            "token_end": token_end,
                            "source_token_start": source_start,
                            "source_token_end_inclusive": source_end_inclusive,
                            "sentence_token_offset": sentence_offset,
                            "char_start": char_offsets[token_start][0],
                            "char_end": char_offsets[token_end - 1][1],
                            "score": None,
                            "model_name": None,
                            "model_version": None,
                            "is_gold": True,
                        }
                    )

            sentence_texts = {
                str(index): sentences_out[-len(sentence_lists) + index]["text"]
                for index in range(len(sentence_lists))
            }
            for sentence_index, raw_relations in enumerate(relation_lists):
                sentence_id = str(sentence_index)
                text = sentence_texts[sentence_id]
                for relation_index, raw_relation in enumerate(raw_relations):
                    head_start, head_end, tail_start, tail_end, label = raw_relation
                    head_ids = span_to_entity_ids[(sentence_index, head_start, head_end)]
                    tail_ids = span_to_entity_ids[(sentence_index, tail_start, tail_end)]
                    if not head_ids or not tail_ids:
                        resolution["unresolved_relation_endpoints"] += int(not head_ids) + int(not tail_ids)
                        continue
                    if len(head_ids) != 1 or len(tail_ids) != 1:
                        resolution["ambiguous_relation_endpoints"] += int(len(head_ids) != 1) + int(len(tail_ids) != 1)
                        continue
                    relations_out.append(
                        {
                            "schema_version": "1.0",
                            "relation_id": build_relation_id(
                                self.corpus, split, doc_id, sentence_id, relation_index
                            ),
                            "head_entity_id": head_ids[0],
                            "tail_entity_id": tail_ids[0],
                            "label": label,
                            "score": None,
                            "evidence_sentence": text,
                            "page": None,
                            "model_name": None,
                            "model_version": None,
                            "is_gold": True,
                        }
                    )

        return {
            "sentences": sentences_out,
            "entities": entities_out,
            "relations": relations_out,
            "manifest": {
                "documents": documents_count,
                "sentences": len(sentences_out),
                "entities": len(entities_out),
                "relations": len(relations_out),
                **resolution,
            },
        }

    def write_split(self, result: Mapping[str, Any], output_directory: Path) -> None:
        _write_jsonl(output_directory / "sentences.jsonl", result["sentences"])
        _write_jsonl(output_directory / "entities.jsonl", result["entities"])
        _write_jsonl(output_directory / "relations.jsonl", result["relations"])
        (output_directory / "MANIFEST.json").write_text(
            json.dumps(result["manifest"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _overlaps(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    return max(first["start"], second["start"]) <= min(first["end"], second["end"])


def _classify_pair(first: Mapping[str, Any], second: Mapping[str, Any]) -> tuple[str, tuple[str, str]] | None:
    if not _overlaps(first, second):
        return None
    if first["start"] == second["start"] and first["end"] == second["end"]:
        if first["type"] == second["type"]:
            return "same_span_same_type", (first["type"], second["type"])
        return "same_span_different_types", tuple(sorted((first["type"], second["type"])))
    if first["start"] <= second["start"] and second["end"] <= first["end"]:
        return "strict_nesting", (first["type"], second["type"])
    if second["start"] <= first["start"] and first["end"] <= second["end"]:
        return "strict_nesting", (second["type"], first["type"])
    ordered = sorted((first, second), key=lambda entity: (entity["start"], entity["end"], entity["index"]))
    return "partial_crossing", (ordered[0]["type"], ordered[1]["type"])


def _simulate_selection(entities: list[dict[str, Any]], rule: str) -> set[str]:
    if rule == "longest":
        key = lambda entity: (-(entity["end"] - entity["start"] + 1), entity["start"], entity["end"], entity["index"])
    elif rule == "shortest":
        key = lambda entity: (entity["end"] - entity["start"] + 1, entity["start"], entity["end"], entity["index"])
    elif rule == "priority":
        key = lambda entity: (PRIORITY_BY_TYPE[entity["type"]], -(entity["end"] - entity["start"] + 1), entity["start"], entity["end"], entity["index"])
    else:
        raise ValueError(f"Règle inconnue : {rule}")
    kept: list[dict[str, Any]] = []
    for entity in sorted(entities, key=key):
        if not any(_overlaps(entity, selected) for selected in kept):
            kept.append(entity)
    return {entity["id"] for entity in kept}


def select_flat_entities(entities: list[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Applique la règle SciERC : spans les plus longs, sans recouvrement.

    Les spans utilisent la convention canonique locale `[start, end)`. Les
    entités fournies ne sont jamais modifiées.
    """

    def overlaps_half_open(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
        return max(first["token_start"], second["token_start"]) < min(first["token_end"], second["token_end"])

    ordered = sorted(
        entities,
        key=lambda entity: (
            -(entity["token_end"] - entity["token_start"]),
            entity["token_start"],
            entity["token_end"],
            entity["original_index"],
        ),
    )
    kept: list[Mapping[str, Any]] = []
    dropped: list[Mapping[str, Any]] = []
    for entity in ordered:
        if any(overlaps_half_open(entity, selected) for selected in kept):
            dropped.append(entity)
        else:
            kept.append(entity)
    return kept, dropped


def analyze_scierc_overlaps(documents: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyse les chevauchements SciERC sans modifier la vérité terrain."""

    entities_by_sentence: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    relations: list[tuple[str | None, str | None]] = []
    counts = Counter()
    pair_types: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    examples_by_nature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_entities: list[dict[str, Any]] = []

    for document_index, document in enumerate(documents):
        doc_key = str(document["doc_key"])
        sentences = document["sentences"]
        ner = document["ner"]
        raw_relations = document["relations"]
        span_index: dict[tuple[int, int, int], list[str]] = defaultdict(list)
        for sentence_id, raw_entities in enumerate(ner):
            for entity_index, (start, end, label) in enumerate(raw_entities):
                entity = {
                    "id": f"{document_index}:{sentence_id}:{entity_index}",
                    "index": entity_index,
                    "doc_key": doc_key,
                    "sentence_id": sentence_id,
                    "start": start,
                    "end": end,
                    "type": label,
                    "sentence": " ".join(sentences[sentence_id]),
                }
                entities_by_sentence[(doc_key, sentence_id)].append(entity)
                all_entities.append(entity)
                span_index[(sentence_id, start, end)].append(entity["id"])
        for sentence_id, sentence_relations in enumerate(raw_relations):
            for head_start, head_end, tail_start, tail_end, _ in sentence_relations:
                head = span_index[(sentence_id, head_start, head_end)]
                tail = span_index[(sentence_id, tail_start, tail_end)]
                relations.append((head[0] if len(head) == 1 else None, tail[0] if len(tail) == 1 else None))

    affected_ids: set[str] = set()
    for sentence_entities in entities_by_sentence.values():
        for index, first in enumerate(sentence_entities):
            for second in sentence_entities[index + 1 :]:
                result = _classify_pair(first, second)
                if result is None:
                    continue
                nature, type_pair = result
                counts[nature] += 1
                pair_types[nature][type_pair] += 1
                affected_ids.update((first["id"], second["id"]))
                examples_by_nature[nature].append(
                    {
                        "doc_key": first["doc_key"],
                        "sentence_id": first["sentence_id"],
                        "text": first["sentence"],
                        "first": [first["start"], first["end"], first["type"]],
                        "second": [second["start"], second["end"], second["type"]],
                    }
                )

    rule_results: dict[str, dict[str, Any]] = {}
    for rule in ("longest", "shortest", "priority"):
        kept_ids: set[str] = set()
        for sentence_entities in entities_by_sentence.values():
            kept_ids.update(_simulate_selection(sentence_entities, rule))
        removed_ids = {entity["id"] for entity in all_entities} - kept_ids
        rule_results[rule] = {
            "entities_removed": len(removed_ids),
            "entities_removed_share": len(removed_ids) / len(all_entities),
            "gold_relations_losing_an_endpoint": sum(
                head in removed_ids or tail in removed_ids
                for head, tail in relations
                if head is not None and tail is not None
            ),
            "ner_recall_ceiling": len(kept_ids) / len(all_entities),
        }

    layer_count = 1
    for sentence_entities in entities_by_sentence.values():
        layers: list[list[dict[str, Any]]] = []
        for entity in sorted(sentence_entities, key=lambda item: (item["start"], item["end"], item["index"])):
            for layer in layers:
                if not any(_overlaps(entity, kept) for kept in layer):
                    layer.append(entity)
                    break
            else:
                layers.append([entity])
        layer_count = max(layer_count, len(layers))
    rule_results["multi_layer"] = {
        "entities_removed": 0,
        "entities_removed_share": 0.0,
        "gold_relations_losing_an_endpoint": 0,
        "ner_recall_ceiling": 1.0,
        "max_layers_required": layer_count,
    }

    selected_examples = examples_by_nature["partial_crossing"][:3]
    for nature in ("strict_nesting", "same_span_different_types", "partial_crossing"):
        for example in examples_by_nature[nature]:
            if example not in selected_examples:
                selected_examples.append(example)
            if len(selected_examples) == 10:
                break
        if len(selected_examples) == 10:
            break
    return {
        "pair_counts_by_nature": {
            "strict_nesting": counts["strict_nesting"],
            "partial_crossing": counts["partial_crossing"],
            "same_span_different_types": counts["same_span_different_types"],
            "same_span_same_type": counts["same_span_same_type"],
        },
        "type_pairs_by_nature": {
            nature: [
                {"first_role_type": pair[0], "second_role_type": pair[1], "count": count}
                for pair, count in sorted(counter.items())
            ]
            for nature, counter in sorted(pair_types.items())
        },
        "entities_affected": len(affected_ids),
        "entities_affected_share": len(affected_ids) / len(all_entities),
        "candidate_rules": rule_results,
        "examples": selected_examples,
        "priority_order_proposed": list(PRIORITY_BY_TYPE),
        "priority_justification": "Proposition analytique seulement : préserver Method et Task avant les catégories génériques ; aucune règle n'est appliquée dans cette étape.",
    }


def prepare_scierc_canonical(raw_directory: Path, interim_directory: Path, seed: int) -> dict[str, Any]:
    """Produit les sorties canoniques SciERC et les analyses sans produire de BIO."""

    adapter = SciercAdapter()
    all_documents: list[dict[str, Any]] = []
    documents_by_split: dict[str, list[dict[str, Any]]] = {}
    split_results: dict[str, Any] = {}
    for split, expected in SCIERC_EXPECTED_COUNTS.items():
        documents = _load_jsonl(raw_directory / f"{split}.json")
        result = adapter.adapt_documents(documents, split)
        actual = result["manifest"]
        for field, expected_value in expected.items():
            if actual[field] != expected_value:
                raise ValueError(f"{split}: {field}={actual[field]} au lieu de {expected_value}.")
        if actual["unresolved_relation_endpoints"] or actual["ambiguous_relation_endpoints"]:
            raise ValueError(f"{split}: résolution de relations non unique : {actual}.")
        adapter.write_split(result, interim_directory / split)
        split_results[split] = actual
        all_documents.extend(documents)
        documents_by_split[split] = documents

    all_entities = [entity for split in split_results for entity in _load_jsonl(interim_directory / split / "entities.jsonl")]
    sample = random.Random(seed).sample(all_entities, k=min(20, len(all_entities)))
    sample_records = []
    sentence_lookup = {
        (split, sentence["doc_id"], sentence["sentence_id"]): sentence
        for split in split_results
        for sentence in _load_jsonl(interim_directory / split / "sentences.jsonl")
    }
    for entity in sample:
        split = entity["entity_id"].split("/", 3)[1]
        sentence = sentence_lookup[(split, entity["doc_id"], entity["sentence_id"])]
        sample_records.append(
            {
                "entity_id": entity["entity_id"],
                "text": entity["text"],
                "type": entity["type"],
                "phrase": sentence["text"],
                "source_span_inclusive": [entity["source_token_start"], entity["source_token_end_inclusive"]],
                "local_span_exclusive": [entity["token_start"], entity["token_end"]],
            }
        )
    return {
        "seed": seed,
        "canonical_counts": split_results,
        "manual_sample": sample_records,
        "overlap_analysis_by_split": {
            split: analyze_scierc_overlaps(documents)
            for split, documents in documents_by_split.items()
        },
        "overlap_analysis_total": analyze_scierc_overlaps(all_documents),
    }


def _count_overlap_pairs(entities: Iterable[Mapping[str, Any]]) -> int:
    by_sentence: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for entity in entities:
        by_sentence[(entity["doc_id"], entity["sentence_id"])].append(entity)
    overlaps = 0
    for sentence_entities in by_sentence.values():
        for index, first in enumerate(sentence_entities):
            for second in sentence_entities[index + 1 :]:
                if max(first["token_start"], second["token_start"]) < min(first["token_end"], second["token_end"]):
                    overlaps += 1
    return overlaps


def prepare_scier_canonical(raw_directory: Path, interim_directory: Path, seed: int) -> dict[str, Any]:
    """Produit les sorties canoniques SciER, `test_ood` séparé de `test`."""

    adapter = ScierAdapter()
    split_results: dict[str, Any] = {}
    overlap_by_split: dict[str, int] = {}
    for split, expected in SCIER_EXPECTED_COUNTS.items():
        documents = _load_jsonl(raw_directory / f"{split}.jsonl")
        result = adapter.adapt_documents(documents, split)
        actual = result["manifest"]
        for field, expected_value in expected.items():
            if actual[field] != expected_value:
                raise ValueError(f"{split}: {field}={actual[field]} au lieu de {expected_value}.")
        if actual["unresolved_relation_endpoints"] or actual["ambiguous_relation_endpoints"]:
            raise ValueError(f"{split}: résolution de relations non unique : {actual}.")
        overlap_pairs = _count_overlap_pairs(result["entities"])
        if overlap_pairs:
            raise ValueError(f"{split}: {overlap_pairs} chevauchements d'entités ; le BIO SciER doit être complet.")
        adapter.write_split(result, interim_directory / split)
        split_results[split] = actual
        overlap_by_split[split] = overlap_pairs

    all_entities = [entity for split in split_results for entity in _load_jsonl(interim_directory / split / "entities.jsonl")]
    sample = random.Random(seed).sample(all_entities, k=min(20, len(all_entities)))
    sentence_lookup = {
        (split, sentence["doc_id"], sentence["sentence_id"]): sentence
        for split in split_results
        for sentence in _load_jsonl(interim_directory / split / "sentences.jsonl")
    }
    sample_records = []
    for entity in sample:
        split = entity["entity_id"].split("/", 3)[1]
        sentence = sentence_lookup[(split, entity["doc_id"], entity["sentence_id"])]
        sample_records.append(
            {
                "entity_id": entity["entity_id"],
                "source_doc_id": entity["source_doc_id"],
                "text": entity["text"],
                "type": entity["type"],
                "phrase": sentence["text"],
                "source_span_inclusive": [entity["source_token_start"], entity["source_token_end_inclusive"]],
                "local_span_exclusive": [entity["token_start"], entity["token_end"]],
            }
        )
    (interim_directory / "MANIFEST.json").write_text(
        json.dumps(
            {
                "corpus": "scier",
                "schema_version": "1.0",
                "splits": list(SCIER_SPLITS),
                "index_conversion": "global inclusive vers local [start, end)",
                "canonical_counts": split_results,
                "overlap_pairs_by_split": overlap_by_split,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "seed": seed,
        "canonical_counts": split_results,
        "overlap_pairs_by_split": overlap_by_split,
        "manual_sample": sample_records,
        "ner_recall_ceiling": 1.0,
    }
