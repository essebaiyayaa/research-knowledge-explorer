"""Préparation exhaustive des paires de relations SciERC."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator

from rke.data.adapters import SCIERC_EXPECTED_COUNTS, SCIER_EXPECTED_COUNTS, SCIER_SPLITS
from rke.data.validate import validate_pair_record, validate_relation_entities
from rke.ids import build_example_id, build_pair_id


SCIERC_RELATIONS_VERSION = "v1"
SCIERC_EXPECTED_UNDEDUPLICATED_POSITIVES = {"train": 3785, "dev": 543, "test": 1135}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_version(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _entity_projection(entity: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "entity_id": entity["entity_id"],
        "text": entity["text"],
        "type": entity["type"],
        "token_start": entity["token_start"],
        "token_end": entity["token_end"],
    }


def _relation_context(
    relation: Mapping[str, Any], entities_by_id: Mapping[str, Mapping[str, Any]], sentences: Mapping[tuple[str, str], Mapping[str, Any]]
) -> dict[str, Any]:
    head = entities_by_id[relation["head_entity_id"]]
    tail = entities_by_id[relation["tail_entity_id"]]
    sentence = sentences[(head["doc_id"], head["sentence_id"])]
    return {
        "relation_id": relation["relation_id"],
        "label": relation["label"],
        "head": _entity_projection(head),
        "tail": _entity_projection(tail),
        "text": sentence["text"],
    }


def _group_examples(
    groups: Iterable[list[Mapping[str, Any]]],
    entities_by_id: Mapping[str, Mapping[str, Any]],
    sentences: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[list[dict[str, Any]]]:
    return [
        [_relation_context(relation, entities_by_id, sentences) for relation in group]
        for group in list(groups)[:3]
    ]


def audit_relation_annotations(
    sentences: list[Mapping[str, Any]],
    entities: list[Mapping[str, Any]],
    relations: list[Mapping[str, Any]],
    bio_entity_ids: set[str],
    symmetric_labels: set[str],
) -> dict[str, Any]:
    """Mesure les ambiguïtés d'annotation avant toute écriture de candidats."""

    entities_by_id = {entity["entity_id"]: entity for entity in entities}
    sentence_by_key = {(sentence["doc_id"], sentence["sentence_id"]): sentence for sentence in sentences}
    exact: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    ordered: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    symmetric_undirected: dict[tuple[frozenset[str], str], list[Mapping[str, Any]]] = defaultdict(list)
    overlap: list[list[Mapping[str, Any]]] = []
    outside_bio: list[list[Mapping[str, Any]]] = []
    for relation in relations:
        head_id, tail_id, label = relation["head_entity_id"], relation["tail_entity_id"], relation["label"]
        exact[(head_id, tail_id, label)].append(relation)
        ordered[(head_id, tail_id)].append(relation)
        if label in symmetric_labels:
            symmetric_undirected[(frozenset((head_id, tail_id)), label)].append(relation)
        head, tail = entities_by_id[head_id], entities_by_id[tail_id]
        if max(head["token_start"], tail["token_start"]) < min(head["token_end"], tail["token_end"]):
            overlap.append([relation])
        if head_id not in bio_entity_ids or tail_id not in bio_entity_ids:
            outside_bio.append([relation])

    duplicates = [group for group in exact.values() if len(group) > 1]
    symmetric_both_directions: list[list[Mapping[str, Any]]] = []
    for (entity_pair, _label), group in symmetric_undirected.items():
        if len(entity_pair) != 2:
            continue
        first, second = tuple(entity_pair)
        directions = {(relation["head_entity_id"], relation["tail_entity_id"]) for relation in group}
        if {(first, second), (second, first)} <= directions:
            symmetric_both_directions.append(group)

    conflicts: list[list[Mapping[str, Any]]] = []
    conflict_keys: set[tuple[str, ...]] = set()
    for group in ordered.values():
        if len({relation["label"] for relation in group}) > 1:
            key = tuple(sorted(relation["relation_id"] for relation in group))
            conflicts.append(group)
            conflict_keys.add(key)
    checked_reverse: set[tuple[str, str]] = set()
    for (head_id, tail_id), forward in ordered.items():
        if (head_id, tail_id) in checked_reverse or (tail_id, head_id) not in ordered:
            continue
        checked_reverse.update({(head_id, tail_id), (tail_id, head_id)})
        reverse = ordered[(tail_id, head_id)]
        forward_labels = {relation["label"] for relation in forward}
        reverse_labels = {relation["label"] for relation in reverse}
        if forward_labels != reverse_labels and (forward_labels | reverse_labels) & symmetric_labels:
            group = [*forward, *reverse]
            key = tuple(sorted(relation["relation_id"] for relation in group))
            if key not in conflict_keys:
                conflicts.append(group)
                conflict_keys.add(key)

    return {
        "raw_relation_count": len(relations),
        "exact_duplicates": {
            "groups": len(duplicates),
            "extra_relations": sum(len(group) - 1 for group in duplicates),
            "examples": _group_examples(duplicates, entities_by_id, sentence_by_key),
        },
        "symmetric_annotated_both_directions": {
            "groups": len(symmetric_both_directions),
            "raw_relations": sum(len(group) for group in symmetric_both_directions),
            "examples": _group_examples(symmetric_both_directions, entities_by_id, sentence_by_key),
        },
        "conflicting_labels": {
            "groups": len(conflicts),
            "raw_relations": sum(len(group) for group in conflicts),
            "examples": _group_examples(conflicts, entities_by_id, sentence_by_key),
        },
        "positive_overlapping_spans": {
            "count": len(overlap),
            "examples": _group_examples(overlap, entities_by_id, sentence_by_key),
        },
        "positive_endpoint_outside_bio": {
            "count": len(outside_bio),
            "examples": _group_examples(outside_bio, entities_by_id, sentence_by_key),
        },
    }


def _deduplicate_relations(relations: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    unique: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for relation in sorted(relations, key=lambda item: item["relation_id"]):
        key = (relation["head_entity_id"], relation["tail_entity_id"], relation["label"])
        unique.setdefault(key, relation)
    return list(unique.values())


def _positive_pairs(
    relations: Iterable[Mapping[str, Any]], symmetric_labels: set[str]
) -> dict[tuple[str, str], Mapping[str, Any]]:
    positives: dict[tuple[str, str], Mapping[str, Any]] = {}
    for relation in relations:
        directions = [(relation["head_entity_id"], relation["tail_entity_id"])]
        if relation["label"] in symmetric_labels:
            directions.append((relation["tail_entity_id"], relation["head_entity_id"]))
        for direction in directions:
            current = positives.get(direction)
            if current is not None and current["label"] != relation["label"]:
                raise ValueError(f"Conflit de labels non résolu pour la paire {direction}.")
            if current is None or relation["relation_id"] < current["relation_id"]:
                positives[direction] = relation
    return positives


def _between_tokens(sentence: Mapping[str, Any], head: Mapping[str, Any], tail: Mapping[str, Any]) -> tuple[int, list[str], bool]:
    overlap = max(head["token_start"], tail["token_start"]) < min(head["token_end"], tail["token_end"])
    left, right = sorted((head, tail), key=lambda entity: entity["token_start"])
    distance = max(0, right["token_start"] - left["token_end"])
    between = [] if overlap else sentence["tokens"][left["token_end"] : right["token_start"]]
    return distance, between, overlap


def _entity_index(entity_id: str) -> int:
    return int(entity_id.rsplit("#e", 1)[1])


def build_pair_records(
    sentences: list[Mapping[str, Any]],
    entities: list[Mapping[str, Any]],
    relations: list[Mapping[str, Any]],
    bio_entity_ids: set[str],
    relation_labels: set[str],
    symmetric_labels: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Produit toutes les paires orientées sans sous-échantillonnage."""

    entities_by_sentence: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for entity in entities:
        entities_by_sentence[(entity["doc_id"], entity["sentence_id"])].append(entity)
    for relation in relations:
        validate_relation_entities(relation, entities)
        if relation["label"] not in relation_labels:
            raise ValueError(f"Label de relation inconnu : {relation['label']}.")
    deduplicated = _deduplicate_relations(relations)
    positives = _positive_pairs(deduplicated, symmetric_labels)
    records: list[dict[str, Any]] = []
    for sentence in sentences:
        sentence_entities = sorted(
            entities_by_sentence[(sentence["doc_id"], sentence["sentence_id"])], key=lambda entity: _entity_index(entity["entity_id"])
        )
        for head in sentence_entities:
            for tail in sentence_entities:
                if head["entity_id"] == tail["entity_id"]:
                    continue
                positive = positives.get((head["entity_id"], tail["entity_id"]))
                label = positive["label"] if positive else "no_relation"
                distance, between, overlap = _between_tokens(sentence, head, tail)
                records.append(
                    {
                        "schema_version": "1.0",
                        "pair_id": build_pair_id(
                            sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"],
                            _entity_index(head["entity_id"]), _entity_index(tail["entity_id"]),
                        ),
                        "example_id": build_example_id(
                            sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"]
                        ),
                        "corpus": sentence["corpus"],
                        "split": sentence["split"],
                        "doc_id": sentence["doc_id"],
                        "source_doc_id": sentence["source_doc_id"],
                        "sentence_id": sentence["sentence_id"],
                        "text": sentence["text"],
                        "tokens": sentence["tokens"],
                        "head": _entity_projection(head),
                        "tail": _entity_projection(tail),
                        "distance": distance,
                        "e1_before_e2": head["token_start"] < tail["token_start"],
                        "tokens_between": between,
                        "spans_overlap": overlap,
                        "label": label,
                        "is_symmetric_label": label in symmetric_labels,
                        "gold_relation_id": positive["relation_id"] if positive else None,
                        "head_in_bio": head["entity_id"] in bio_entity_ids,
                        "tail_in_bio": tail["entity_id"] in bio_entity_ids,
                        "source": "gold",
                    }
                )
    return records, {"deduplicated_relations": deduplicated, "positive_pairs": positives}


def _relation_stats(records: Iterable[Mapping[str, Any]], sentences: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    records = list(records)
    sentences = list(sentences)
    label_counts = Counter(record["label"] for record in records)
    positives = len(records) - label_counts["no_relation"]
    pair_counts_by_example = Counter(record["example_id"] for record in records)
    sentence_pair_counts = [
        pair_counts_by_example[
            build_example_id(sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"])
        ]
        for sentence in sentences
    ]
    return {
        "pairs": len(records),
        "positive_pairs": positives,
        "negative_pairs": label_counts["no_relation"],
        "negative_to_positive_ratio": label_counts["no_relation"] / positives if positives else None,
        "pairs_per_sentence": {
            "mean": len(records) / len(sentences) if sentences else 0.0,
            "min": min(sentence_pair_counts, default=0),
            "max": max(sentence_pair_counts, default=0),
            "distribution": {
                str(count): frequency for count, frequency in sorted(Counter(sentence_pair_counts).items())
            },
        },
        "by_label": dict(sorted(label_counts.items())),
    }


def prepare_scierc_relations(interim_root: Path, ner_root: Path, output_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    """Audite puis écrit les candidats SciERC exhaustifs, split par split."""

    labels_config = json.loads((project_root / "configs" / "datasets" / "scierc_labels.json").read_text(encoding="utf-8"))
    relation_labels = set(labels_config["relation_labels"])
    symmetric_labels = set(labels_config["symmetric_relation_labels"])
    audits: dict[str, Any] = {}
    loaded: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str]]] = {}
    for split, expected in SCIERC_EXPECTED_COUNTS.items():
        source = interim_root / split
        sentences = _read_jsonl(source / "sentences.jsonl")
        entities = _read_jsonl(source / "entities.jsonl")
        relations = _read_jsonl(source / "relations.jsonl")
        if (len(sentences), len(entities), len(relations)) != (expected["sentences"], expected["entities"], expected["relations"]):
            raise ValueError(f"{split}: comptes canoniques inattendus.")
        observed_labels = {relation["label"] for relation in relations}
        if observed_labels != relation_labels:
            raise ValueError(f"{split}: inventaire relations observé différent : {sorted(observed_labels)}.")
        ner_examples = _read_jsonl(ner_root / f"{split}.jsonl")
        bio_ids = {entity["entity_id"] for example in ner_examples for entity in example["entities"]}
        audits[split] = audit_relation_annotations(sentences, entities, relations, bio_ids, symmetric_labels)
        loaded[split] = (sentences, entities, relations, bio_ids)
    audit_path = project_root / "artifacts" / "relation_candidate_audit_scierc.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps({"by_split": audits}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    conflicts = {split: audit["conflicting_labels"]["groups"] for split, audit in audits.items()}
    if any(conflicts.values()):
        raise ValueError(f"Conflits de labels détectés : {conflicts}. Aucune paire n'a été écrite.")

    schema = json.loads((project_root / "schemas" / "pair_record.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    output_root.mkdir(parents=True, exist_ok=True)
    stats_by_split: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    for split, (sentences, entities, relations, bio_ids) in loaded.items():
        records, details = build_pair_records(sentences, entities, relations, bio_ids, relation_labels, symmetric_labels)
        sentences_by_key = {(item["doc_id"], item["sentence_id"]): item for item in sentences}
        entities_by_id = {item["entity_id"]: item for item in entities}
        for record in records:
            errors = list(validator.iter_errors(record))
            if errors:
                raise ValueError(f"{split}: pair_record invalide : {errors[0].message}")
            sentence = sentences_by_key[(record["doc_id"], record["sentence_id"])]
            validate_pair_record(record, entities_by_id, sentence, relation_labels, symmetric_labels)
        split_stats = _relation_stats(records, sentences)
        raw_symmetric = sum(relation["label"] in symmetric_labels for relation in relations)
        raw_oriented = len(relations) - raw_symmetric
        undeduplicated_expected = raw_oriented + 2 * raw_symmetric
        if undeduplicated_expected != SCIERC_EXPECTED_UNDEDUPLICATED_POSITIVES[split]:
            raise ValueError(f"{split}: positifs bruts={undeduplicated_expected} inattendus.")
        duplicate_effect = sum(
            1 + int(relation["label"] in symmetric_labels)
            for relation in relations
            if relation not in details["deduplicated_relations"]
        )
        expected_after_deduplication = undeduplicated_expected - duplicate_effect
        if split_stats["positive_pairs"] != expected_after_deduplication:
            raise ValueError(
                f"{split}: positifs générés={split_stats['positive_pairs']}, attendu={expected_after_deduplication}."
            )
        _write_jsonl(output_root / f"{split}.jsonl", records)
        stats_by_split[split] = split_stats
        verification[split] = {
            "raw_relations": len(relations),
            "symmetric_raw_relations": raw_symmetric,
            "unduplicated_expected_positives": undeduplicated_expected,
            "duplicate_effect": duplicate_effect,
            "expected_positives_after_deduplication": expected_after_deduplication,
            "generated_positive_pairs": split_stats["positive_pairs"],
            "candidate_pairs": split_stats["pairs"],
        }

    labels = ["no_relation", *sorted(relation_labels)]
    label_map = {
        "labels": labels,
        "label2id": {label: index for index, label in enumerate(labels)},
        "id2label": {str(index): label for index, label in enumerate(labels)},
    }
    (output_root / "relation_label_map.json").write_text(json.dumps(label_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "stats.json").write_text(json.dumps(stats_by_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(path for path in output_root.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "version": SCIERC_RELATIONS_VERSION,
        "schema_version": "1.0",
        "candidate_policy": "intra-phrase, toutes les paires ordonnées, toutes les entités canoniques, négatifs exhaustifs",
        "seed": seed,
        "command": "python -m rke.cli prepare-scierc --stage relations",
        "code_version": _code_version(project_root),
        "files": {path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in files},
        "verification": verification,
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"audit": audits, "stats": stats_by_split, "manifest": manifest}


def _keep_smallest_relation_on_label_conflict(
    relations: list[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Garde le plus petit `relation_id` lorsqu'une paire orientée porte deux labels."""

    by_direction: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for relation in relations:
        by_direction[(relation["head_entity_id"], relation["tail_entity_id"])].append(relation)
    kept: list[Mapping[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for group in by_direction.values():
        labels = {relation["label"] for relation in group}
        if len(labels) == 1:
            kept.extend(group)
            continue
        winner = min(group, key=lambda relation: relation["relation_id"])
        kept.append(winner)
        dropped.extend(
            {
                "kept_relation_id": winner["relation_id"],
                "kept_label": winner["label"],
                "dropped_relation_id": relation["relation_id"],
                "dropped_label": relation["label"],
                "head_entity_id": relation["head_entity_id"],
                "tail_entity_id": relation["tail_entity_id"],
            }
            for relation in group
            if relation["relation_id"] != winner["relation_id"]
        )
    return kept, dropped


def prepare_scier_relations(interim_root: Path, ner_root: Path, output_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    """Audite puis écrit les candidats SciER exhaustifs, `test_ood` séparé."""

    labels_config = json.loads((project_root / "configs" / "datasets" / "scier_labels.json").read_text(encoding="utf-8"))
    relation_labels = set(labels_config["relation_labels"])
    symmetric_labels = set(labels_config["symmetric_relation_labels"])
    audits: dict[str, Any] = {}
    loaded: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str]]] = {}
    for split in SCIER_SPLITS:
        expected = SCIER_EXPECTED_COUNTS[split]
        source = interim_root / split
        sentences = _read_jsonl(source / "sentences.jsonl")
        entities = _read_jsonl(source / "entities.jsonl")
        relations = _read_jsonl(source / "relations.jsonl")
        if (len(sentences), len(entities), len(relations)) != (expected["sentences"], expected["entities"], expected["relations"]):
            raise ValueError(f"{split}: comptes canoniques inattendus.")
        observed_labels = {relation["label"] for relation in relations}
        if not observed_labels <= relation_labels:
            raise ValueError(f"{split}: labels hors inventaire : {sorted(observed_labels - relation_labels)}.")
        ner_examples = _read_jsonl(ner_root / f"{split}.jsonl")
        bio_ids = {entity["entity_id"] for example in ner_examples for entity in example["entities"]}
        if bio_ids != {entity["entity_id"] for entity in entities}:
            raise ValueError(f"{split}: le BIO SciER doit contenir toutes les entités canoniques.")
        audits[split] = audit_relation_annotations(sentences, entities, relations, bio_ids, symmetric_labels)
        loaded[split] = (sentences, entities, relations, bio_ids)
    audit_path = project_root / "artifacts" / "relation_candidate_audit_scier.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, list[Mapping[str, Any]]] = {}
    dropped_conflicts: dict[str, list[dict[str, Any]]] = {}
    for split, (_sentences, _entities, relations, _bio_ids) in loaded.items():
        kept, dropped = _keep_smallest_relation_on_label_conflict(relations)
        resolved[split] = kept
        dropped_conflicts[split] = dropped
    audit_path.write_text(
        json.dumps(
            {"by_split": audits, "label_conflicts_kept_smallest_relation_id": dropped_conflicts},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    schema = json.loads((project_root / "schemas" / "pair_record.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    output_root.mkdir(parents=True, exist_ok=True)
    stats_by_split: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    for split, (sentences, entities, relations, bio_ids) in loaded.items():
        pair_relations = resolved[split]
        records, details = build_pair_records(sentences, entities, pair_relations, bio_ids, relation_labels, symmetric_labels)
        sentences_by_key = {(item["doc_id"], item["sentence_id"]): item for item in sentences}
        entities_by_id = {item["entity_id"]: item for item in entities}
        for record in records:
            errors = list(validator.iter_errors(record))
            if errors:
                raise ValueError(f"{split}: pair_record invalide : {errors[0].message}")
            sentence = sentences_by_key[(record["doc_id"], record["sentence_id"])]
            validate_pair_record(record, entities_by_id, sentence, relation_labels, symmetric_labels)
        split_stats = _relation_stats(records, sentences)
        raw_symmetric = sum(relation["label"] in symmetric_labels for relation in pair_relations)
        raw_oriented = len(pair_relations) - raw_symmetric
        undeduplicated_expected = raw_oriented + 2 * raw_symmetric
        duplicate_effect = sum(
            1 + int(relation["label"] in symmetric_labels)
            for relation in pair_relations
            if relation not in details["deduplicated_relations"]
        )
        expected_after_deduplication = undeduplicated_expected - duplicate_effect
        if split_stats["positive_pairs"] != expected_after_deduplication:
            raise ValueError(
                f"{split}: positifs générés={split_stats['positive_pairs']}, attendu={expected_after_deduplication}."
            )
        unique_relations = len({record["gold_relation_id"] for record in records if record["gold_relation_id"]})
        _write_jsonl(output_root / f"{split}.jsonl", records)
        stats_by_split[split] = {**split_stats, "unique_gold_relations": unique_relations}
        verification[split] = {
            "raw_relations": len(relations),
            "label_conflict_relations_dropped_from_pairs": len(dropped_conflicts[split]),
            "symmetric_raw_relations": raw_symmetric,
            "unduplicated_expected_positives": undeduplicated_expected,
            "duplicate_effect": duplicate_effect,
            "expected_positives_after_deduplication": expected_after_deduplication,
            "generated_positive_pairs": split_stats["positive_pairs"],
            "unique_gold_relations": unique_relations,
            "candidate_pairs": split_stats["pairs"],
        }

    labels = ["no_relation", *sorted(relation_labels)]
    label_map = {
        "labels": labels,
        "label2id": {label: index for index, label in enumerate(labels)},
        "id2label": {str(index): label for index, label in enumerate(labels)},
    }
    (output_root / "relation_label_map.json").write_text(json.dumps(label_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "stats.json").write_text(json.dumps(stats_by_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(path for path in output_root.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "version": "v1",
        "schema_version": "1.0",
        "candidate_policy": "intra-phrase, toutes les paires ordonnées, toutes les entités canoniques, négatifs exhaustifs",
        "seed": seed,
        "command": "python -m rke.cli prepare-scier --stage relations",
        "code_version": _code_version(project_root),
        "files": {path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in files},
        "verification": verification,
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"audit": audits, "stats": stats_by_split, "manifest": manifest}
