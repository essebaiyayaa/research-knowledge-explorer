"""Préparation BIO plate à partir des enregistrements canoniques SciERC."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator

from rke.data.adapters import SCIERC_EXPECTED_COUNTS, SCIER_EXPECTED_COUNTS, SCIER_SPLITS, select_flat_entities
from rke.ids import build_example_id
from rke.data.validate import validate_entity_identity, validate_ner_example


SCIERC_NER_VERSION = "v1"
SCIERC_NER_EXPECTED_DROPPED = {"train": 61, "dev": 7, "test": 20}
SCIERC_NER_EXPECTED_RELATION_LOSSES = {"train": 15, "dev": 8, "test": 8}


def bio_to_spans(tags: list[str]) -> list[dict[str, Any]]:
    """Convertit un BIO IOB2 strict en spans `[start, end)`.

    Toute séquence `I-` sans `B-` correspondant est invalide.
    """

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
            raise ValueError(f"I-{current_type} sans B- correspondant à l'index {index}.")
    return spans


def spans_to_bio(tokens: list[str], entities: Iterable[Mapping[str, Any]]) -> list[str]:
    """Encode les entités plates dans des tags BIO, sans retokenisation."""

    tags = ["O"] * len(tokens)
    for entity in entities:
        start, end, entity_type = entity["token_start"], entity["token_end"], entity["type"]
        if not (0 <= start < end <= len(tokens)):
            raise ValueError(f"Span BIO hors bornes : {start}, {end}.")
        if any(tag != "O" for tag in tags[start:end]):
            raise ValueError("Les entités BIO retenues se chevauchent.")
        tags[start] = f"B-{entity_type}"
        for index in range(start + 1, end):
            tags[index] = f"I-{entity_type}"
    return tags


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _assert_no_unsupported_overlaps(entities: list[Mapping[str, Any]], sentence_key: str) -> None:
    for index, first in enumerate(entities):
        for second in entities[index + 1 :]:
            start = max(first["token_start"], second["token_start"])
            end = min(first["token_end"], second["token_end"])
            if start >= end:
                continue
            same_span = (first["token_start"], first["token_end"]) == (second["token_start"], second["token_end"])
            if same_span:
                raise ValueError(f"{sentence_key}: même span détecté ; la règle BIO SciERC ne le couvre pas.")
            first_contains_second = first["token_start"] <= second["token_start"] and second["token_end"] <= first["token_end"]
            second_contains_first = second["token_start"] <= first["token_start"] and first["token_end"] <= second["token_end"]
            if not first_contains_second and not second_contains_first:
                raise ValueError(f"{sentence_key}: croisement partiel détecté ; la règle BIO SciERC ne le couvre pas.")


def _entity_projection(entity: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "entity_id": entity["entity_id"],
        "token_start": entity["token_start"],
        "token_end": entity["token_end"],
        "type": entity["type"],
    }


def _selected_outer(entity: Mapping[str, Any], kept: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
    containers = [
        candidate
        for candidate in kept
        if candidate["token_start"] <= entity["token_start"]
        and entity["token_end"] <= candidate["token_end"]
    ]
    if not containers:
        raise ValueError(f"{entity['entity_id']}: entité supprimée sans entité extérieure retenue.")
    return min(
        containers,
        key=lambda candidate: (
            -(candidate["token_end"] - candidate["token_start"]),
            candidate["token_start"],
            candidate["original_index"],
        ),
    )


def build_ner_examples(
    sentences: Iterable[Mapping[str, Any]], entities: Iterable[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Crée les records NER plats et leur traçabilité de suppressions."""

    entities_by_sentence: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for original_index, entity in enumerate(entities):
        validate_entity_identity(entity)
        copied = dict(entity)
        copied["original_index"] = original_index
        entities_by_sentence[(copied["doc_id"], copied["sentence_id"])].append(copied)
    examples: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    for sentence in sentences:
        key = (sentence["doc_id"], sentence["sentence_id"])
        sentence_entities = entities_by_sentence[key]
        _assert_no_unsupported_overlaps(sentence_entities, f"{sentence['doc_id']}/{sentence['sentence_id']}")
        kept, dropped = select_flat_entities(sentence_entities)
        kept_records = [_entity_projection(entity) for entity in sorted(kept, key=lambda item: item["original_index"])]
        dropped_records = []
        for entity in sorted(dropped, key=lambda item: item["original_index"]):
            outer = _selected_outer(entity, kept)
            trace = {
                **_entity_projection(entity),
                "containing_entity_id": outer["entity_id"],
                "reason": "overlap_longest_span",
            }
            dropped_records.append(trace)
            dropped_rows.append(
                {
                    "schema_version": "1.0",
                    "example_id": build_example_id(
                        sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"]
                    ),
                    "corpus": sentence["corpus"],
                    "split": sentence["split"],
                    "doc_id": sentence["doc_id"],
                    "source_doc_id": sentence["source_doc_id"],
                    "sentence_id": sentence["sentence_id"],
                    **trace,
                }
            )
        examples.append(
            {
                "schema_version": "1.0",
                "example_id": build_example_id(
                    sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"]
                ),
                "corpus": sentence["corpus"],
                "split": sentence["split"],
                "doc_id": sentence["doc_id"],
                "source_doc_id": sentence["source_doc_id"],
                "sentence_id": sentence["sentence_id"],
                "tokens": sentence["tokens"],
                "bio_tags": spans_to_bio(sentence["tokens"], kept_records),
                "entities": kept_records,
                "dropped_entities": dropped_records,
            }
        )
    return examples, dropped_rows


def build_label_map(types: list[str]) -> dict[str, Any]:
    """Retourne la label map stable, `O` en première position."""

    labels = ["O"] + [f"{prefix}-{entity_type}" for entity_type in sorted(types) for prefix in ("B", "I")]
    return {
        "types": sorted(types),
        "label2id": {label: index for index, label in enumerate(labels)},
        "id2label": {str(index): label for index, label in enumerate(labels)},
    }


def validate_declared_entity_types(observed_types: set[str], declared_types: list[str]) -> None:
    """Refuse un inventaire déclaré différent de celui observé dans le corpus."""

    if observed_types != set(declared_types):
        raise ValueError(
            "Les types observés ne correspondent pas à l'inventaire déclaré : "
            f"observés={sorted(observed_types)}, déclarés={sorted(declared_types)}."
        )


def build_stats(examples: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    examples = list(examples)
    total_tokens = sum(len(example["tokens"]) for example in examples)
    o_tokens = sum(tag == "O" for example in examples for tag in example["bio_tags"])
    entities = [entity for example in examples for entity in example["entities"]]
    frequencies = Counter(entity["type"] for entity in entities)
    average_length = (
        sum(entity["token_end"] - entity["token_start"] for entity in entities) / len(entities)
        if entities
        else 0.0
    )
    return {
        "sentences": len(examples),
        "tokens": total_tokens,
        "o_tokens": o_tokens,
        "o_proportion": o_tokens / total_tokens if total_tokens else 0.0,
        "entities": len(entities),
        "average_entity_length_tokens": average_length,
        "entities_by_type": dict(sorted(frequencies.items())),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_version(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def prepare_scierc_ner(interim_root: Path, output_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    """Produit SciERC NER v1 à partir des JSONL canoniques, sans retokeniser."""

    output_root.mkdir(parents=True, exist_ok=True)
    stats_by_split: dict[str, Any] = {}
    all_types: set[str] = set()
    verification: dict[str, Any] = {}
    schema = json.loads((project_root / "schemas" / "ner_example.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for split, expected in SCIERC_EXPECTED_COUNTS.items():
        source = interim_root / split
        sentences = _read_jsonl(source / "sentences.jsonl")
        entities = _read_jsonl(source / "entities.jsonl")
        relations = _read_jsonl(source / "relations.jsonl")
        examples, dropped = build_ner_examples(sentences, entities)
        for example in examples:
            errors = list(validator.iter_errors(example))
            if errors:
                raise ValueError(f"{split}: ner_example ne valide pas : {errors[0].message}")
            validate_ner_example(example)
        for example in examples:
            all_types.update(entity["type"] for entity in example["entities"])
        dropped_ids = {entity["entity_id"] for entity in dropped}
        kept_ids = {entity["entity_id"] for example in examples for entity in example["entities"]}
        relation_losses = sum(
            relation["head_entity_id"] in dropped_ids or relation["tail_entity_id"] in dropped_ids
            for relation in relations
        )
        checks = {
            "canonical_entities": len(entities),
            "bio_entities": len(kept_ids),
            "dropped_entities": len(dropped_ids),
            "relations_losing_an_endpoint": relation_losses,
        }
        if checks["bio_entities"] + checks["dropped_entities"] != expected["entities"]:
            raise ValueError(f"{split}: conservation des entités BIO invalide : {checks}.")
        if checks["dropped_entities"] != SCIERC_NER_EXPECTED_DROPPED[split]:
            raise ValueError(f"{split}: suppressions={checks['dropped_entities']} au lieu de {SCIERC_NER_EXPECTED_DROPPED[split]}.")
        if checks["relations_losing_an_endpoint"] != SCIERC_NER_EXPECTED_RELATION_LOSSES[split]:
            raise ValueError(f"{split}: pertes relations={checks['relations_losing_an_endpoint']} au lieu de {SCIERC_NER_EXPECTED_RELATION_LOSSES[split]}.")
        _write_jsonl(output_root / f"{split}.jsonl", examples)
        _write_jsonl(output_root / f"dropped_entities_{split}.jsonl", dropped)
        stats_by_split[split] = build_stats(examples)
        verification[split] = checks

    labels_config = json.loads(
        (project_root / "configs" / "datasets" / "scierc_labels.json").read_text(encoding="utf-8")
    )
    declared_types = labels_config["entity_types"]
    validate_declared_entity_types(all_types, declared_types)
    label_map = build_label_map(declared_types)
    (output_root / "label_map.json").write_text(json.dumps(label_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "types.json").write_text(json.dumps(label_map["types"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "stats.json").write_text(json.dumps(stats_by_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(path for path in output_root.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "version": SCIERC_NER_VERSION,
        "schema_version": "1.0",
        "overlap_policy": {
            "name": "longest_span",
            "order": "longueur décroissante, début croissant, rang d'origine",
            "scope": "BIO uniquement ; les JSONL canoniques et relations ne sont pas modifiés",
        },
        "seed": seed,
        "command": "python -m rke.cli prepare-scierc --stage ner",
        "code_version": _code_version(project_root),
        "files": {path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in files},
        "verification": verification,
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "stats": stats_by_split}


def prepare_scier_ner(interim_root: Path, output_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    """Produit SciER NER v1. Aucun chevauchement : le BIO reprend toutes les entités."""

    output_root.mkdir(parents=True, exist_ok=True)
    stats_by_split: dict[str, Any] = {}
    all_types: set[str] = set()
    verification: dict[str, Any] = {}
    schema = json.loads((project_root / "schemas" / "ner_example.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for split in SCIER_SPLITS:
        expected = SCIER_EXPECTED_COUNTS[split]
        source = interim_root / split
        sentences = _read_jsonl(source / "sentences.jsonl")
        entities = _read_jsonl(source / "entities.jsonl")
        examples, dropped = build_ner_examples(sentences, entities)
        for example in examples:
            errors = list(validator.iter_errors(example))
            if errors:
                raise ValueError(f"{split}: ner_example ne valide pas : {errors[0].message}")
            validate_ner_example(example)
            decoded = bio_to_spans(example["bio_tags"])
            projected = [
                {"token_start": entity["token_start"], "token_end": entity["token_end"], "type": entity["type"]}
                for entity in example["entities"]
            ]
            if decoded != projected:
                raise ValueError(f"{split}: round-trip BIO invalide pour {example['example_id']}.")
        for example in examples:
            all_types.update(entity["type"] for entity in example["entities"])
        kept_ids = {entity["entity_id"] for example in examples for entity in example["entities"]}
        checks = {
            "canonical_entities": len(entities),
            "bio_entities": len(kept_ids),
            "dropped_entities": len(dropped),
            "ner_recall_ceiling": (len(kept_ids) / len(entities)) if entities else 0.0,
        }
        if checks["canonical_entities"] != expected["entities"]:
            raise ValueError(f"{split}: entités canoniques={checks['canonical_entities']} au lieu de {expected['entities']}.")
        if checks["dropped_entities"] or checks["bio_entities"] != checks["canonical_entities"]:
            raise ValueError(f"{split}: le BIO SciER n'est pas complet : {checks}.")
        if checks["ner_recall_ceiling"] != 1.0:
            raise ValueError(f"{split}: plafond de rappel={checks['ner_recall_ceiling']} au lieu de 1.0.")
        _write_jsonl(output_root / f"{split}.jsonl", examples)
        _write_jsonl(output_root / f"dropped_entities_{split}.jsonl", dropped)
        stats_by_split[split] = build_stats(examples)
        verification[split] = checks

    labels_config = json.loads(
        (project_root / "configs" / "datasets" / "scier_labels.json").read_text(encoding="utf-8")
    )
    declared_types = labels_config["entity_types"]
    validate_declared_entity_types(all_types, declared_types)
    label_map = build_label_map(declared_types)
    (output_root / "label_map.json").write_text(json.dumps(label_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "types.json").write_text(json.dumps(label_map["types"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "stats.json").write_text(json.dumps(stats_by_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = sorted(path for path in output_root.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "version": "v1",
        "schema_version": "1.0",
        "overlap_policy": {
            "name": "none",
            "scope": "SciER n'a aucun chevauchement ; le BIO conserve toutes les entités canoniques",
        },
        "ner_recall_ceiling": 1.0,
        "seed": seed,
        "command": "python -m rke.cli prepare-scier --stage ner",
        "code_version": _code_version(project_root),
        "files": {path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in files},
        "verification": verification,
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "stats": stats_by_split}
