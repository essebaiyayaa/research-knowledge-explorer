"""Export gold SciERC destiné au chargement du graphe."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator

from rke.data.adapters import SCIERC_EXPECTED_COUNTS
from rke.data.validate import validate_relation_entities


SCIERC_GRAPH_VERSION = "v1"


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


def convert_graph_label(label: str, mapping: Mapping[str, Any], kind: str) -> Any:
    """Applique l'unique frontière explicite corpus vers graphe.

    Aucun remplacement implicite de tiret ou de casse n'est admis : un label
    absent de la table versionnée provoque une erreur explicite.
    """

    try:
        return mapping[label]
    except KeyError as error:
        raise ValueError(f"{kind} SciERC absent de la table graphe : {label}.") from error


def _load_schema_validators(project_root: Path) -> dict[str, Draft202012Validator]:
    return {
        name: Draft202012Validator(
            json.loads((project_root / "schemas" / f"graph_{name}_record.json").read_text(encoding="utf-8"))
        )
        for name in ("document", "sentence", "entity", "relation")
    }


def _validate_export_record(validator: Draft202012Validator, record: Mapping[str, Any], name: str) -> None:
    errors = list(validator.iter_errors(record))
    if errors:
        raise ValueError(f"graph {name} invalide : {errors[0].message}")


def deduplicate_graph_relations(
    relations: Iterable[Mapping[str, Any]], symmetric_labels: set[str]
) -> list[Mapping[str, Any]]:
    """Déduplique les annotations gold avant export, sans toucher à l'interim.

    Les labels symétriques utilisent une clé non orientée : une annotation dans
    les deux sens reste une seule arête de graphe. Pour les autres labels, la
    direction fait partie de la clé.
    """

    unique: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for relation in sorted(relations, key=lambda item: item["relation_id"]):
        if relation["label"] in symmetric_labels:
            key = (relation["label"], *sorted((relation["head_entity_id"], relation["tail_entity_id"])))
        else:
            key = (relation["label"], relation["head_entity_id"], relation["tail_entity_id"])
        unique.setdefault(key, relation)
    return list(unique.values())


def prepare_scierc_graph(interim_root: Path, output_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    """Exporte le gold SciERC filtré de `Generic`, sans modifier les corpus."""

    type_map = json.loads((project_root / "configs" / "graph" / "scierc_type_map.json").read_text(encoding="utf-8"))
    relation_map = json.loads((project_root / "configs" / "graph" / "scierc_relation_map.json").read_text(encoding="utf-8"))
    labels_config = json.loads((project_root / "configs" / "datasets" / "scierc_labels.json").read_text(encoding="utf-8"))
    symmetric_labels = set(labels_config["symmetric_relation_labels"])
    validators = _load_schema_validators(project_root)
    all_records: dict[str, list[dict[str, Any]]] = {name: [] for name in validators}
    verification: dict[str, Any] = {}

    for split, expected in SCIERC_EXPECTED_COUNTS.items():
        source = interim_root / split
        sentences = _read_jsonl(source / "sentences.jsonl")
        entities = _read_jsonl(source / "entities.jsonl")
        relations = _read_jsonl(source / "relations.jsonl")
        if (len(sentences), len(entities), len(relations)) != (expected["sentences"], expected["entities"], expected["relations"]):
            raise ValueError(f"{split}: comptes canoniques inattendus pour l'export graphe.")
        sentence_by_key = {(sentence["doc_id"], sentence["sentence_id"]): sentence for sentence in sentences}
        for relation in relations:
            validate_relation_entities(relation, entities)
            if relation["label"] == "no_relation":
                raise ValueError("no_relation ne peut pas être exporté vers le graphe.")
        unique_relations = deduplicate_graph_relations(relations, symmetric_labels)
        documents: dict[str, dict[str, Any]] = {}
        for sentence in sentences:
            documents.setdefault(
                sentence["doc_id"],
                {
                    "schema_version": "1.0",
                    "doc_id": sentence["doc_id"],
                    "source_doc_id": sentence["source_doc_id"],
                    "split": split,
                    "title": None,
                    "doi": None,
                    "arxiv_id": None,
                    "year": None,
                    "venue": None,
                    "openalex_id": None,
                    "status": "done",
                    "status_message": None,
                },
            )
        graph_sentences = [
            {
                "schema_version": "1.0",
                "doc_id": sentence["doc_id"],
                "source_doc_id": sentence["source_doc_id"],
                "split": split,
                "sentence_id": sentence["sentence_id"],
                "text": sentence["text"],
                "tokens": sentence["tokens"],
                "page": None,
                "source": "gold-annotation",
            }
            for sentence in sentences
        ]
        generic_ids = {entity["entity_id"] for entity in entities if entity["type"] == "Generic"}
        retained_entities = [entity for entity in entities if entity["entity_id"] not in generic_ids]
        graph_entities: list[dict[str, Any]] = []
        for entity in retained_entities:
            mapped_type = convert_graph_label(entity["type"], type_map, "type")
            graph_entities.append(
                {
                    "schema_version": "1.0",
                    "entity_id": entity["entity_id"],
                    "canonical_id": None,
                    "doc_id": entity["doc_id"],
                    "source_doc_id": entity["source_doc_id"],
                    "split": split,
                    "sentence_id": entity["sentence_id"],
                    "text": entity["text"],
                    "original_type": entity["type"],
                    "graph_type": mapped_type["graph_type"],
                    "graph_display_type": mapped_type["display_name"],
                    "token_start": entity["token_start"],
                    "token_end": entity["token_end"],
                    "page": None,
                    "model_name": "gold-annotation",
                    "model_version": "scierc-v1",
                    "is_gold": True,
                    "score": None,
                }
            )
        retained_entity_ids = {entity["entity_id"] for entity in retained_entities}
        graph_relations: list[dict[str, Any]] = []
        removed_relations = 0
        for relation in unique_relations:
            if relation["head_entity_id"] not in retained_entity_ids or relation["tail_entity_id"] not in retained_entity_ids:
                removed_relations += 1
                continue
            head = next(entity for entity in retained_entities if entity["entity_id"] == relation["head_entity_id"])
            sentence = sentence_by_key[(head["doc_id"], head["sentence_id"])]
            graph_label = convert_graph_label(relation["label"], relation_map, "relation")
            if "-" in graph_label:
                raise ValueError(f"Le label graphe contient un tiret : {graph_label}.")
            graph_relations.append(
                {
                    "schema_version": "1.0",
                    "relation_id": relation["relation_id"],
                    "doc_id": head["doc_id"],
                    "source_doc_id": head["source_doc_id"],
                    "split": split,
                    "sentence_id": head["sentence_id"],
                    "evidence_sentence": sentence["text"],
                    "page": None,
                    "head_entity_id": relation["head_entity_id"],
                    "tail_entity_id": relation["tail_entity_id"],
                    "original_label": relation["label"],
                    "graph_label": graph_label,
                    "symmetric": relation["label"] in symmetric_labels,
                    "model_name": "gold-annotation",
                    "model_version": "scierc-v1",
                    "is_gold": True,
                    "score": None,
                }
            )
        split_records = {
            "document": list(documents.values()),
            "sentence": graph_sentences,
            "entity": graph_entities,
            "relation": graph_relations,
        }
        for name, records in split_records.items():
            for record in records:
                _validate_export_record(validators[name], record, name)
                all_records[name].append(record)
        verification[split] = {
            "documents": len(documents),
            "sentences": len(sentences),
            "entities_input": len(entities),
            "entities_kept": len(graph_entities),
            "generic_entities_removed": len(generic_ids),
            "relations_input": len(relations),
            "relations_unique": len(unique_relations),
            "relations_kept": len(graph_relations),
            "relations_removed_with_generic": removed_relations,
        }

    output_root.mkdir(parents=True, exist_ok=True)
    names = {"document": "documents", "sentence": "sentences", "entity": "entities", "relation": "relations"}
    for singular, plural in names.items():
        _write_jsonl(output_root / f"{plural}.jsonl", all_records[singular])
    files = sorted(path for path in output_root.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "version": SCIERC_GRAPH_VERSION,
        "schema_version": "1.0",
        "source": "SciERC gold annotations ; types et relations convertis uniquement à la frontière graphe",
        "seed": seed,
        "command": "python -m rke.cli prepare-scierc --stage graph",
        "code_version": _code_version(project_root),
        "files": {path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in files},
        "verification": verification,
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"verification": verification, "manifest": manifest}
