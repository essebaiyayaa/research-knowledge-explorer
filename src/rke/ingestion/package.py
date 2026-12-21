"""Paquet graphe par document, chargeable sans PDF ni API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rke.evaluation.io import sha256, write_jsonl
from rke.ids import safe_record_component


def _validator(project: Path, name: str) -> Draft202012Validator:
    schema = json.loads((project / "schemas" / name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _validate_all(validator: Draft202012Validator, records: list[dict[str, Any]], name: str) -> None:
    for record in records:
        errors = list(validator.iter_errors(record))
        if errors:
            raise ValueError(f"{name} invalide : {errors[0].message}")


def write_document_package(
    project: Path,
    doc_id: str,
    payload: dict[str, Any],
    *,
    output_root: Path | None = None,
) -> Path:
    root = Path(output_root) if output_root is not None else project / "data" / "processed" / "ingestion" / "v1"
    output = root / doc_id
    output.mkdir(parents=True, exist_ok=True)
    files = {
        "documents.jsonl": payload["documents"],
        "sentences.jsonl": payload["sentences"],
        "entities.jsonl": payload["entities"],
        "relations.jsonl": payload["relations"],
        "persons.jsonl": payload["persons"],
        "organizations.jsonl": payload["organizations"],
        "authored.jsonl": payload["authored"],
        "affiliated_with.jsonl": payload["affiliated_with"],
        "cites.jsonl": payload["cites"],
        "mentions.jsonl": payload["mentions"],
    }
    schema_names = {
        "documents.jsonl": "graph_document_record.json",
        "sentences.jsonl": "graph_sentence_record.json",
        "entities.jsonl": "graph_entity_record.json",
        "relations.jsonl": "graph_relation_record.json",
        "persons.jsonl": "graph_person_record.json",
        "organizations.jsonl": "graph_organization_record.json",
        "authored.jsonl": "graph_authored_record.json",
        "affiliated_with.jsonl": "graph_affiliated_with_record.json",
        "cites.jsonl": "graph_cites_record.json",
        "mentions.jsonl": "graph_mentions_record.json",
    }
    for filename, records in files.items():
        _validate_all(_validator(project, schema_names[filename]), records, filename)
        write_jsonl(output / filename, records)
    manifest_files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "schema_version": "1.0",
        "doc_id": doc_id,
        "files": {path.name: {"sha256": sha256(path), "size_bytes": path.stat().st_size} for path in manifest_files},
    }
    (output / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def local_person_id(doc_id: str, name: str) -> str:
    return f"local-person:{safe_record_component(doc_id)}:{safe_record_component(name)}"


def local_org_id(doc_id: str, name: str) -> str:
    return f"local-org:{safe_record_component(doc_id)}:{safe_record_component(name)}"
