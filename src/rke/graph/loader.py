"""Chargeur idempotent des exports SciERC gold et des paquets d'ingestion vers Neo4j."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator

from rke.evaluation.io import read_jsonl, sha256
from rke.graph.client import GraphClient
from rke.ingestion.names import normalize_entity_name
from rke.ingestion.resolution import canonical_id as build_canonical_id
from rke.ingestion.resolution import load_aliases


CORE_FILES: dict[str, str] = {
    "documents.jsonl": "graph_document_record.json",
    "sentences.jsonl": "graph_sentence_record.json",
    "entities.jsonl": "graph_entity_record.json",
    "relations.jsonl": "graph_relation_record.json",
}

INGESTION_EXTRA_FILES: dict[str, str] = {
    "persons.jsonl": "graph_person_record.json",
    "organizations.jsonl": "graph_organization_record.json",
    "authored.jsonl": "graph_authored_record.json",
    "affiliated_with.jsonl": "graph_affiliated_with_record.json",
    "cites.jsonl": "graph_cites_record.json",
    "mentions.jsonl": "graph_mentions_record.json",
}

_SAFE_REL_TYPE = re.compile(r"^[A-Z_]+$")


def _chunks(rows: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def verify_manifest(directory: Path) -> dict[str, Any]:
    """Vérifie la présence, la taille et le SHA-256 de chaque fichier déclaré dans MANIFEST.json."""

    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.is_file():
        raise ValueError(f"MANIFEST.json introuvable dans {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError(f"MANIFEST.json invalide ou vide dans {directory}")
    for filename, meta in files.items():
        file_path = directory / filename
        if not file_path.is_file():
            raise ValueError(f"Fichier manquant déclaré dans MANIFEST.json : {file_path}")
        expected_size = meta.get("size_bytes")
        if expected_size is not None and file_path.stat().st_size != int(expected_size):
            raise ValueError(
                f"Taille inattendue pour {file_path} : {file_path.stat().st_size} != {expected_size}"
            )
        expected_sha = meta.get("sha256")
        if expected_sha is not None and sha256(file_path) != str(expected_sha):
            raise ValueError(f"Empreinte SHA-256 invalide pour {file_path}")
    return manifest


def _allowed_relation_labels(project_root: Path) -> set[str]:
    relation_map_path = project_root / "configs" / "graph" / "scierc_relation_map.json"
    mapping = json.loads(relation_map_path.read_text(encoding="utf-8"))
    labels = set(mapping.values())
    for label in labels:
        if not _SAFE_REL_TYPE.fullmatch(label):
            raise ValueError(f"Label de relation graphe invalide dans la configuration : {label}")
    return labels


def _validate_records(
    project_root: Path,
    loaded: Mapping[str, list[dict[str, Any]]],
    schema_names: Mapping[str, str],
) -> None:
    for filename, rows in loaded.items():
        schema_file = project_root / "schemas" / schema_names[filename]
        validator = Draft202012Validator(json.loads(schema_file.read_text(encoding="utf-8")))
        for index, record in enumerate(rows):
            errors = list(validator.iter_errors(record))
            if errors:
                raise ValueError(f"{filename} ligne {index + 1} invalide : {errors[0].message}")


def _prepare_documents(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for row in rows:
        prepared.append(
            {
                "doc_id": row["doc_id"],
                "source_doc_id": row["source_doc_id"],
                "split": row["split"],
                "title": row.get("title"),
                "doi": row.get("doi"),
                "arxiv_id": row.get("arxiv_id"),
                "year": row.get("year"),
                "venue": row.get("venue"),
                "openalex_id": row.get("openalex_id"),
                "status": row["status"],
                "status_message": row.get("status_message"),
                "match_method": row.get("match_method"),
                "metadata_source_json": (
                    json.dumps(row["metadata_source"], ensure_ascii=False, sort_keys=True)
                    if row.get("metadata_source") is not None
                    else None
                ),
                "quality_flags": list(row.get("quality_flags") or []),
                "grobid_reference_count": row.get("grobid_reference_count"),
                "openalex_referenced_works_count": row.get("openalex_referenced_works_count"),
            }
        )
    return prepared


def _prepare_sentences(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "sentence_key": f"{row['doc_id']}/{row['sentence_id']}",
            "doc_id": row["doc_id"],
            "source_doc_id": row["source_doc_id"],
            "split": row["split"],
            "sentence_id": row["sentence_id"],
            "text": row["text"],
            "tokens": list(row["tokens"]),
            "page": row.get("page"),
            "source": row["source"],
            "section": row.get("section"),
            "element_type": row.get("element_type"),
            "selection_method": row.get("selection_method"),
            "quality_flags": list(row.get("quality_flags") or []),
        }
        for row in rows
    ]


def _prepare_entities_and_concepts(
    rows: list[dict[str, Any]],
    *,
    resolve_missing_concepts: bool,
    aliases_mapping: Mapping[tuple[str, str], str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    entities: list[dict[str, Any]] = []
    concepts_by_id: dict[str, dict[str, Any]] = {}
    concept_links: list[dict[str, Any]] = []

    for row in rows:
        graph_type = row["graph_type"]
        normalized = normalize_entity_name(row["text"])
        alias_target = aliases_mapping.get((graph_type, normalized))
        key_name = normalize_entity_name(alias_target) if alias_target else normalized
        cid = row.get("canonical_id")
        if cid is None and resolve_missing_concepts:
            cid = build_canonical_id(graph_type, key_name)

        entities.append(
            {
                "entity_id": row["entity_id"],
                "canonical_id": row.get("canonical_id"),
                "doc_id": row["doc_id"],
                "source_doc_id": row["source_doc_id"],
                "split": row["split"],
                "sentence_id": row["sentence_id"],
                "sentence_key": f"{row['doc_id']}/{row['sentence_id']}",
                "text": row["text"],
                "original_type": row["original_type"],
                "graph_type": graph_type,
                "graph_display_type": row["graph_display_type"],
                "token_start": row["token_start"],
                "token_end": row["token_end"],
                "page": row.get("page"),
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "is_gold": bool(row["is_gold"]),
                "score": row.get("score"),
                "quality_flags": list(row.get("quality_flags") or []),
                "selection_method": row.get("selection_method"),
            }
        )
        if cid is not None:
            concepts_by_id.setdefault(
                cid,
                {
                    "canonical_id": cid,
                    "name": alias_target or row["text"],
                    "normalized_name": key_name,
                    "graph_type": graph_type,
                    "graph_display_type": row["graph_display_type"],
                },
            )
            concept_links.append({"entity_id": row["entity_id"], "canonical_id": cid})

    return entities, list(concepts_by_id.values()), concept_links


def _prepare_mentions(
    mention_rows: list[dict[str, Any]] | None,
    entity_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    source_rows = mention_rows if mention_rows is not None else entity_rows
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in source_rows:
        sentence_key = f"{row['doc_id']}/{row['sentence_id']}"
        key = (sentence_key, row["entity_id"])
        unique.setdefault(
            key,
            {
                "sentence_key": sentence_key,
                "entity_id": row["entity_id"],
                "doc_id": row["doc_id"],
                "canonical_id": row.get("canonical_id"),
                "page": row.get("page"),
            },
        )
    return list(unique.values())


def _dedupe_by_key(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        unique.setdefault(tuple(row[k] for k in keys), row)
    return list(unique.values())


def _purge_documents(tx: Any, doc_ids: list[str]) -> None:
    tx.run(
        "UNWIND $doc_ids AS doc_id MATCH (e:Entity {doc_id: doc_id}) DETACH DELETE e",
        doc_ids=doc_ids,
    ).consume()
    tx.run(
        "UNWIND $doc_ids AS doc_id MATCH (s:Sentence {doc_id: doc_id}) DETACH DELETE s",
        doc_ids=doc_ids,
    ).consume()
    tx.run(
        "UNWIND $doc_ids AS doc_id MATCH ()-[r:AUTHORED|AFFILIATED_WITH|CITES {doc_id: doc_id}]->() DELETE r",
        doc_ids=doc_ids,
    ).consume()


def _write_batches(
    tx: Any,
    query: str,
    rows: list[dict[str, Any]],
    batch_size: int,
) -> None:
    for chunk in _chunks(rows, batch_size):
        tx.run(query, rows=chunk).consume()


def load_graph_directory(
    client: GraphClient,
    directory: Path,
    project_root: Path,
    *,
    verify_manifest_flag: bool = True,
    validate_schemas: bool = True,
    ensure_schema_flag: bool = True,
    resolve_missing_concepts: bool = False,
    replace_existing: bool = False,
    batch_size: int = 500,
) -> dict[str, Any]:
    """Charge un dossier JSONL graphe (export SciERC ou paquet d'ingestion) dans Neo4j."""

    directory = directory.resolve()
    if verify_manifest_flag:
        verify_manifest(directory)

    is_ingestion = any((directory / name).is_file() for name in INGESTION_EXTRA_FILES)
    schema_names = dict(CORE_FILES)
    if is_ingestion:
        schema_names.update(INGESTION_EXTRA_FILES)

    loaded: dict[str, list[dict[str, Any]]] = {}
    for filename in schema_names:
        file_path = directory / filename
        if not file_path.is_file():
            raise ValueError(f"Fichier graphe manquant : {file_path}")
        loaded[filename] = read_jsonl(file_path)

    if validate_schemas:
        _validate_records(project_root, loaded, schema_names)

    allowed_labels = _allowed_relation_labels(project_root)
    relations_by_label: dict[str, list[dict[str, Any]]] = {}
    for row in loaded["relations.jsonl"]:
        graph_label = str(row["graph_label"])
        if graph_label not in allowed_labels or not _SAFE_REL_TYPE.fullmatch(graph_label):
            raise ValueError(f"Label de relation graphe non autorisé : {graph_label}")
        relations_by_label.setdefault(graph_label, []).append(
            {
                "relation_id": row["relation_id"],
                "doc_id": row["doc_id"],
                "source_doc_id": row["source_doc_id"],
                "split": row["split"],
                "sentence_id": row["sentence_id"],
                "evidence_sentence": row["evidence_sentence"],
                "page": row.get("page"),
                "head_entity_id": row["head_entity_id"],
                "tail_entity_id": row["tail_entity_id"],
                "original_label": row["original_label"],
                "graph_label": graph_label,
                "symmetric": bool(row["symmetric"]),
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "is_gold": bool(row["is_gold"]),
                "score": row.get("score"),
                "head_canonical_id": row.get("head_canonical_id"),
                "tail_canonical_id": row.get("tail_canonical_id"),
                "quality_flags": list(row.get("quality_flags") or []),
                "selection_method": row.get("selection_method"),
            }
        )

    aliases_path = project_root / "configs" / "resolution" / "aliases_v1.json"
    aliases_mapping = load_aliases(aliases_path)["mapping"] if aliases_path.is_file() else {}

    documents = _prepare_documents(loaded["documents.jsonl"])
    sentences = _prepare_sentences(loaded["sentences.jsonl"])
    entities, concepts, concept_links = _prepare_entities_and_concepts(
        loaded["entities.jsonl"],
        resolve_missing_concepts=resolve_missing_concepts,
        aliases_mapping=aliases_mapping,
    )
    mentions = _prepare_mentions(
        loaded["mentions.jsonl"] if is_ingestion else None,
        loaded["entities.jsonl"],
    )

    persons = _dedupe_by_key(loaded.get("persons.jsonl", []), "person_id")
    organizations = _dedupe_by_key(loaded.get("organizations.jsonl", []), "organization_id")
    authored = _dedupe_by_key(loaded.get("authored.jsonl", []), "person_id", "doc_id")
    affiliated_with = _dedupe_by_key(
        loaded.get("affiliated_with.jsonl", []), "person_id", "organization_id", "doc_id"
    )
    cites = _dedupe_by_key(
        loaded.get("cites.jsonl", []), "citing_openalex_id", "cited_openalex_id", "doc_id"
    )

    if ensure_schema_flag:
        client.ensure_schema()

    def _load_tx(tx: Any) -> None:
        if replace_existing and documents:
            _purge_documents(tx, [doc["doc_id"] for doc in documents])

        # Si un stub externe (CITES) porte déjà l'openalex_id d'un document réel, on le promeut.
        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            WITH row WHERE row.openalex_id IS NOT NULL
            MATCH (stub:Document {openalex_id: row.openalex_id, status: 'external'})
            WHERE NOT EXISTS { MATCH (:Document {doc_id: row.doc_id}) }
            SET stub.doc_id = row.doc_id
            """,
            documents,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MERGE (d:Document {doc_id: row.doc_id})
            SET d.source_doc_id = row.source_doc_id,
                d.split = row.split,
                d.title = row.title,
                d.doi = row.doi,
                d.arxiv_id = row.arxiv_id,
                d.year = row.year,
                d.venue = row.venue,
                d.openalex_id = row.openalex_id,
                d.status = row.status,
                d.status_message = row.status_message,
                d.match_method = row.match_method,
                d.metadata_source_json = row.metadata_source_json,
                d.quality_flags = row.quality_flags,
                d.grobid_reference_count = row.grobid_reference_count,
                d.openalex_referenced_works_count = row.openalex_referenced_works_count
            """,
            documents,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MERGE (s:Sentence {sentence_key: row.sentence_key})
            SET s.doc_id = row.doc_id,
                s.source_doc_id = row.source_doc_id,
                s.split = row.split,
                s.sentence_id = row.sentence_id,
                s.text = row.text,
                s.tokens = row.tokens,
                s.page = row.page,
                s.source = row.source,
                s.section = row.section,
                s.element_type = row.element_type,
                s.selection_method = row.selection_method,
                s.quality_flags = row.quality_flags
            WITH s, row
            MATCH (d:Document {doc_id: row.doc_id})
            MERGE (d)-[:HAS_SENTENCE]->(s)
            """,
            sentences,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MERGE (c:Concept {canonical_id: row.canonical_id})
            ON CREATE SET c.name = row.name
            SET c.normalized_name = row.normalized_name,
                c.graph_type = row.graph_type,
                c.graph_display_type = row.graph_display_type
            """,
            concepts,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MERGE (e:Entity {entity_id: row.entity_id})
            SET e.canonical_id = row.canonical_id,
                e.doc_id = row.doc_id,
                e.source_doc_id = row.source_doc_id,
                e.split = row.split,
                e.sentence_id = row.sentence_id,
                e.text = row.text,
                e.original_type = row.original_type,
                e.graph_type = row.graph_type,
                e.graph_display_type = row.graph_display_type,
                e.token_start = row.token_start,
                e.token_end = row.token_end,
                e.page = row.page,
                e.model_name = row.model_name,
                e.model_version = row.model_version,
                e.is_gold = row.is_gold,
                e.score = row.score,
                e.quality_flags = row.quality_flags,
                e.selection_method = row.selection_method
            """,
            entities,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MATCH (e:Entity {entity_id: row.entity_id})
            MATCH (c:Concept {canonical_id: row.canonical_id})
            MERGE (e)-[:INSTANCE_OF]->(c)
            """,
            concept_links,
            batch_size,
        )

        _write_batches(
            tx,
            """
            UNWIND $rows AS row
            MATCH (s:Sentence {sentence_key: row.sentence_key})
            MATCH (e:Entity {entity_id: row.entity_id})
            MERGE (s)-[r:MENTIONS]->(e)
            SET r.doc_id = row.doc_id,
                r.canonical_id = row.canonical_id,
                r.page = row.page
            """,
            mentions,
            batch_size,
        )

        for graph_label, rel_rows in sorted(relations_by_label.items()):
            _write_batches(
                tx,
                f"""
                UNWIND $rows AS row
                MATCH (h:Entity {{entity_id: row.head_entity_id}})
                MATCH (t:Entity {{entity_id: row.tail_entity_id}})
                MERGE (h)-[r:{graph_label} {{relation_id: row.relation_id}}]->(t)
                SET r.doc_id = row.doc_id,
                    r.source_doc_id = row.source_doc_id,
                    r.split = row.split,
                    r.sentence_id = row.sentence_id,
                    r.evidence_sentence = row.evidence_sentence,
                    r.page = row.page,
                    r.original_label = row.original_label,
                    r.graph_label = row.graph_label,
                    r.symmetric = row.symmetric,
                    r.model_name = row.model_name,
                    r.model_version = row.model_version,
                    r.is_gold = row.is_gold,
                    r.score = row.score,
                    r.head_canonical_id = row.head_canonical_id,
                    r.tail_canonical_id = row.tail_canonical_id,
                    r.quality_flags = row.quality_flags,
                    r.selection_method = row.selection_method
                """,
                rel_rows,
                batch_size,
            )

        if is_ingestion:
            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                MERGE (p:Person {person_id: row.person_id})
                SET p.name = row.name,
                    p.openalex_id = coalesce(row.openalex_id, p.openalex_id),
                    p.orcid = coalesce(row.orcid, p.orcid),
                    p.grobid_name = coalesce(row.grobid_name, p.grobid_name),
                    p.metadata_source = row.metadata_source,
                    p.match_method = row.match_method
                """,
                persons,
                batch_size,
            )

            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                MERGE (o:Organization {organization_id: row.organization_id})
                SET o.name = row.name,
                    o.openalex_id = coalesce(row.openalex_id, o.openalex_id),
                    o.metadata_source = row.metadata_source,
                    o.match_method = row.match_method
                """,
                organizations,
                batch_size,
            )

            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                MATCH (p:Person {person_id: row.person_id})
                MATCH (d:Document {doc_id: row.doc_id})
                MERGE (p)-[r:AUTHORED {doc_id: row.doc_id}]->(d)
                SET r.match_method = row.match_method,
                    r.metadata_source = row.metadata_source
                """,
                authored,
                batch_size,
            )

            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                MATCH (p:Person {person_id: row.person_id})
                MATCH (o:Organization {organization_id: row.organization_id})
                MERGE (p)-[r:AFFILIATED_WITH {doc_id: row.doc_id}]->(o)
                SET r.match_method = row.match_method,
                    r.metadata_source = row.metadata_source
                """,
                affiliated_with,
                batch_size,
            )

            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                WITH row WHERE NOT EXISTS { MATCH (:Document {openalex_id: row.cited_openalex_id}) }
                MERGE (stub:Document {doc_id: row.cited_openalex_id})
                ON CREATE SET stub.source_doc_id = row.cited_openalex_id,
                              stub.split = 'external',
                              stub.openalex_id = row.cited_openalex_id,
                              stub.status = 'external'
                """,
                cites,
                batch_size,
            )

            _write_batches(
                tx,
                """
                UNWIND $rows AS row
                MATCH (citing:Document {doc_id: row.doc_id})
                MATCH (cited:Document {openalex_id: row.cited_openalex_id})
                MERGE (citing)-[r:CITES {doc_id: row.doc_id}]->(cited)
                SET r.citing_openalex_id = row.citing_openalex_id,
                    r.cited_openalex_id = row.cited_openalex_id,
                    r.metadata_source = row.metadata_source
                """,
                cites,
                batch_size,
            )

    client.execute_write(_load_tx)
    return {
        "directory": str(directory),
        "kind": "ingestion" if is_ingestion else "scierc_gold",
        "counts": {
            "documents": len(documents),
            "sentences": len(sentences),
            "entities": len(entities),
            "concepts": len(concepts),
            "relations": sum(len(v) for v in relations_by_label.values()),
            "mentions": len(mentions),
            "persons": len(persons),
            "organizations": len(organizations),
            "authored": len(authored),
            "affiliated_with": len(affiliated_with),
            "cites": len(cites),
        },
    }


def load_scierc_graph(
    client: GraphClient,
    project_root: Path,
    *,
    graph_dir: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Charge l'export gold SciERC (`data/processed/scierc/v1/graph/`)."""

    target = Path(graph_dir) if graph_dir is not None else project_root / "data" / "processed" / "scierc" / "v1" / "graph"
    return load_graph_directory(client, target, project_root, **kwargs)


def load_all_ingestion_packages(
    client: GraphClient,
    project_root: Path,
    *,
    ingestion_root: Path | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Charge tous les paquets d'ingestion présents sous `data/processed/ingestion/v1/`."""

    root = Path(ingestion_root) if ingestion_root is not None else project_root / "data" / "processed" / "ingestion" / "v1"
    if not root.is_dir():
        raise ValueError(f"Dossier des paquets d'ingestion introuvable : {root}")
    packages = sorted(path for path in root.iterdir() if path.is_dir() and (path / "documents.jsonl").is_file())
    if not packages:
        raise ValueError(f"Aucun paquet d'ingestion trouvé dans {root}")
    results = []
    for index, package_dir in enumerate(packages):
        step_kwargs = dict(kwargs)
        if index > 0:
            step_kwargs["ensure_schema_flag"] = False
        results.append(load_graph_directory(client, package_dir, project_root, **step_kwargs))
    return results
