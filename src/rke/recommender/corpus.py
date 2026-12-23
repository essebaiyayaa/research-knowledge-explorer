"""Extraction de documents et de signaux graphe pour le moteur de recommandation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rke.evaluation.io import read_jsonl
from rke.graph.client import GraphClient
from rke.ingestion.names import normalize_entity_name
from rke.ingestion.resolution import canonical_id as build_canonical_id
from rke.ingestion.resolution import load_aliases


@dataclass
class DocumentRecord:
    """Représentation unifiée d'un document pour les recommandations contenu et graphe."""

    doc_id: str
    source_doc_id: str
    split: str
    title: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    status: str = "done"
    text: str = ""
    concepts: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: set[tuple[str, str, str]] = field(default_factory=set)
    persons: dict[str, str] = field(default_factory=dict)
    cited_openalex_ids: set[str] = field(default_factory=set)

    def specter_text(self, sep_token: str = " [SEP] ") -> str:
        """Formate le couple titre + texte attendu par SPECTER2."""

        clean_title = (self.title or "").strip()
        clean_text = self.text.strip()
        if clean_title and clean_text:
            return f"{clean_title}{sep_token}{clean_text}"
        return clean_title or clean_text

    def tfidf_text(self) -> str:
        """Texte complet utilisé par TF-IDF (titre pondéré + contenu)."""

        clean_title = (self.title or "").strip()
        clean_text = self.text.strip()
        if clean_title and clean_text:
            return f"{clean_title}\n{clean_text}"
        return clean_title or clean_text

    def to_metadata(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_doc_id": self.source_doc_id,
            "split": self.split,
            "title": self.title,
            "year": self.year,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "openalex_id": self.openalex_id,
            "status": self.status,
            "text_preview": self.text[:300],
            "concept_count": len(self.concepts),
            "relation_count": len(self.relations),
            "author_count": len(self.persons),
            "citation_count": len(self.cited_openalex_ids),
        }


def _canonical_relation_key(
    head_cid: str,
    graph_label: str,
    tail_cid: str,
    *,
    symmetric: bool,
) -> tuple[str, str, str]:
    if symmetric and head_cid > tail_cid:
        return (tail_cid, graph_label, head_cid)
    return (head_cid, graph_label, tail_cid)


def _merge_directory_into_corpus(
    directory: Path,
    docs_by_id: dict[str, DocumentRecord],
    *,
    resolve_missing_concepts: bool,
    aliases_mapping: Mapping[tuple[str, str], str],
) -> None:
    doc_rows = read_jsonl(directory / "documents.jsonl")
    sentence_rows = read_jsonl(directory / "sentences.jsonl")
    entity_rows = read_jsonl(directory / "entities.jsonl")
    relation_rows = read_jsonl(directory / "relations.jsonl")

    local_docs: dict[str, DocumentRecord] = {}
    for row in doc_rows:
        doc = DocumentRecord(
            doc_id=row["doc_id"],
            source_doc_id=row["source_doc_id"],
            split=row["split"],
            title=row.get("title"),
            year=row.get("year"),
            doi=row.get("doi"),
            arxiv_id=row.get("arxiv_id"),
            openalex_id=row.get("openalex_id"),
            status=row.get("status", "done"),
        )
        local_docs[doc.doc_id] = doc
        docs_by_id[doc.doc_id] = doc

    sentences_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in sentence_rows:
        sentences_by_doc.setdefault(row["doc_id"], []).append(row)
    for doc_id, sents in sentences_by_doc.items():
        if doc_id not in local_docs:
            continue
        # Conserve l'abstract et le corps dans l'ordre du document
        local_docs[doc_id].text = " ".join(s["text"].strip() for s in sents if s.get("text"))

    entity_to_concept: dict[str, str] = {}
    for row in entity_rows:
        doc = local_docs.get(row["doc_id"])
        if doc is None:
            continue
        graph_type = row["graph_type"]
        normalized = normalize_entity_name(row["text"])
        alias_target = aliases_mapping.get((graph_type, normalized))
        key_name = normalize_entity_name(alias_target) if alias_target else normalized
        cid = row.get("canonical_id")
        if cid is None and resolve_missing_concepts:
            cid = build_canonical_id(graph_type, key_name)
        if cid is None:
            continue
        entity_to_concept[row["entity_id"]] = cid
        entry = doc.concepts.setdefault(
            cid,
            {
                "canonical_id": cid,
                "name": alias_target or row["text"],
                "normalized_name": key_name,
                "graph_type": graph_type,
                "graph_display_type": row["graph_display_type"],
                "count": 0,
            },
        )
        entry["count"] += 1

    for row in relation_rows:
        doc = local_docs.get(row["doc_id"])
        if doc is None:
            continue
        head_cid = row.get("head_canonical_id") or entity_to_concept.get(row["head_entity_id"])
        tail_cid = row.get("tail_canonical_id") or entity_to_concept.get(row["tail_entity_id"])
        if head_cid and tail_cid:
            doc.relations.add(
                _canonical_relation_key(
                    head_cid,
                    row["graph_label"],
                    tail_cid,
                    symmetric=bool(row.get("symmetric", False)),
                )
            )

    persons_path = directory / "persons.jsonl"
    authored_path = directory / "authored.jsonl"
    if persons_path.is_file() and authored_path.is_file():
        person_names = {row["person_id"]: row["name"] for row in read_jsonl(persons_path)}
        for row in read_jsonl(authored_path):
            doc = local_docs.get(row["doc_id"])
            if doc is not None:
                pid = row["person_id"]
                doc.persons[pid] = person_names.get(pid, pid)

    cites_path = directory / "cites.jsonl"
    if cites_path.is_file():
        for row in read_jsonl(cites_path):
            doc = local_docs.get(row["doc_id"])
            if doc is not None and row.get("cited_openalex_id"):
                doc.cited_openalex_ids.add(row["cited_openalex_id"])


def load_corpus_from_directories(
    project_root: Path,
    *,
    include_scierc: bool = True,
    include_ingestion: bool = True,
    package_dirs: Sequence[Path] | None = None,
    resolve_missing_concepts: bool = True,
) -> list[DocumentRecord]:
    """Charge les documents directement depuis les exports JSONL locaux."""

    aliases_path = project_root / "configs" / "resolution" / "aliases_v1.json"
    aliases_mapping = load_aliases(aliases_path)["mapping"] if aliases_path.is_file() else {}
    docs_by_id: dict[str, DocumentRecord] = {}

    if include_scierc:
        scierc_dir = project_root / "data" / "processed" / "scierc" / "v1" / "graph"
        if scierc_dir.is_dir():
            _merge_directory_into_corpus(
                scierc_dir,
                docs_by_id,
                resolve_missing_concepts=resolve_missing_concepts,
                aliases_mapping=aliases_mapping,
            )

    if include_ingestion:
        ingestion_root = project_root / "data" / "processed" / "ingestion" / "v1"
        if ingestion_root.is_dir():
            for pkg in sorted(p for p in ingestion_root.iterdir() if p.is_dir() and (p / "documents.jsonl").is_file()):
                _merge_directory_into_corpus(
                    pkg,
                    docs_by_id,
                    resolve_missing_concepts=resolve_missing_concepts,
                    aliases_mapping=aliases_mapping,
                )

    for pkg in package_dirs or ():
        pkg_path = pkg if pkg.is_absolute() else project_root / pkg
        if (pkg_path / "documents.jsonl").is_file():
            _merge_directory_into_corpus(
                pkg_path,
                docs_by_id,
                resolve_missing_concepts=resolve_missing_concepts,
                aliases_mapping=aliases_mapping,
            )

    return list(docs_by_id.values())


def load_corpus_from_neo4j(
    client: GraphClient,
    *,
    include_external: bool = False,
) -> list[DocumentRecord]:
    """Extrait les documents, textes, concepts, relations, auteurs et citations depuis Neo4j."""

    def _query(tx: Any) -> list[DocumentRecord]:
        where_clause = "" if include_external else "WHERE coalesce(d.status, '') <> 'external'"
        doc_rows = list(
            tx.run(
                f"""
                MATCH (d:Document)
                {where_clause}
                RETURN d.doc_id AS doc_id,
                       d.source_doc_id AS source_doc_id,
                       d.split AS split,
                       d.title AS title,
                       d.year AS year,
                       d.doi AS doi,
                       d.arxiv_id AS arxiv_id,
                       d.openalex_id AS openalex_id,
                       d.status AS status
                ORDER BY d.doc_id
                """
            )
        )
        docs: dict[str, DocumentRecord] = {}
        for row in doc_rows:
            docs[row["doc_id"]] = DocumentRecord(
                doc_id=row["doc_id"],
                source_doc_id=row["source_doc_id"] or row["doc_id"],
                split=row["split"] or "unknown",
                title=row["title"],
                year=row["year"],
                doi=row["doi"],
                arxiv_id=row["arxiv_id"],
                openalex_id=row["openalex_id"],
                status=row["status"] or "done",
            )

        for row in tx.run(
            """
            MATCH (d:Document)-[:HAS_SENTENCE]->(s:Sentence)
            RETURN d.doc_id AS doc_id, s.sentence_id AS sentence_id, s.text AS text
            ORDER BY d.doc_id, s.sentence_id
            """
        ):
            doc = docs.get(row["doc_id"])
            if doc is not None and row["text"]:
                doc.text = f"{doc.text} {row['text'].strip()}".strip() if doc.text else row["text"].strip()

        for row in tx.run(
            """
            MATCH (e:Entity)-[:INSTANCE_OF]->(c:Concept)
            RETURN e.doc_id AS doc_id,
                   c.canonical_id AS canonical_id,
                   c.name AS name,
                   c.normalized_name AS normalized_name,
                   c.graph_type AS graph_type,
                   c.graph_display_type AS graph_display_type,
                   count(e) AS mention_count
            """
        ):
            doc = docs.get(row["doc_id"])
            if doc is not None:
                doc.concepts[row["canonical_id"]] = {
                    "canonical_id": row["canonical_id"],
                    "name": row["name"],
                    "normalized_name": row["normalized_name"],
                    "graph_type": row["graph_type"],
                    "graph_display_type": row["graph_display_type"],
                    "count": int(row["mention_count"]),
                }

        for row in tx.run(
            """
            MATCH (h:Entity)-[r]->(t:Entity)
            WHERE NOT type(r) IN ['HAS_SENTENCE', 'MENTIONS', 'INSTANCE_OF', 'AUTHORED', 'AFFILIATED_WITH', 'CITES']
            OPTIONAL MATCH (h)-[:INSTANCE_OF]->(hc:Concept)
            OPTIONAL MATCH (t)-[:INSTANCE_OF]->(tc:Concept)
            WITH r, coalesce(hc.canonical_id, h.canonical_id) AS hcid, coalesce(tc.canonical_id, t.canonical_id) AS tcid
            WHERE hcid IS NOT NULL AND tcid IS NOT NULL
            RETURN r.doc_id AS doc_id, type(r) AS graph_label, coalesce(r.symmetric, false) AS symmetric, hcid, tcid
            """
        ):
            doc = docs.get(row["doc_id"])
            if doc is not None:
                doc.relations.add(
                    _canonical_relation_key(
                        row["hcid"],
                        row["graph_label"],
                        row["tcid"],
                        symmetric=bool(row["symmetric"]),
                    )
                )

        for row in tx.run(
            """
            MATCH (p:Person)-[:AUTHORED]->(d:Document)
            RETURN d.doc_id AS doc_id, p.person_id AS person_id, p.name AS name
            """
        ):
            doc = docs.get(row["doc_id"])
            if doc is not None:
                doc.persons[row["person_id"]] = row["name"] or row["person_id"]

        for row in tx.run(
            """
            MATCH (d:Document)-[r:CITES]->(cited:Document)
            RETURN d.doc_id AS doc_id, coalesce(r.cited_openalex_id, cited.openalex_id, cited.doc_id) AS cited_id
            """
        ):
            doc = docs.get(row["doc_id"])
            if doc is not None and row["cited_id"]:
                doc.cited_openalex_ids.add(row["cited_id"])

        return list(docs.values())

    return client.execute_read(_query)
