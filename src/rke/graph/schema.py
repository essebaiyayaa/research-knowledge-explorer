"""Schéma Neo4j : contraintes d'unicité et index pour le graphe RKE."""

from __future__ import annotations

from typing import Any


SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
    "CREATE CONSTRAINT sentence_key_unique IF NOT EXISTS FOR (s:Sentence) REQUIRE s.sentence_key IS UNIQUE",
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
    "CREATE CONSTRAINT concept_canonical_unique IF NOT EXISTS FOR (c:Concept) REQUIRE c.canonical_id IS UNIQUE",
    "CREATE CONSTRAINT person_id_unique IF NOT EXISTS FOR (p:Person) REQUIRE p.person_id IS UNIQUE",
    "CREATE CONSTRAINT organization_id_unique IF NOT EXISTS FOR (o:Organization) REQUIRE o.organization_id IS UNIQUE",
    "CREATE INDEX doc_openalex_idx IF NOT EXISTS FOR (d:Document) ON (d.openalex_id)",
    "CREATE INDEX doc_doi_idx IF NOT EXISTS FOR (d:Document) ON (d.doi)",
    "CREATE INDEX doc_arxiv_idx IF NOT EXISTS FOR (d:Document) ON (d.arxiv_id)",
    "CREATE INDEX doc_split_idx IF NOT EXISTS FOR (d:Document) ON (d.split)",
    "CREATE INDEX sentence_doc_idx IF NOT EXISTS FOR (s:Sentence) ON (s.doc_id)",
    "CREATE INDEX entity_doc_idx IF NOT EXISTS FOR (e:Entity) ON (e.doc_id)",
    "CREATE INDEX entity_graph_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.graph_type)",
    "CREATE INDEX entity_canonical_idx IF NOT EXISTS FOR (e:Entity) ON (e.canonical_id)",
    "CREATE INDEX concept_type_idx IF NOT EXISTS FOR (c:Concept) ON (c.graph_type)",
    "CREATE INDEX person_openalex_idx IF NOT EXISTS FOR (p:Person) ON (p.openalex_id)",
    "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.name)",
    "CREATE INDEX organization_openalex_idx IF NOT EXISTS FOR (o:Organization) ON (o.openalex_id)",
    "CREATE FULLTEXT INDEX document_fulltext IF NOT EXISTS FOR (d:Document) ON EACH [d.title, d.source_doc_id]",
    "CREATE FULLTEXT INDEX concept_fulltext IF NOT EXISTS FOR (c:Concept) ON EACH [c.name, c.normalized_name]",
    "CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.text]",
)


def ensure_schema(session: Any) -> int:
    """Applique toutes les contraintes et index Neo4j de manière idempotente."""

    for statement in SCHEMA_STATEMENTS:
        session.run(statement).consume()
    return len(SCHEMA_STATEMENTS)
