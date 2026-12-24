"""Requêtes Cypher de lecture pour l'API FastAPI (documents, graphe Cytoscape, preuves)."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from rke.graph.client import GraphClient


_SPECIAL_LUCENE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


def _escape_lucene(text: str) -> str:
    cleaned = _SPECIAL_LUCENE.sub(r"\\\1", text.strip())
    return " ".join(part for part in cleaned.split() if part)


def _node_record(node_id: str, label: str, node_type: str, **properties: Any) -> dict[str, Any]:
    return {
        "id": node_id,
        "label": label,
        "node_type": node_type,
        "properties": {k: v for k, v in properties.items() if v is not None},
    }


def _edge_record(edge_id: str, source: str, target: str, label: str, **properties: Any) -> dict[str, Any]:
    return {
        "id": edge_id,
        "source": source,
        "target": target,
        "label": label,
        "properties": {k: v for k, v in properties.items() if v is not None},
    }


def list_documents(
    client: GraphClient,
    *,
    split: str | None = None,
    status: str | None = None,
    q: str | None = None,
    include_external: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Retourne la liste paginée des documents chargés dans Neo4j."""

    def _query(tx: Any) -> dict[str, Any]:
        conditions: list[str] = []
        params: dict[str, Any] = {"limit": int(limit), "offset": int(offset)}
        if not include_external:
            conditions.append("coalesce(d.status, '') <> 'external'")
        if split:
            conditions.append("d.split = $split")
            params["split"] = split
        if status:
            conditions.append("d.status = $status")
            params["status"] = status
        if q and q.strip():
            conditions.append(
                "(toLower(coalesce(d.title, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(d.source_doc_id, '')) CONTAINS toLower($q) "
                "OR toLower(d.doc_id) CONTAINS toLower($q))"
            )
            params["q"] = q.strip()
        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        total_row = tx.run(f"MATCH (d:Document) {where_sql} RETURN count(d) AS total", **params).single()
        total = int(total_row["total"]) if total_row else 0

        rows = list(
            tx.run(
                f"""
                MATCH (d:Document)
                {where_sql}
                OPTIONAL MATCH (e:Entity {{doc_id: d.doc_id}})
                WITH d, count(DISTINCT e) AS entity_count
                OPTIONAL MATCH (:Entity {{doc_id: d.doc_id}})-[r]->(:Entity {{doc_id: d.doc_id}})
                WITH d, entity_count, count(DISTINCT r) AS relation_count
                RETURN d.doc_id AS doc_id,
                       d.source_doc_id AS source_doc_id,
                       d.split AS split,
                       d.title AS title,
                       d.year AS year,
                       d.doi AS doi,
                       d.arxiv_id AS arxiv_id,
                       d.openalex_id AS openalex_id,
                       d.status AS status,
                       d.match_method AS match_method,
                       coalesce(d.quality_flags, []) AS quality_flags,
                       entity_count,
                       relation_count
                ORDER BY CASE WHEN d.split = 'inference' THEN 0 ELSE 1 END,
                         coalesce(d.year, 0) DESC,
                         d.doc_id
                SKIP $offset LIMIT $limit
                """,
                **params,
            )
        )
        items = [
            {
                "doc_id": r["doc_id"],
                "source_doc_id": r["source_doc_id"] or r["doc_id"],
                "split": r["split"] or "unknown",
                "title": r["title"],
                "year": r["year"],
                "doi": r["doi"],
                "arxiv_id": r["arxiv_id"],
                "openalex_id": r["openalex_id"],
                "status": r["status"] or "done",
                "match_method": r["match_method"],
                "quality_flags": list(r["quality_flags"] or []),
                "entity_count": int(r["entity_count"]),
                "relation_count": int(r["relation_count"]),
            }
            for r in rows
        ]
        return {"total": total, "items": items}

    return client.execute_read(_query)


def get_document_detail(client: GraphClient, doc_id: str) -> dict[str, Any] | None:
    """Retourne les métadonnées complètes, auteurs, citations, concepts et relations d'un document."""

    def _query(tx: Any) -> dict[str, Any] | None:
        doc_row = tx.run(
            """
            MATCH (d:Document {doc_id: $doc_id})
            OPTIONAL MATCH (d)-[:HAS_SENTENCE]->(s:Sentence)
            WITH d, count(DISTINCT s) AS sentence_count
            RETURN d, sentence_count
            """,
            doc_id=doc_id,
        ).single()
        if not doc_row:
            return None
        d = dict(doc_row["d"])
        meta_raw = d.get("metadata_source_json")
        metadata_source = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw else {}

        authors = []
        for row in tx.run(
            """
            MATCH (p:Person)-[:AUTHORED]->(d:Document {doc_id: $doc_id})
            OPTIONAL MATCH (p)-[aff:AFFILIATED_WITH {doc_id: $doc_id}]->(o:Organization)
            RETURN p.person_id AS person_id,
                   p.name AS name,
                   p.openalex_id AS openalex_id,
                   p.orcid AS orcid,
                   collect(DISTINCT {organization_id: o.organization_id, name: o.name, openalex_id: o.openalex_id}) AS orgs
            ORDER BY p.name
            """,
            doc_id=doc_id,
        ):
            orgs = [o for o in row["orgs"] if o.get("organization_id")]
            authors.append(
                {
                    "person_id": row["person_id"],
                    "name": row["name"],
                    "openalex_id": row["openalex_id"],
                    "orcid": row["orcid"],
                    "organizations": orgs,
                }
            )

        citations = [
            {
                "doc_id": r["doc_id"],
                "openalex_id": r["openalex_id"],
                "title": r["title"],
                "year": r["year"],
                "status": r["status"],
            }
            for r in tx.run(
                """
                MATCH (:Document {doc_id: $doc_id})-[:CITES]->(c:Document)
                RETURN c.doc_id AS doc_id, c.openalex_id AS openalex_id, c.title AS title, c.year AS year, c.status AS status
                ORDER BY coalesce(c.title, c.doc_id)
                LIMIT 100
                """,
                doc_id=doc_id,
            )
        ]

        concepts = [
            {
                "canonical_id": r["canonical_id"],
                "name": r["name"],
                "graph_type": r["graph_type"],
                "graph_display_type": r["graph_display_type"],
                "mentions": int(r["mentions"]),
            }
            for r in tx.run(
                """
                MATCH (e:Entity {doc_id: $doc_id})
                OPTIONAL MATCH (e)-[:INSTANCE_OF]->(c:Concept)
                WITH coalesce(c.canonical_id, e.entity_id) AS cid,
                     coalesce(c.name, e.text) AS cname,
                     e.graph_type AS gtype,
                     e.graph_display_type AS dtype,
                     count(e) AS mentions
                RETURN cid AS canonical_id, cname AS name, gtype AS graph_type, dtype AS graph_display_type, mentions
                ORDER BY mentions DESC, name
                LIMIT 100
                """,
                doc_id=doc_id,
            )
        ]

        relations = [
            {
                "relation_id": r["relation_id"],
                "head_entity_id": r["head_entity_id"],
                "head_text": r["head_text"],
                "head_type": r["head_type"],
                "tail_entity_id": r["tail_entity_id"],
                "tail_text": r["tail_text"],
                "tail_type": r["tail_type"],
                "graph_label": r["graph_label"],
                "score": r["score"],
                "page": r["page"],
                "evidence_sentence": r["evidence_sentence"],
                "model_name": r["model_name"],
                "is_gold": r["is_gold"],
            }
            for r in tx.run(
                """
                MATCH (h:Entity {doc_id: $doc_id})-[r]->(t:Entity {doc_id: $doc_id})
                RETURN r.relation_id AS relation_id,
                       h.entity_id AS head_entity_id,
                       h.text AS head_text,
                       h.graph_display_type AS head_type,
                       t.entity_id AS tail_entity_id,
                       t.text AS tail_text,
                       t.graph_display_type AS tail_type,
                       type(r) AS graph_label,
                       r.score AS score,
                       r.page AS page,
                       r.evidence_sentence AS evidence_sentence,
                       r.model_name AS model_name,
                       r.is_gold AS is_gold
                ORDER BY coalesce(r.score, 1.0) DESC, r.relation_id
                LIMIT 150
                """,
                doc_id=doc_id,
            )
        ]

        return {
            "doc_id": d["doc_id"],
            "source_doc_id": d.get("source_doc_id") or d["doc_id"],
            "split": d.get("split") or "unknown",
            "title": d.get("title"),
            "year": d.get("year"),
            "doi": d.get("doi"),
            "arxiv_id": d.get("arxiv_id"),
            "openalex_id": d.get("openalex_id"),
            "status": d.get("status") or "done",
            "status_message": d.get("status_message"),
            "venue": d.get("venue"),
            "match_method": d.get("match_method"),
            "metadata_source": metadata_source,
            "quality_flags": list(d.get("quality_flags") or []),
            "grobid_reference_count": d.get("grobid_reference_count"),
            "openalex_referenced_works_count": d.get("openalex_referenced_works_count"),
            "entity_count": sum(c["mentions"] for c in concepts),
            "relation_count": len(relations),
            "sentence_count": int(doc_row["sentence_count"]),
            "authors": authors,
            "citations": citations,
            "concepts": concepts,
            "relations": relations,
        }

    return client.execute_read(_query)


def get_graph_overview(
    client: GraphClient,
    *,
    limit: int = 80,
    min_score: float = 0.5,
    split: str | None = None,
) -> dict[str, Any]:
    """Retourne un sous-graphe représentatif (relations scientifiques + documents) pour l'aperçu initial."""

    def _query(tx: Any) -> dict[str, Any]:
        split_filter = "AND r.split = $split" if split else ""
        rows = list(
            tx.run(
                f"""
                MATCH (h:Entity)-[r]->(t:Entity)
                WHERE coalesce(r.score, 1.0) >= $min_score
                  {split_filter}
                RETURN h, r, t, type(r) AS rel_type
                ORDER BY CASE WHEN r.split = 'inference' THEN 0 ELSE 1 END,
                         coalesce(r.score, 1.0) DESC,
                         r.relation_id
                LIMIT $limit
                """,
                limit=int(limit),
                min_score=float(min_score),
                split=split,
            )
        )
        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[str, dict[str, Any]] = {}
        for row in rows:
            h = dict(row["h"])
            t = dict(row["t"])
            r = dict(row["r"])
            rel_type = row["rel_type"]
            nodes.setdefault(
                h["entity_id"],
                _node_record(
                    h["entity_id"],
                    h["text"],
                    h.get("graph_type") or "Entity",
                    display_type=h.get("graph_display_type"),
                    canonical_id=h.get("canonical_id"),
                    doc_id=h.get("doc_id"),
                    score=h.get("score"),
                    is_gold=h.get("is_gold"),
                ),
            )
            nodes.setdefault(
                t["entity_id"],
                _node_record(
                    t["entity_id"],
                    t["text"],
                    t.get("graph_type") or "Entity",
                    display_type=t.get("graph_display_type"),
                    canonical_id=t.get("canonical_id"),
                    doc_id=t.get("doc_id"),
                    score=t.get("score"),
                    is_gold=t.get("is_gold"),
                ),
            )
            rel_id = r["relation_id"]
            edges.setdefault(
                rel_id,
                _edge_record(
                    rel_id,
                    h["entity_id"],
                    t["entity_id"],
                    rel_type,
                    relation_id=rel_id,
                    score=r.get("score"),
                    page=r.get("page"),
                    doc_id=r.get("doc_id"),
                    evidence_sentence=r.get("evidence_sentence"),
                    model_name=r.get("model_name"),
                    is_gold=r.get("is_gold"),
                    symmetric=r.get("symmetric"),
                ),
            )
        return {"center_id": None, "nodes": list(nodes.values()), "edges": list(edges.values())}

    return client.execute_read(_query)


def search_graph(
    client: GraphClient,
    query: str,
    *,
    node_type: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Recherche plein-texte sur les concepts, entités, documents et personnes."""

    cleaned = query.strip()
    if not cleaned:
        return {"query": query, "hits": []}
    escaped = _escape_lucene(cleaned)

    def _query(tx: Any) -> dict[str, Any]:
        hits: list[dict[str, Any]] = []
        if node_type in (None, "", "Concept"):
            try:
                rows = list(
                    tx.run(
                        """
                        CALL db.index.fulltext.queryNodes('concept_fulltext', $q) YIELD node, score
                        RETURN node.canonical_id AS id, node.name AS label, node.graph_type AS gtype,
                               node.graph_display_type AS dtype, score
                        LIMIT $limit
                        """,
                        q=escaped,
                        limit=int(limit),
                    )
                )
            except Exception:
                rows = list(
                    tx.run(
                        """
                        MATCH (c:Concept)
                        WHERE toLower(c.name) CONTAINS toLower($raw)
                        RETURN c.canonical_id AS id, c.name AS label, c.graph_type AS gtype,
                               c.graph_display_type AS dtype, 1.0 AS score
                        LIMIT $limit
                        """,
                        raw=cleaned,
                        limit=int(limit),
                    )
                )
            for r in rows:
                hits.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "node_type": r["gtype"] or "Concept",
                        "score": float(r["score"]),
                        "subtitle": f"Concept · {r['dtype'] or r['gtype']}",
                        "properties": {"kind": "Concept", "graph_type": r["gtype"]},
                    }
                )

        if node_type in (None, "", "Document"):
            try:
                rows = list(
                    tx.run(
                        """
                        CALL db.index.fulltext.queryNodes('document_fulltext', $q) YIELD node, score
                        WHERE coalesce(node.status, '') <> 'external'
                        RETURN node.doc_id AS id, coalesce(node.title, node.source_doc_id) AS label,
                               node.split AS split, node.year AS year, score
                        LIMIT $limit
                        """,
                        q=escaped,
                        limit=int(limit),
                    )
                )
            except Exception:
                rows = list(
                    tx.run(
                        """
                        MATCH (d:Document)
                        WHERE coalesce(d.status, '') <> 'external'
                          AND (toLower(coalesce(d.title, '')) CONTAINS toLower($raw)
                               OR toLower(coalesce(d.source_doc_id, '')) CONTAINS toLower($raw))
                        RETURN d.doc_id AS id, coalesce(d.title, d.source_doc_id) AS label,
                               d.split AS split, d.year AS year, 1.0 AS score
                        LIMIT $limit
                        """,
                        raw=cleaned,
                        limit=int(limit),
                    )
                )
            for r in rows:
                hits.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "node_type": "Document",
                        "score": float(r["score"]),
                        "subtitle": f"Document · {r['split']}" + (f" ({r['year']})" if r["year"] else ""),
                        "properties": {"kind": "Document", "split": r["split"], "year": r["year"]},
                    }
                )

        if node_type in (None, "", "Entity"):
            rows = list(
                tx.run(
                    """
                    MATCH (e:Entity)
                    WHERE toLower(e.text) CONTAINS toLower($raw)
                    RETURN e.entity_id AS id, e.text AS label, e.graph_type AS gtype,
                           e.graph_display_type AS dtype, e.doc_id AS doc_id, coalesce(e.score, 1.0) AS score
                    ORDER BY score DESC
                    LIMIT $limit
                    """,
                    raw=cleaned,
                    limit=int(limit),
                )
            )
            for r in rows:
                hits.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "node_type": r["gtype"] or "Entity",
                        "score": float(r["score"]),
                        "subtitle": f"Mention · {r['dtype'] or r['gtype']}",
                        "properties": {"kind": "Entity", "doc_id": r["doc_id"], "graph_type": r["gtype"]},
                    }
                )

        if node_type in (None, "", "Person"):
            rows = list(
                tx.run(
                    """
                    MATCH (p:Person)
                    WHERE toLower(p.name) CONTAINS toLower($raw)
                    RETURN p.person_id AS id, p.name AS label, p.openalex_id AS openalex_id
                    LIMIT $limit
                    """,
                    raw=cleaned,
                    limit=int(limit),
                )
            )
            for r in rows:
                hits.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "node_type": "Person",
                        "score": 1.0,
                        "subtitle": "Auteur",
                        "properties": {"kind": "Person", "openalex_id": r["openalex_id"]},
                    }
                )

        hits.sort(key=lambda item: (-item["score"], item["label"]))
        return {"query": query, "hits": hits[: int(limit)]}

    return client.execute_read(_query)


def get_neighbors(
    client: GraphClient,
    node_id: str,
    *,
    min_score: float = 0.5,
    entity_types: Sequence[str] | None = None,
    relation_labels: Sequence[str] | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Explore le voisinage d'un nœud (Document, Concept, Entity, Person, Organization) pour Cytoscape."""

    type_filter = set(entity_types) if entity_types else None
    rel_filter = set(relation_labels) if relation_labels else None

    def _query(tx: Any) -> dict[str, Any]:
        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[str, dict[str, Any]] = {}

        # 1) Si node_id est un Document
        doc_row = tx.run("MATCH (d:Document {doc_id: $id}) RETURN d", id=node_id).single()
        if doc_row:
            d = dict(doc_row["d"])
            nodes[node_id] = _node_record(
                node_id,
                d.get("title") or d.get("source_doc_id") or node_id,
                "Document",
                split=d.get("split"),
                year=d.get("year"),
                status=d.get("status"),
                doi=d.get("doi"),
            )
            for row in tx.run(
                """
                MATCH (p:Person)-[r:AUTHORED]->(d:Document {doc_id: $id})
                RETURN p, r LIMIT 30
                """,
                id=node_id,
            ):
                p = dict(row["p"])
                pid = p["person_id"]
                nodes[pid] = _node_record(pid, p["name"], "Person", openalex_id=p.get("openalex_id"))
                edges[f"authored:{pid}:{node_id}"] = _edge_record(
                    f"authored:{pid}:{node_id}", pid, node_id, "AUTHORED"
                )
            for row in tx.run(
                """
                MATCH (d:Document {doc_id: $id})-[r:CITES]->(c:Document)
                RETURN c LIMIT 25
                """,
                id=node_id,
            ):
                c = dict(row["c"])
                cid = c["doc_id"]
                nodes[cid] = _node_record(
                    cid,
                    c.get("title") or c.get("openalex_id") or cid,
                    "Document",
                    status=c.get("status"),
                    year=c.get("year"),
                )
                edges[f"cites:{node_id}:{cid}"] = _edge_record(
                    f"cites:{node_id}:{cid}", node_id, cid, "CITES"
                )
            for row in tx.run(
                """
                MATCH (h:Entity {doc_id: $id})-[r]->(t:Entity {doc_id: $id})
                WHERE coalesce(r.score, 1.0) >= $min_score
                RETURN h, r, t, type(r) AS rel_type
                ORDER BY coalesce(r.score, 1.0) DESC
                LIMIT $limit
                """,
                id=node_id,
                min_score=float(min_score),
                limit=int(limit),
            ):
                _append_entity_relation(nodes, edges, row, type_filter=type_filter, rel_filter=rel_filter)
                h = dict(row["h"])
                if h["entity_id"] in nodes:
                    edges.setdefault(
                        f"in_doc:{node_id}:{h['entity_id']}",
                        _edge_record(f"in_doc:{node_id}:{h['entity_id']}", node_id, h["entity_id"], "CONTAINS_ENTITY"),
                    )
            return {"center_id": node_id, "nodes": list(nodes.values()), "edges": list(edges.values())}

        # 2) Si node_id est un Concept (canonical_id)
        concept_row = tx.run("MATCH (c:Concept {canonical_id: $id}) RETURN c", id=node_id).single()
        if concept_row:
            c = dict(concept_row["c"])
            nodes[node_id] = _node_record(
                node_id,
                c["name"],
                c.get("graph_type") or "Concept",
                display_type=c.get("graph_display_type"),
                canonical_id=node_id,
            )
            for row in tx.run(
                """
                MATCH (e:Entity)-[:INSTANCE_OF]->(c:Concept {canonical_id: $id})
                OPTIONAL MATCH (e)-[r]->(other:Entity)
                WHERE r IS NULL OR coalesce(r.score, 1.0) >= $min_score
                OPTIONAL MATCH (d:Document {doc_id: e.doc_id})
                RETURN e, r, other, type(r) AS rel_type, d
                LIMIT $limit
                """,
                id=node_id,
                min_score=float(min_score),
                limit=int(limit),
            ):
                e = dict(row["e"])
                eid = e["entity_id"]
                nodes.setdefault(
                    eid,
                    _node_record(
                        eid,
                        e["text"],
                        e.get("graph_type") or "Entity",
                        display_type=e.get("graph_display_type"),
                        doc_id=e.get("doc_id"),
                        score=e.get("score"),
                    ),
                )
                edges[f"inst:{eid}:{node_id}"] = _edge_record(
                    f"inst:{eid}:{node_id}", eid, node_id, "INSTANCE_OF"
                )
                if row["d"]:
                    d = dict(row["d"])
                    did = d["doc_id"]
                    nodes.setdefault(
                        did,
                        _node_record(did, d.get("title") or d.get("source_doc_id") or did, "Document", split=d.get("split")),
                    )
                    edges[f"doc:{did}:{eid}"] = _edge_record(f"doc:{did}:{eid}", did, eid, "HAS_MENTION")
                if row["r"] and row["other"]:
                    other = dict(row["other"])
                    r = dict(row["r"])
                    rel_type = row["rel_type"]
                    if rel_filter and rel_type not in rel_filter:
                        continue
                    nodes.setdefault(
                        other["entity_id"],
                        _node_record(
                            other["entity_id"],
                            other["text"],
                            other.get("graph_type") or "Entity",
                            display_type=other.get("graph_display_type"),
                            doc_id=other.get("doc_id"),
                            score=other.get("score"),
                        ),
                    )
                    edges[r["relation_id"]] = _edge_record(
                        r["relation_id"],
                        eid,
                        other["entity_id"],
                        rel_type,
                        relation_id=r["relation_id"],
                        score=r.get("score"),
                        page=r.get("page"),
                        evidence_sentence=r.get("evidence_sentence"),
                    )
            return {"center_id": node_id, "nodes": list(nodes.values()), "edges": list(edges.values())}

        # 3) Si node_id est une Entity
        entity_row = tx.run("MATCH (e:Entity {entity_id: $id}) RETURN e", id=node_id).single()
        if entity_row:
            e = dict(entity_row["e"])
            nodes[node_id] = _node_record(
                node_id,
                e["text"],
                e.get("graph_type") or "Entity",
                display_type=e.get("graph_display_type"),
                doc_id=e.get("doc_id"),
                canonical_id=e.get("canonical_id"),
                score=e.get("score"),
            )
            for row in tx.run(
                """
                MATCH (e:Entity {entity_id: $id})-[r]-(other:Entity)
                WHERE coalesce(r.score, 1.0) >= $min_score
                RETURN startNode(r) AS h, r, endNode(r) AS t, type(r) AS rel_type
                LIMIT $limit
                """,
                id=node_id,
                min_score=float(min_score),
                limit=int(limit),
            ):
                _append_entity_relation(nodes, edges, row, type_filter=type_filter, rel_filter=rel_filter)
            for row in tx.run(
                """
                MATCH (e:Entity {entity_id: $id})-[:INSTANCE_OF]->(c:Concept)
                RETURN c
                """,
                id=node_id,
            ):
                c = dict(row["c"])
                cid = c["canonical_id"]
                nodes[cid] = _node_record(cid, c["name"], "Concept", display_type=c.get("graph_display_type"))
                edges[f"inst:{node_id}:{cid}"] = _edge_record(f"inst:{node_id}:{cid}", node_id, cid, "INSTANCE_OF")
            return {"center_id": node_id, "nodes": list(nodes.values()), "edges": list(edges.values())}

        # 4) Si node_id est une Person ou Organization
        person_row = tx.run("MATCH (p:Person {person_id: $id}) RETURN p", id=node_id).single()
        if person_row:
            p = dict(person_row["p"])
            nodes[node_id] = _node_record(node_id, p["name"], "Person", openalex_id=p.get("openalex_id"))
            for row in tx.run(
                "MATCH (:Person {person_id: $id})-[:AUTHORED]->(d:Document) RETURN d LIMIT $limit",
                id=node_id,
                limit=int(limit),
            ):
                d = dict(row["d"])
                did = d["doc_id"]
                nodes[did] = _node_record(did, d.get("title") or d.get("source_doc_id") or did, "Document", year=d.get("year"))
                edges[f"authored:{node_id}:{did}"] = _edge_record(f"authored:{node_id}:{did}", node_id, did, "AUTHORED")
            for row in tx.run(
                "MATCH (:Person {person_id: $id})-[:AFFILIATED_WITH]->(o:Organization) RETURN o LIMIT $limit",
                id=node_id,
                limit=int(limit),
            ):
                o = dict(row["o"])
                oid = o["organization_id"]
                nodes[oid] = _node_record(oid, o["name"], "Organization")
                edges[f"affil:{node_id}:{oid}"] = _edge_record(f"affil:{node_id}:{oid}", node_id, oid, "AFFILIATED_WITH")
            return {"center_id": node_id, "nodes": list(nodes.values()), "edges": list(edges.values())}

        return {"center_id": node_id, "nodes": [], "edges": []}

    return client.execute_read(_query)


def _append_entity_relation(
    nodes: dict[str, dict[str, Any]],
    edges: dict[str, dict[str, Any]],
    row: Any,
    *,
    type_filter: set[str] | None,
    rel_filter: set[str] | None,
) -> None:
    h = dict(row["h"])
    t = dict(row["t"])
    r = dict(row["r"])
    rel_type = row["rel_type"]
    if rel_filter and rel_type not in rel_filter:
        return
    if type_filter and (h.get("graph_type") not in type_filter or t.get("graph_type") not in type_filter):
        return
    nodes.setdefault(
        h["entity_id"],
        _node_record(
            h["entity_id"],
            h["text"],
            h.get("graph_type") or "Entity",
            display_type=h.get("graph_display_type"),
            canonical_id=h.get("canonical_id"),
            doc_id=h.get("doc_id"),
            score=h.get("score"),
            is_gold=h.get("is_gold"),
        ),
    )
    nodes.setdefault(
        t["entity_id"],
        _node_record(
            t["entity_id"],
            t["text"],
            t.get("graph_type") or "Entity",
            display_type=t.get("graph_display_type"),
            canonical_id=t.get("canonical_id"),
            doc_id=t.get("doc_id"),
            score=t.get("score"),
            is_gold=t.get("is_gold"),
        ),
    )
    rel_id = r["relation_id"]
    edges.setdefault(
        rel_id,
        _edge_record(
            rel_id,
            h["entity_id"],
            t["entity_id"],
            rel_type,
            relation_id=rel_id,
            score=r.get("score"),
            page=r.get("page"),
            doc_id=r.get("doc_id"),
            evidence_sentence=r.get("evidence_sentence"),
            model_name=r.get("model_name"),
            is_gold=r.get("is_gold"),
            symmetric=r.get("symmetric"),
        ),
    )


def get_relation_evidence(client: GraphClient, relation_id: str) -> dict[str, Any] | None:
    """Retourne la preuve textuelle et la provenance complète d'une relation."""

    def _query(tx: Any) -> dict[str, Any] | None:
        row = tx.run(
            """
            MATCH (h:Entity)-[r {relation_id: $relation_id}]->(t:Entity)
            OPTIONAL MATCH (d:Document {doc_id: r.doc_id})
            OPTIONAL MATCH (s:Sentence {sentence_key: r.doc_id + '/' + r.sentence_id})
            RETURN h, r, t, type(r) AS rel_type, d.title AS doc_title, s.section AS section
            LIMIT 1
            """,
            relation_id=relation_id,
        ).single()
        if not row:
            return None
        h = dict(row["h"])
        t = dict(row["t"])
        r = dict(row["r"])
        return {
            "relation_id": r["relation_id"],
            "graph_label": row["rel_type"],
            "original_label": r.get("original_label") or row["rel_type"],
            "symmetric": bool(r.get("symmetric", False)),
            "score": r.get("score"),
            "model_name": r.get("model_name") or "unknown",
            "model_version": r.get("model_version") or "unknown",
            "is_gold": bool(r.get("is_gold", False)),
            "evidence_sentence": r.get("evidence_sentence") or "",
            "page": r.get("page"),
            "section": row["section"],
            "doc_id": r.get("doc_id") or h.get("doc_id"),
            "source_doc_id": r.get("source_doc_id") or h.get("source_doc_id") or "",
            "doc_title": row["doc_title"],
            "head": {
                "entity_id": h["entity_id"],
                "text": h["text"],
                "graph_type": h.get("graph_type"),
                "graph_display_type": h.get("graph_display_type"),
                "canonical_id": h.get("canonical_id"),
            },
            "tail": {
                "entity_id": t["entity_id"],
                "text": t["text"],
                "graph_type": t.get("graph_type"),
                "graph_display_type": t.get("graph_display_type"),
                "canonical_id": t.get("canonical_id"),
            },
        }

    return client.execute_read(_query)
