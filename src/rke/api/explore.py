"""Concept-level read queries for the web explorer.

The raw graph stores one ``Entity`` node per mention (one per sentence), so the
same idea appears many times. The explorer works one level up: every mention is
grouped under its ``Concept`` and relations between mentions are aggregated into
relations between concepts (with a count, the papers that state them and the
model's best confidence). Symmetric relations (CONJUNCTION, COMPARE) are merged
into a single undirected edge.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable, Sequence

from rke.graph.client import GraphClient

SCIENTIFIC_RELATIONS = (
    "USED_FOR",
    "FEATURE_OF",
    "HYPONYM_OF",
    "PART_OF",
    "EVALUATE_FOR",
    "COMPARE",
    "CONJUNCTION",
)
SYMMETRIC_RELATIONS = {"COMPARE", "CONJUNCTION"}
# Used to rank relations in the starting view: informative relations before "compared with"/"and".
RELATION_PRIORITY = {
    "USED_FOR": 3, "EVALUATE_FOR": 3, "PART_OF": 2, "HYPONYM_OF": 2, "FEATURE_OF": 2,
    "COMPARE": 1, "CONJUNCTION": 0,
}

SCOPES: dict[str, tuple[str, ...] | None] = {
    "uploaded": ("inference",),
    "benchmark": ("train", "dev", "test"),
    "all": ("inference", "train", "dev", "test"),
}

# Concepts too generic to be informative as graph nodes ("method", "model", "-", ...).
GENERIC_CONCEPTS = {
    "-", "approach", "approaches", "algorithm", "algorithms", "framework", "frameworks",
    "it", "its", "they", "them", "this", "that", "these", "those", "which", "one", "ones",
    "method", "methods", "model", "models", "system", "systems", "technique", "techniques",
    "task", "tasks", "problem", "problems", "work", "paper", "papers", "result", "results",
    "data", "dataset", "datasets", "tool", "tools", "component", "components", "process",
    "procedure", "module", "modules", "scheme", "strategy", "strategies", "solution",
    "application", "applications", "experiment", "experiments", "study", "analysis",
    "performance", "evaluation", "information", "features", "feature", "set", "sets",
    "domain", "domains", "baseline", "baselines", "architecture", "architectures",
}


def clean_label(text: str | None) -> str:
    """Undo tokenizer spacing in entity text: "SCIB - ERT" -> "SCIB-ERT", "( a )" -> "(a)"."""

    if not text:
        return ""
    out = re.sub(r"\s*-\s*", "-", text.strip())
    out = re.sub(r"\(\s+", "(", out)
    out = re.sub(r"\s+\)", ")", out)
    out = re.sub(r"\s+([,.;:%])", r"\1", out)
    out = re.sub(r"\s*/\s*", "/", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip("- ")


def splits_for_scope(scope: str | None) -> list[str]:
    return list(SCOPES.get(scope or "all") or SCOPES["all"])


def _is_informative(name: str | None) -> bool:
    if not name:
        return False
    text = name.strip()
    if len(text) < 2 or not any(ch.isalpha() for ch in text):
        return False
    return text.lower() not in GENERIC_CONCEPTS


def _relation_labels(labels: Iterable[str] | None, include_conjunction: bool) -> list[str]:
    chosen = [label for label in (labels or SCIENTIFIC_RELATIONS) if label in SCIENTIFIC_RELATIONS]
    if not include_conjunction:
        chosen = [label for label in chosen if label != "CONJUNCTION"]
    return chosen or list(SCIENTIFIC_RELATIONS)


def _paper_title(d: dict[str, Any]) -> str:
    title = (d.get("title") or "").strip()
    if title:
        return title
    source = (d.get("source_doc_id") or d.get("doc_id") or "").strip()
    return source


def _concept_node(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": "concept",
        "label": clean_label(row["name"]),
        "concept_type": row.get("type") or "OtherTerm",
        "papers": int(row.get("papers") or 0),
        "mentions": int(row.get("mentions") or 0),
    }


def _paper_node(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": d["doc_id"],
        "kind": "paper",
        "label": _paper_title(d),
        "year": d.get("year"),
        "split": d.get("split"),
        "has_title": bool((d.get("title") or "").strip()),
    }


def _aggregate_edges(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge relation rows (one per concept pair and label) into explorer edges.

    Symmetric labels are stored in both directions by the model; they are merged
    into one edge with a canonical (sorted) direction.
    """

    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    papers_by_edge: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    sentences_by_edge: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        label = row["label"]
        source, target = row["source"], row["target"]
        if source == target:
            continue
        symmetric = label in SYMMETRIC_RELATIONS
        if symmetric and source > target:
            source, target = target, source
        key = (source, target, label)
        edge = merged.get(key)
        if edge is None:
            edge = {
                "id": f"{label}|{source}|{target}",
                "kind": "relation",
                "source": source,
                "target": target,
                "relation": label,
                "symmetric": symmetric,
                "count": 0,
                "best_score": None,
                "mean_score_sum": 0.0,
                "gold": False,
            }
            merged[key] = edge
        count = int(row.get("count") or 0)
        edge["count"] += count
        best = row.get("best_score")
        if best is not None:
            edge["best_score"] = best if edge["best_score"] is None else max(edge["best_score"], best)
        edge["mean_score_sum"] += float(row.get("mean_score") or 1.0) * count
        edge["gold"] = edge["gold"] or bool(row.get("gold"))
        papers_by_edge[key].update(row.get("papers") or [])
        sentences_by_edge[key].update(row.get("sentences") or [])

    edges: list[dict[str, Any]] = []
    for key, edge in merged.items():
        papers = papers_by_edge[key]
        edge["paper_ids"] = sorted(papers)
        edge["papers"] = len(papers)
        edge["mean_score"] = round(edge.pop("mean_score_sum") / max(edge["count"], 1), 4)
        # "count" = sentences stating the relation (a symmetric pair predicted both ways counts once).
        if sentences_by_edge[key]:
            edge["count"] = len(sentences_by_edge[key])
        if edge["best_score"] is not None:
            edge["best_score"] = round(float(edge["best_score"]), 4)
        edges.append(edge)
    edges.sort(key=lambda e: (-e["papers"], -e["count"], e["id"]))
    return edges


_CONCEPT_RELATION_QUERY = """
MATCH (c1:Concept)<-[:INSTANCE_OF]-(h:Entity)-[r]->(t:Entity)-[:INSTANCE_OF]->(c2:Concept)
WHERE type(r) IN $labels
  AND h.split IN $splits
  AND coalesce(r.score, 1.0) >= $min_score
  {extra}
RETURN c1.canonical_id AS source, c2.canonical_id AS target, type(r) AS label,
       count(r) AS count, collect(DISTINCT r.doc_id) AS papers,
       collect(DISTINCT r.doc_id + '/' + r.sentence_id) AS sentences,
       max(r.score) AS best_score, avg(coalesce(r.score, 1.0)) AS mean_score,
       max(CASE WHEN r.is_gold THEN 1 ELSE 0 END) = 1 AS gold
"""


def get_explore_overview(
    client: GraphClient,
    *,
    scope: str = "uploaded",
    max_concepts: int = 45,
    min_score: float = 0.5,
    relations: Sequence[str] | None = None,
    include_conjunction: bool = False,
    concept_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Starting view: the most connected concepts of a scope and how they relate."""

    splits = splits_for_scope(scope)
    labels = _relation_labels(relations, include_conjunction)
    types = list(concept_types) if concept_types else None

    def _query(tx: Any) -> dict[str, Any]:
        type_filter = "AND c1.graph_type IN $types AND c2.graph_type IN $types" if types else ""
        edge_rows = [
            dict(row)
            for row in tx.run(
                _CONCEPT_RELATION_QUERY.format(extra=f"AND c1 <> c2 {type_filter}")
                + ", c1.name AS source_name, c2.name AS target_name, c1.graph_type AS source_type, c2.graph_type AS target_type",
                labels=labels,
                splits=splits,
                min_score=float(min_score),
                types=types,
            )
        ]
        info: dict[str, dict[str, Any]] = {}
        kept_rows = []
        for row in edge_rows:
            if not (_is_informative(row["source_name"]) and _is_informative(row["target_name"])):
                continue
            info[row["source"]] = {"id": row["source"], "name": row["source_name"], "type": row["source_type"]}
            info[row["target"]] = {"id": row["target"], "name": row["target_name"], "type": row["target_type"]}
            kept_rows.append(row)
        all_edges = _aggregate_edges(kept_rows)
        # Strongest relations first: stated by more papers, more often, with more confidence.
        all_edges.sort(
            key=lambda e: (
                -e["papers"],
                -RELATION_PRIORITY.get(e["relation"], 0),
                -e["count"],
                -(e["best_score"] or 1.0),
                e["id"],
            )
        )
        # Interleave papers so one paper with many relations (e.g. a long benchmark table,
        # or the same PDF uploaded twice) does not fill the whole starting view. Each group
        # of papers stating a relation is a queue; queues take turns, the queue of
        # relations shared by more papers going first in each round.
        queues_by_group: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for e in all_edges:
            queues_by_group[tuple(e["paper_ids"])].append(e)
        papers_with_relations = {pid for e in all_edges for pid in e["paper_ids"]}
        if len(papers_with_relations) <= 15:
            queues = [queues_by_group[k] for k in sorted(queues_by_group, key=lambda k: (-len(k), k))]
            window = 15
        else:
            # Large collections (benchmark abstracts): build star clusters around hub
            # concepts (linked to many other concepts across many papers), each hub with
            # its strongest relations. Hubs take turns like papers do above.
            weight: dict[str, float] = defaultdict(float)
            for e in all_edges:
                w = e["papers"] + 0.25 * e["count"]
                weight[e["source"]] += w
                weight[e["target"]] += w
            hubs = sorted(weight, key=lambda n: -weight[n])[: max(4, int(max_concepts) // 6)]
            hub_queues: dict[str, list[dict[str, Any]]] = {h: [] for h in hubs}
            for e in all_edges:  # already strongest-first
                for h in (e["source"], e["target"]):
                    if h in hub_queues and len(hub_queues[h]) < 12:
                        hub_queues[h].append(e)
                        break
            queues = [hub_queues[h] for h in hubs]
            window = 12
        chosen_ids: list[str] = []
        chosen_set: set[str] = set()
        edges: list[dict[str, Any]] = []
        budget = int(max_concepts)

        def _take(edge: dict[str, Any]) -> bool:
            new_nodes = [n for n in (edge["source"], edge["target"]) if n not in chosen_set]
            if len(chosen_set) + len(new_nodes) > budget:
                return False
            for n in new_nodes:
                chosen_set.add(n)
                chosen_ids.append(n)
            edges.append(edge)
            return True

        # Round robin over paper groups. Within a group's turn, prefer one of its strongest
        # relations that attaches to a concept already shown, so each paper forms a cluster
        # instead of scattered pairs.
        while any(queues) and len(chosen_set) < budget:
            progressed = False
            for q in queues:
                if not q:
                    continue
                pick = next(
                    (i for i, e in enumerate(q[:window]) if e["source"] in chosen_set or e["target"] in chosen_set),
                    0,
                )
                edge = q.pop(pick)
                progressed = _take(edge) or progressed
            if not progressed and len(chosen_set) >= budget - 1:
                break
        # Then every remaining relation between concepts already shown (no new nodes).
        taken = {e["id"] for e in edges}
        for q in queues:
            for e in q:
                if e["id"] not in taken and e["source"] in chosen_set and e["target"] in chosen_set:
                    edges.append(e)
                    taken.add(e["id"])
        ids = chosen_ids
        chosen = [info[i] for i in ids]
        if not ids:
            return {"scope": scope, "nodes": [], "edges": [], "papers_in_scope": 0, "relations_total": 0}

        mention_rows = tx.run(
            """
            MATCH (e:Entity)-[:INSTANCE_OF]->(c:Concept)
            WHERE c.canonical_id IN $ids AND e.split IN $splits
            RETURN c.canonical_id AS id, count(e) AS mentions, count(DISTINCT e.doc_id) AS papers,
                   collect(DISTINCT e.doc_id)[..50] AS docs
            """,
            ids=ids,
            splits=splits,
        )
        mentions = {row["id"]: dict(row) for row in mention_rows}
        nodes = []
        for row in chosen:
            counts = mentions.get(row["id"], {})
            nodes.append(
                _concept_node({**row, "mentions": counts.get("mentions", 0), "papers": counts.get("papers", 0)})
            )

        relations_total = len(all_edges)
        papers_total = tx.run(
            "MATCH (d:Document) WHERE d.split IN $splits RETURN count(d) AS n", splits=splits
        ).single()["n"]

        # With a handful of papers (the user's uploads), show them as nodes too.
        if papers_total <= 15:
            doc_rows = tx.run(
                """
                MATCH (d:Document) WHERE d.split IN $splits
                RETURN d.doc_id AS doc_id, d.title AS title, d.source_doc_id AS source_doc_id,
                       d.year AS year, d.split AS split
                """,
                splits=splits,
            )
            docs = {row["doc_id"]: dict(row) for row in doc_rows}
            for doc_id, doc in docs.items():
                nodes.append(_paper_node(doc))
            for concept_id, info in mentions.items():
                for doc_id in info.get("docs") or []:
                    if doc_id in docs:
                        edges.append(
                            {
                                "id": f"MENTIONS|{doc_id}|{concept_id}",
                                "kind": "mention",
                                "source": doc_id,
                                "target": concept_id,
                            }
                        )
        return {
            "scope": scope,
            "nodes": nodes,
            "edges": edges,
            "papers_in_scope": int(papers_total),
            "relations_total": relations_total,
        }

    return client.execute_read(_query)


def get_concept_detail(
    client: GraphClient,
    concept_id: str,
    *,
    scope: str = "all",
    min_score: float = 0.5,
    relations: Sequence[str] | None = None,
    include_conjunction: bool = False,
    max_neighbors: int = 25,
) -> dict[str, Any] | None:
    """Everything the side panel needs about one concept, plus its neighbourhood graph."""

    splits = splits_for_scope(scope)
    labels = _relation_labels(relations, include_conjunction)

    def _query(tx: Any) -> dict[str, Any] | None:
        row = tx.run("MATCH (c:Concept {canonical_id: $id}) RETURN c", id=concept_id).single()
        if row is None:
            return None
        c = dict(row["c"])

        paper_rows = list(
            tx.run(
                """
                MATCH (e:Entity)-[:INSTANCE_OF]->(:Concept {canonical_id: $id})
                WHERE e.split IN $splits
                WITH e.doc_id AS doc_id, count(e) AS mentions
                MATCH (d:Document {doc_id: doc_id})
                RETURN d.doc_id AS doc_id, d.title AS title, d.source_doc_id AS source_doc_id,
                       d.year AS year, d.split AS split, mentions
                ORDER BY CASE WHEN d.split = 'inference' THEN 0 ELSE 1 END, mentions DESC
                """,
                id=concept_id,
                splits=splits,
            )
        )
        papers = [
            {
                "doc_id": r["doc_id"],
                "title": _paper_title(dict(r)),
                "has_title": bool((r["title"] or "").strip()),
                "year": r["year"],
                "split": r["split"],
                "mentions": int(r["mentions"]),
            }
            for r in paper_rows
        ]

        out_rows = tx.run(
            _CONCEPT_RELATION_QUERY.format(extra="AND c1.canonical_id = $id AND c2 <> c1"),
            labels=labels, splits=splits, min_score=float(min_score), id=concept_id,
        )
        in_rows = tx.run(
            _CONCEPT_RELATION_QUERY.format(extra="AND c2.canonical_id = $id AND c2 <> c1"),
            labels=labels, splits=splits, min_score=float(min_score), id=concept_id,
        )
        edges = _aggregate_edges([dict(r) for r in out_rows] + [dict(r) for r in in_rows])
        edges = edges[: int(max_neighbors) * 2]
        neighbor_ids = sorted({e["source"] for e in edges} | {e["target"] for e in edges} - {concept_id})

        neighbor_rows = tx.run(
            """
            MATCH (c:Concept) WHERE c.canonical_id IN $ids
            OPTIONAL MATCH (e:Entity)-[:INSTANCE_OF]->(c) WHERE e.split IN $splits
            RETURN c.canonical_id AS id, c.name AS name, c.graph_type AS type,
                   count(e) AS mentions, count(DISTINCT e.doc_id) AS papers
            """,
            ids=neighbor_ids, splits=splits,
        )
        neighbors = {r["id"]: _concept_node(dict(r)) for r in neighbor_rows}

        names = {concept_id: c["name"], **{nid: n["label"] for nid, n in neighbors.items()}}
        types = {concept_id: c.get("graph_type"), **{nid: n["concept_type"] for nid, n in neighbors.items()}}
        relation_list = []
        for edge in edges:
            relation_list.append(
                {
                    **edge,
                    "source_label": clean_label(names.get(edge["source"], "")),
                    "target_label": clean_label(names.get(edge["target"], "")),
                    "source_type": types.get(edge["source"]),
                    "target_type": types.get(edge["target"]),
                }
            )

        example_rows = tx.run(
            """
            MATCH (e:Entity)-[:INSTANCE_OF]->(:Concept {canonical_id: $id})
            WHERE e.split IN $splits
            MATCH (s:Sentence {sentence_key: e.doc_id + '/' + e.sentence_id})
            OPTIONAL MATCH (d:Document {doc_id: e.doc_id})
            WITH DISTINCT s.text AS text, e.text AS mention, d.doc_id AS doc_id,
                   d.title AS title, d.source_doc_id AS source_doc_id, d.split AS split
            RETURN text, mention, doc_id, title, source_doc_id
            ORDER BY CASE WHEN split = 'inference' THEN 0 ELSE 1 END
            LIMIT 6
            """,
            id=concept_id, splits=splits,
        )
        examples = [
            {"text": r["text"], "mention": clean_label(r["mention"]), "doc_id": r["doc_id"], "paper": _paper_title(dict(r))}
            for r in example_rows
        ]

        center = _concept_node(
            {
                "id": concept_id,
                "name": c["name"],
                "type": c.get("graph_type"),
                "papers": len(papers),
                "mentions": sum(p["mentions"] for p in papers),
            }
        )
        graph_nodes = [center, *neighbors.values()]
        graph_edges = [e for e in edges]
        for paper in papers[:8]:
            graph_nodes.append(
                {"id": paper["doc_id"], "kind": "paper", "label": paper["title"], "year": paper["year"],
                 "split": paper["split"], "has_title": paper["has_title"]}
            )
            graph_edges.append(
                {"id": f"MENTIONS|{paper['doc_id']}|{concept_id}", "kind": "mention",
                 "source": paper["doc_id"], "target": concept_id}
            )
        return {
            "concept": center,
            "papers": papers,
            "relations": relation_list,
            "examples": examples,
            "graph": {"center_id": concept_id, "nodes": graph_nodes, "edges": graph_edges},
        }

    return client.execute_read(_query)


def get_relation_instances(
    client: GraphClient,
    *,
    source: str,
    target: str,
    relation: str,
    scope: str = "all",
    min_score: float = 0.0,
    paper_ids: Sequence[str] | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Every sentence behind one concept-level edge (both directions for symmetric labels)."""

    if relation not in SCIENTIFIC_RELATIONS:
        return {"relation": relation, "instances": []}
    splits = splits_for_scope(scope)
    symmetric = relation in SYMMETRIC_RELATIONS
    pair_filter = (
        "((c1.canonical_id = $source AND c2.canonical_id = $target) OR "
        "(c1.canonical_id = $target AND c2.canonical_id = $source))"
        if symmetric
        else "(c1.canonical_id = $source AND c2.canonical_id = $target)"
    )
    paper_filter = "AND r.doc_id IN $paper_ids" if paper_ids else ""

    def _query(tx: Any) -> dict[str, Any]:
        rows = tx.run(
            f"""
            MATCH (c1:Concept)<-[:INSTANCE_OF]-(h:Entity)-[r]->(t:Entity)-[:INSTANCE_OF]->(c2:Concept)
            WHERE type(r) = $relation AND {pair_filter}
              AND h.split IN $splits AND coalesce(r.score, 1.0) >= $min_score {paper_filter}
            OPTIONAL MATCH (d:Document {{doc_id: r.doc_id}})
            OPTIONAL MATCH (s:Sentence {{sentence_key: r.doc_id + '/' + r.sentence_id}})
            RETURN r.relation_id AS relation_id, h.text AS head, t.text AS tail,
                   coalesce(r.evidence_sentence, s.text) AS sentence, r.score AS score, r.page AS page,
                   r.is_gold AS gold, r.model_name AS model_name,
                   r.model_version AS model_version, r.sentence_id AS sentence_id,
                   d.doc_id AS doc_id, d.title AS title, d.source_doc_id AS source_doc_id, d.split AS split
            ORDER BY coalesce(r.score, 1.0) DESC
            LIMIT $limit
            """,
            relation=relation, source=source, target=target, splits=splits,
            min_score=float(min_score), paper_ids=list(paper_ids or []), limit=int(limit) * 2,
        )
        seen: set[tuple[str, str]] = set()
        instances = []
        for r in rows:
            # A symmetric pair is predicted in both directions from the same sentence: keep one.
            key = (r["doc_id"], r["sentence_id"]) if symmetric else (r["relation_id"], "")
            if key in seen:
                continue
            seen.add(key)
            instances.append(
                {
                    "relation_id": r["relation_id"],
                    "head": r["head"],
                    "tail": r["tail"],
                    "head_label": clean_label(r["head"]),
                    "tail_label": clean_label(r["tail"]),
                    "sentence": r["sentence"],
                    "score": r["score"],
                    "page": r["page"],
                    "gold": bool(r["gold"]),
                    "model_version": r["model_version"],
                    "doc_id": r["doc_id"],
                    "paper": _paper_title(dict(r)) if r["doc_id"] else None,
                    "split": r["split"],
                }
            )
            if len(instances) >= limit:
                break
        names = {
            row["id"]: {"name": row["name"], "type": row["type"]}
            for row in tx.run(
                "MATCH (c:Concept) WHERE c.canonical_id IN [$source, $target] "
                "RETURN c.canonical_id AS id, c.name AS name, c.graph_type AS type",
                source=source, target=target,
            )
        }
        return {
            "relation": relation,
            "symmetric": symmetric,
            "source": {"id": source, **_cleaned(names.get(source, {"name": "", "type": None}))},
            "target": {"id": target, **_cleaned(names.get(target, {"name": "", "type": None}))},
            "instances": instances,
        }

    return client.execute_read(_query)


def _cleaned(item: dict[str, Any]) -> dict[str, Any]:
    return {**item, "name": clean_label(item.get("name"))}


def get_paper_graph(
    client: GraphClient,
    doc_id: str,
    *,
    min_score: float = 0.5,
    relations: Sequence[str] | None = None,
    include_conjunction: bool = False,
    max_concepts: int = 35,
) -> dict[str, Any] | None:
    """One paper and the concepts it talks about, with the relations it states between them."""

    labels = _relation_labels(relations, include_conjunction)

    def _query(tx: Any) -> dict[str, Any] | None:
        row = tx.run("MATCH (d:Document {doc_id: $id}) RETURN d", id=doc_id).single()
        if row is None:
            return None
        d = dict(row["d"])
        edge_rows = list(
            tx.run(
                _CONCEPT_RELATION_QUERY.format(extra="AND r.doc_id = $doc_id AND c1 <> c2"),
                labels=labels, splits=splits_for_scope("all"), min_score=float(min_score), doc_id=doc_id,
            )
        )
        edges = _aggregate_edges(dict(r) for r in edge_rows)
        degree: dict[str, int] = defaultdict(int)
        for edge in edges:
            degree[edge["source"]] += edge["count"]
            degree[edge["target"]] += edge["count"]

        concept_rows = tx.run(
            """
            MATCH (e:Entity {doc_id: $doc_id})-[:INSTANCE_OF]->(c:Concept)
            RETURN c.canonical_id AS id, c.name AS name, c.graph_type AS type, count(e) AS mentions
            """,
            doc_id=doc_id,
        )
        concepts = [dict(r) for r in concept_rows if _is_informative(r["name"])]
        concepts.sort(key=lambda r: (-(degree.get(r["id"], 0) * 2 + r["mentions"]), r["name"]))
        chosen = {r["id"]: r for r in concepts[: int(max_concepts)]}
        nodes = [_paper_node(d)]
        for r in chosen.values():
            nodes.append(_concept_node({**r, "papers": 1}))
        kept_edges = [e for e in edges if e["source"] in chosen and e["target"] in chosen]
        for concept_id in chosen:
            kept_edges.append(
                {"id": f"MENTIONS|{doc_id}|{concept_id}", "kind": "mention", "source": doc_id, "target": concept_id}
            )
        return {"center_id": doc_id, "nodes": nodes, "edges": kept_edges}

    return client.execute_read(_query)


def search_explorer(client: GraphClient, query: str, *, limit: int = 12) -> dict[str, Any]:
    """Search concepts, papers and authors by name; results are already display-ready."""

    from rke.api.graph_queries import _escape_lucene

    text = _escape_lucene(query)
    if not text:
        return {"query": query, "concepts": [], "papers": [], "authors": []}
    lucene = " AND ".join(f"{part}*" if len(part) > 2 else part for part in text.split())

    def _query(tx: Any) -> dict[str, Any]:
        concepts = []
        for r in tx.run(
            """
            CALL db.index.fulltext.queryNodes('concept_fulltext', $q) YIELD node, score
            WITH node, score LIMIT 60
            OPTIONAL MATCH (e:Entity)-[:INSTANCE_OF]->(node)
            WITH node, score, count(DISTINCT e.doc_id) AS papers
            WHERE papers > 0
            RETURN node.canonical_id AS id, node.name AS name, node.graph_type AS type, papers, score
            ORDER BY score DESC, papers DESC
            """,
            q=lucene,
        ):
            concepts.append({"id": r["id"], "label": clean_label(r["name"]), "concept_type": r["type"], "papers": r["papers"]})
        # Merge concepts that differ only by case/spacing: keep the most used one first.
        concepts = concepts[: int(limit)]

        papers = []
        for r in tx.run(
            """
            CALL db.index.fulltext.queryNodes('document_fulltext', $q) YIELD node, score
            WHERE coalesce(node.status, '') <> 'external'
            RETURN node.doc_id AS doc_id, node.title AS title, node.source_doc_id AS source_doc_id,
                   node.year AS year, node.split AS split
            ORDER BY score DESC LIMIT $limit
            """,
            q=lucene, limit=int(limit),
        ):
            papers.append({"doc_id": r["doc_id"], "title": _paper_title(dict(r)), "year": r["year"], "split": r["split"]})

        authors = []
        for r in tx.run(
            """
            MATCH (p:Person)-[:AUTHORED]->(d:Document)
            WHERE toLower(p.name) CONTAINS toLower($raw)
            RETURN p.person_id AS id, p.name AS name, collect(DISTINCT d.doc_id) AS docs
            LIMIT $limit
            """,
            raw=query.strip(), limit=int(limit),
        ):
            authors.append({"id": r["id"], "name": r["name"], "paper_ids": r["docs"]})
        return {"query": query, "concepts": concepts, "papers": papers, "authors": authors}

    return client.execute_read(_query)


def compare_papers(
    client: GraphClient,
    doc_ids: Sequence[str],
    *,
    min_score: float = 0.5,
    include_conjunction: bool = False,
    recommender: Any = None,
) -> dict[str, Any]:
    """What a set of papers have in common: concepts, statements, citations, authors."""

    ids = list(dict.fromkeys(doc_ids))
    labels = _relation_labels(None, include_conjunction)

    def _query(tx: Any) -> dict[str, Any]:
        papers = []
        for r in tx.run(
            """
            MATCH (d:Document) WHERE d.doc_id IN $ids
            OPTIONAL MATCH (p:Person)-[:AUTHORED]->(d)
            RETURN d.doc_id AS doc_id, d.title AS title, d.source_doc_id AS source_doc_id, d.year AS year,
                   d.split AS split, collect(DISTINCT p.name) AS authors
            """,
            ids=ids,
        ):
            papers.append(
                {"doc_id": r["doc_id"], "title": _paper_title(dict(r)), "year": r["year"], "split": r["split"],
                 "authors": [a for a in r["authors"] if a]}
            )
        order = {doc_id: i for i, doc_id in enumerate(ids)}
        papers.sort(key=lambda p: order.get(p["doc_id"], 0))
        found = [p["doc_id"] for p in papers]

        concept_rows = tx.run(
            """
            MATCH (e:Entity)-[:INSTANCE_OF]->(c:Concept) WHERE e.doc_id IN $ids
            WITH c, e.doc_id AS doc_id, count(e) AS mentions
            WITH c, collect({doc_id: doc_id, mentions: mentions}) AS per_doc
            WHERE size(per_doc) >= 2
            OPTIONAL MATCH (all:Entity)-[:INSTANCE_OF]->(c)
            RETURN c.canonical_id AS id, c.name AS name, c.graph_type AS type, per_doc,
                   count(DISTINCT all.doc_id) AS global_papers
            """,
            ids=found,
        )
        shared = []
        for r in concept_rows:
            if not _is_informative(r["name"]):
                continue
            per_doc = {item["doc_id"]: int(item["mentions"]) for item in r["per_doc"]}
            shared.append(
                {
                    "id": r["id"], "label": clean_label(r["name"]), "concept_type": r["type"],
                    "per_paper": per_doc, "papers": len(per_doc),
                    "global_papers": int(r["global_papers"]),
                }
            )
        # Rare concepts shared by the selection say more than ubiquitous ones ("accuracy").
        shared.sort(key=lambda c: (-c["papers"], c["global_papers"], -sum(c["per_paper"].values()), c["label"]))
        shared_ids = [c["id"] for c in shared]

        edge_rows = tx.run(
            _CONCEPT_RELATION_QUERY.format(
                extra="AND r.doc_id IN $ids AND c1 <> c2 AND (c1.canonical_id IN $shared OR c2.canonical_id IN $shared)"
            ),
            labels=labels, splits=splits_for_scope("all"), min_score=float(min_score), ids=found, shared=shared_ids,
        )
        edges = _aggregate_edges(dict(r) for r in edge_rows)
        concept_names = {c["id"]: c for c in shared}
        other_ids = sorted({e["source"] for e in edges} | {e["target"] for e in edges} - set(shared_ids))
        for r in tx.run(
            "MATCH (c:Concept) WHERE c.canonical_id IN $ids RETURN c.canonical_id AS id, c.name AS name, c.graph_type AS type",
            ids=other_ids,
        ):
            concept_names[r["id"]] = {"id": r["id"], "label": clean_label(r["name"]), "concept_type": r["type"]}
        statements = []
        for e in edges:
            src, tgt = concept_names.get(e["source"]), concept_names.get(e["target"])
            if not src or not tgt or not (_is_informative(src["label"]) and _is_informative(tgt["label"])):
                continue
            statements.append(
                {**e, "source_label": src["label"], "target_label": tgt["label"],
                 "source_type": src.get("concept_type"), "target_type": tgt.get("concept_type"),
                 "both_shared": e["source"] in set(shared_ids) and e["target"] in set(shared_ids)}
            )
        statements.sort(key=lambda s: (-s["papers"], not s["both_shared"], -s["count"]))

        citations = [
            {"from": r["src"], "to": r["dst"]}
            for r in tx.run(
                """
                MATCH (a:Document)-[:CITES]->(x:Document)
                WHERE a.doc_id IN $ids
                MATCH (b:Document) WHERE b.doc_id IN $ids AND b <> a
                  AND (x.doc_id = b.doc_id OR (x.openalex_id IS NOT NULL AND x.openalex_id = b.openalex_id)
                       OR (x.doi IS NOT NULL AND toLower(x.doi) = toLower(b.doi)))
                RETURN DISTINCT a.doc_id AS src, b.doc_id AS dst
                """,
                ids=found,
            )
        ]
        shared_refs = [
            {"title": r["title"], "year": r["year"], "cited_by": r["cited_by"]}
            for r in tx.run(
                """
                MATCH (a:Document)-[:CITES]->(x:Document) WHERE a.doc_id IN $ids
                WITH x, collect(DISTINCT a.doc_id) AS cited_by WHERE size(cited_by) >= 2
                RETURN x.title AS title, x.year AS year, cited_by
                ORDER BY size(cited_by) DESC, x.year DESC LIMIT 20
                """,
                ids=found,
            )
        ]
        shared_authors = [
            {"name": r["name"], "papers": r["docs"]}
            for r in tx.run(
                """
                MATCH (p:Person)-[:AUTHORED]->(d:Document) WHERE d.doc_id IN $ids
                WITH p, collect(DISTINCT d.doc_id) AS docs WHERE size(docs) >= 2
                RETURN p.name AS name, docs
                """,
                ids=found,
            )
        ]
        return {
            "papers": papers,
            "missing": [doc_id for doc_id in ids if doc_id not in set(found)],
            "shared_concepts": shared[:60],
            "statements": statements[:60],
            "citations": citations,
            "shared_references": shared_refs,
            "shared_authors": shared_authors,
        }

    result = client.execute_read(_query)
    result["similarity"] = _pairwise_similarity(recommender, [p["doc_id"] for p in result["papers"]])

    # Graph: papers + the most telling shared concepts + statements among them.
    top_shared = result["shared_concepts"][:25]
    keep = {c["id"] for c in top_shared}
    nodes = [
        {"id": p["doc_id"], "kind": "paper", "label": p["title"], "year": p["year"], "split": p["split"],
         "has_title": True}
        for p in result["papers"]
    ]
    nodes += [
        {"id": c["id"], "kind": "concept", "label": c["label"], "concept_type": c["concept_type"],
         "papers": c["papers"], "mentions": sum(c["per_paper"].values())}
        for c in top_shared
    ]
    edges = []
    for c in top_shared:
        for doc_id in c["per_paper"]:
            edges.append({"id": f"MENTIONS|{doc_id}|{c['id']}", "kind": "mention", "source": doc_id, "target": c["id"]})
    for s in result["statements"]:
        if s["source"] in keep and s["target"] in keep:
            edges.append({k: v for k, v in s.items() if k not in {"source_label", "target_label"}})
    for cite in result["citations"]:
        edges.append({"id": f"CITES|{cite['from']}|{cite['to']}", "kind": "citation", "source": cite["from"], "target": cite["to"]})
    result["graph"] = {"center_id": None, "nodes": nodes, "edges": edges}
    return result


def _pairwise_similarity(recommender: Any, doc_ids: Sequence[str]) -> list[dict[str, Any]]:
    if recommender is None:
        return []
    pairs = []
    for i, a in enumerate(doc_ids):
        if a not in getattr(recommender, "docs", {}):
            continue
        try:
            sem = recommender.specter2.score_document(a)
            lex = recommender.tfidf.score_document(a)
        except Exception:
            continue
        for b in doc_ids[i + 1:]:
            if b not in recommender.docs:
                continue
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "semantic": round(float(sem.get(b, 0.0)), 4),
                    "lexical": round(float(lex.get(b, 0.0)), 4),
                }
            )
    return pairs
