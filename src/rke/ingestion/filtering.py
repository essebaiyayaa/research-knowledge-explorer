"""Filtrage Generic, seuil de score et conflits d'orientation."""

from __future__ import annotations

from typing import Any

from rke.data.graph import convert_graph_label


def filter_for_graph(
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    *,
    type_map: dict[str, Any],
    relation_map: dict[str, Any],
    min_score: float,
) -> dict[str, Any]:
    generic_ids = {entity["entity_id"] for entity in entities if entity["type"] == "Generic"}
    kept_entities = []
    for entity in entities:
        if entity["entity_id"] in generic_ids:
            continue
        mapped = convert_graph_label(entity["type"], type_map, "type")
        kept_entities.append(
            {
                **entity,
                "original_type": entity["type"],
                "graph_type": mapped["graph_type"],
                "graph_display_type": mapped["display_name"],
            }
        )
    kept_ids = {entity["entity_id"] for entity in kept_entities}
    kept_relations = []
    removed_generic = 0
    removed_threshold = 0
    for relation in relations:
        if relation["head_entity_id"] in generic_ids or relation["tail_entity_id"] in generic_ids:
            removed_generic += 1
            continue
        if relation["head_entity_id"] not in kept_ids or relation["tail_entity_id"] not in kept_ids:
            removed_generic += 1
            continue
        if float(relation["score"]) < min_score:
            removed_threshold += 1
            continue
        graph_label = convert_graph_label(relation["label"], relation_map, "relation")
        kept_relations.append({**relation, "original_label": relation["label"], "graph_label": graph_label})
    return {
        "entities": kept_entities,
        "relations": kept_relations,
        "generic_entities_removed": len(generic_ids),
        "relations_removed_with_generic": removed_generic,
        "relations_removed_below_threshold": removed_threshold,
        "entities_before": len(entities),
        "relations_before": len(relations),
    }


def orientation_conflicts(
    relations: list[dict[str, Any]],
    *,
    symmetric_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    symmetric = symmetric_labels or {"COMPARE", "CONJUNCTION"}
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for relation in relations:
        key = tuple(sorted((relation["head_entity_id"], relation["tail_entity_id"])))
        by_pair.setdefault(key, []).append(relation)
    conflicts = []
    for pair, rows in by_pair.items():
        labels = {row.get("original_label") or row.get("label") for row in rows}
        directions = {(row["head_entity_id"], row["tail_entity_id"]) for row in rows}
        category = None
        if len(labels) > 1:
            category = "c_different_labels"
        elif len(directions) > 1:
            label = next(iter(labels))
            category = "a_symmetric_both_directions" if label in symmetric else "b_oriented_both_directions"
        if category:
            conflicts.append({"pair": list(pair), "category": category, "relations": rows})
    return conflicts


def _relation_identity(row: dict[str, Any]) -> str:
    return str(row.get("relation_id") or row.get("pair_id") or "")


def _keep_highest_score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(rows, key=lambda row: (-float(row.get("score") or 0.0), _relation_identity(row)))[0]


def resolve_orientation_conflicts(
    relations: list[dict[str, Any]],
    *,
    symmetric_labels: set[str] | None = None,
    categories: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Garde une arête par paire en conflit : (a) une arête, (b) et (c) score puis relation_id."""

    apply = categories or {"a", "b", "c"}
    drop: set[str] = set()
    for conflict in orientation_conflicts(relations, symmetric_labels=symmetric_labels):
        category = conflict["category"]
        rows = conflict["relations"]
        if category == "a_symmetric_both_directions" and "a" in apply:
            keep = _keep_highest_score(rows)
        elif category == "b_oriented_both_directions" and "b" in apply:
            keep = _keep_highest_score(rows)
        elif category == "c_different_labels" and "c" in apply:
            keep = _keep_highest_score(rows)
        else:
            continue
        keep_id = _relation_identity(keep)
        for row in rows:
            identity = _relation_identity(row)
            if identity != keep_id:
                drop.add(identity)
    return [row for row in relations if _relation_identity(row) not in drop]
