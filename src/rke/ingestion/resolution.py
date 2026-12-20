"""Fusion déterministe des mentions scientifiques, sans fusion floue."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from rke.ingestion.names import normalize_entity_name


def load_aliases(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[tuple[str, str], str] = {}
    for item in payload.get("aliases") or []:
        mapping[(item["type"], normalize_entity_name(item["alias"]))] = item["canonical_name"]
    return {"version": payload.get("version"), "mapping": mapping, "raw": payload}


def canonical_id(graph_type: str, normalized_name: str) -> str:
    digest = hashlib.sha256(f"{graph_type}|{normalized_name}".encode("utf-8")).hexdigest()
    return f"{graph_type}:{digest}"


def resolve_mentions(
    mentions: list[dict[str, Any]],
    *,
    aliases: dict[str, Any],
    similarity_threshold: float,
) -> dict[str, Any]:
    mapping = aliases.get("mapping") or {}
    clusters: dict[str, dict[str, Any]] = {}
    resolved = []
    for mention in mentions:
        graph_type = mention["graph_type"]
        normalized = normalize_entity_name(mention["text"])
        alias_target = mapping.get((graph_type, normalized))
        key_name = normalize_entity_name(alias_target) if alias_target else normalized
        cid = canonical_id(graph_type, key_name)
        rule = "alias" if alias_target else "normalized_name"
        record = {
            **mention,
            "normalized_name": key_name,
            "canonical_id": cid,
            "resolution_rule": rule,
        }
        resolved.append(record)
        cluster = clusters.setdefault(
            cid,
            {
                "canonical_id": cid,
                "canonical_name": alias_target or mention["text"],
                "normalized_name": key_name,
                "type": graph_type,
                "aliases": [],
                "mention_ids": [],
                "doc_ids": [],
                "resolution_rule": rule,
            },
        )
        if mention["text"] not in cluster["aliases"]:
            cluster["aliases"].append(mention["text"])
        cluster["mention_ids"].append(mention["entity_id"])
        if mention["doc_id"] not in cluster["doc_ids"]:
            cluster["doc_ids"].append(mention["doc_id"])

    suggestions = []
    cluster_list = list(clusters.values())
    for index, left in enumerate(cluster_list):
        for right in cluster_list[index + 1 :]:
            if left["type"] != right["type"]:
                continue
            score = float(fuzz.ratio(left["normalized_name"], right["normalized_name"]))
            if score >= similarity_threshold and left["canonical_id"] != right["canonical_id"]:
                suggestions.append(
                    {
                        "left_canonical_id": left["canonical_id"],
                        "right_canonical_id": right["canonical_id"],
                        "left_name": left["canonical_name"],
                        "right_name": right["canonical_name"],
                        "type": left["type"],
                        "score": score,
                        "rule": "possible_match",
                    }
                )
    return {"mentions": resolved, "clusters": cluster_list, "possible_matches": suggestions}
