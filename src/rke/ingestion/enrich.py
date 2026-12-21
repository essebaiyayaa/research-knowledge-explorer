"""Enrichissement OpenAlex, filtrage, résolution et paquet graphe."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rke.evaluation.io import write_jsonl
from rapidfuzz import fuzz

from rke.ingestion.filtering import filter_for_graph, orientation_conflicts, resolve_orientation_conflicts
from rke.ingestion.names import is_garbled_text
from rke.ingestion.package import local_org_id, local_person_id, write_document_package
from rke.ingestion.resolution import load_aliases, resolve_mentions
from rke.ingestion.resolve import resolve_document_sync


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def enrich_document(
    project: Path,
    ingest_result: dict[str, Any],
    config: dict[str, Any],
    *,
    openalex_client: Any = None,
    no_openalex: bool = False,
    interim_root: Path | None = None,
    package_root: Path | None = None,
) -> dict[str, Any]:
    document = ingest_result["document"]
    parsed = ingest_result.get("parsed") or {}
    doc_id = document["document_id"]
    interim_base = Path(interim_root) if interim_root is not None else project / "data" / "interim" / "ingestion"
    interim = interim_base / doc_id
    resolution = resolve_document_sync(
        openalex_client, {**parsed, "year": document.get("year")}, no_openalex=no_openalex
    )
    document = {
        **document,
        "title": resolution.get("title", document.get("title")),
        "doi": resolution.get("doi", document.get("doi")),
        "arxiv_id": resolution.get("arxiv_id", document.get("arxiv_id")),
        "year": resolution.get("year", document.get("year")),
        "openalex_id": resolution.get("openalex_id"),
        "status": "unresolved" if resolution.get("status") == "unresolved" else document.get("status"),
        "match_method": resolution.get("match_method"),
        "metadata_source": resolution.get("metadata_source") or document.get("metadata_source") or {},
        "authors": [
            {
                "name": author["name"],
                "openalex_id": author.get("openalex_id"),
                "orcid": author.get("orcid"),
                "institutions": [
                    {"name": item["name"], "openalex_id": item.get("openalex_id")}
                    for item in author.get("institutions") or []
                    if item.get("name")
                ],
            }
            for author in (resolution.get("authors") or document.get("authors") or [])
        ],
        "citations": (
            [{"openalex_id": item, "doi": None, "title": None} for item in resolution.get("referenced_works") or []]
            if resolution.get("referenced_works")
            else document.get("citations") or []
        ),
    }
    schema = json.loads((project / "schemas" / "document_record.json").read_text(encoding="utf-8"))
    errors = list(Draft202012Validator(schema).iter_errors(document))
    if errors:
        raise ValueError(f"document_record invalide après OpenAlex : {errors[0].message}")
    (interim / "document.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (interim / "openalex_resolution.json").write_text(
        json.dumps(resolution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    entities = ingest_result.get("entities") or _read_jsonl(interim / "entities.jsonl")
    relations = list(ingest_result.get("relations") or _read_jsonl(interim / "relations.jsonl"))
    below = ingest_result.get("relations_below_threshold")
    if below is None:
        below = _read_jsonl(interim / "relations_below_threshold.jsonl")
    relations.extend(below)
    type_map = json.loads((project / "configs" / "graph" / "scierc_type_map.json").read_text(encoding="utf-8"))
    relation_map = json.loads((project / "configs" / "graph" / "scierc_relation_map.json").read_text(encoding="utf-8"))
    min_score = float(config.get("relation_min_score", 0.5))
    filtered = filter_for_graph(
        entities, relations, type_map=type_map, relation_map=relation_map, min_score=min_score
    )
    sentences = ingest_result.get("sentences") or _read_jsonl(interim / "sentences.jsonl")
    sentence_by_id = {row["sentence_id"]: row for row in sentences}
    garbled_entities = []
    graph_entities_src = []
    for entity in filtered["entities"]:
        sentence = sentence_by_id.get(entity["sentence_id"]) or {}
        tokens = sentence.get("tokens") or []
        start, end = entity.get("token_start"), entity.get("token_end")
        mention_tokens = None
        if isinstance(start, int) and isinstance(end, int) and tokens and 0 <= start < end <= len(tokens):
            mention_tokens = tokens[start:end]
        garbled = is_garbled_text(
            entity["text"],
            mention_tokens,
            single_char_ratio=float(config.get("garbled_single_char_ratio", 0.60)),
            min_tokens=int(config.get("garbled_min_tokens", 4)),
            min_word_letters=int(config.get("garbled_min_word_letters", 3)),
        )
        flagged = {**entity, "quality_flags": ["garbled_text"] if garbled else []}
        if garbled:
            garbled_entities.append(flagged)
        else:
            graph_entities_src.append(flagged)
    garbled_ids = {entity["entity_id"] for entity in garbled_entities}
    labels = json.loads((project / "configs" / "datasets" / "scierc_labels.json").read_text(encoding="utf-8"))
    symmetric = set(labels["symmetric_relation_labels"])
    graph_relations_src = [
        relation
        for relation in filtered["relations"]
        if relation["head_entity_id"] not in garbled_ids and relation["tail_entity_id"] not in garbled_ids
    ]
    if bool(config.get("resolve_orientation_conflicts", False)):
        graph_relations_src = resolve_orientation_conflicts(
            graph_relations_src, symmetric_labels=symmetric
        )
    write_jsonl(interim / "entities_filtered.jsonl", filtered["entities"])
    write_jsonl(interim / "relations_filtered.jsonl", filtered["relations"])
    write_jsonl(interim / "entities_garbled.jsonl", garbled_entities)
    conflicts = orientation_conflicts(filtered["relations"], symmetric_labels=symmetric)
    (interim / "orientation_conflicts.json").write_text(
        json.dumps(conflicts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    aliases = load_aliases(project / "configs" / "resolution" / "aliases_v1.json")
    mentions = [
        {
            "entity_id": entity["entity_id"],
            "doc_id": entity["doc_id"],
            "sentence_id": entity["sentence_id"],
            "text": entity["text"],
            "graph_type": entity["graph_type"],
        }
        for entity in graph_entities_src
    ]
    resolved = resolve_mentions(
        mentions,
        aliases=aliases,
        similarity_threshold=float(config.get("resolution_similarity_threshold", 90)),
    )
    canonical_by_entity = {item["entity_id"]: item["canonical_id"] for item in resolved["mentions"]}
    write_jsonl(interim / "resolved_mentions.jsonl", resolved["mentions"])
    (interim / "possible_matches.json").write_text(
        json.dumps(resolved["possible_matches"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    provenance = {
        row["example_id"].rsplit("/", 1)[-1]: row
        for row in _read_jsonl(interim / "sentence_provenance.jsonl")
    }
    flags = (ingest_result.get("metadata") or {}).get("quality_flags") or []
    selection_method = (ingest_result.get("provenance") or {}).get("section_mode_applied")
    page_by_sentence = {row["sentence_id"]: row.get("page") for row in sentences}

    graph_document = {
        "schema_version": "1.0",
        "doc_id": doc_id,
        "source_doc_id": document["source_doc_id"],
        "split": "inference",
        "title": document.get("title"),
        "doi": document.get("doi"),
        "arxiv_id": document.get("arxiv_id"),
        "year": document.get("year"),
        "venue": document.get("venue"),
        "openalex_id": document.get("openalex_id"),
        "status": "unresolved" if document.get("status") == "unresolved" else "done",
        "status_message": document.get("status_message"),
        "match_method": document.get("match_method"),
        "metadata_source": document.get("metadata_source") or {},
        "quality_flags": flags,
        "grobid_reference_count": resolution.get("grobid_reference_count", len(parsed.get("references") or [])),
        "openalex_referenced_works_count": len(resolution.get("referenced_works") or []),
    }
    graph_sentences = []
    for sentence in sentences:
        prov = provenance.get(sentence["sentence_id"], {})
        graph_sentences.append(
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "source_doc_id": sentence.get("source_doc_id") or document["source_doc_id"],
                "split": "inference",
                "sentence_id": sentence["sentence_id"],
                "text": sentence["text"],
                "tokens": sentence["tokens"],
                "page": sentence.get("page"),
                "source": sentence.get("source") or "grobid",
                "section": sentence.get("section"),
                "element_type": prov.get("element_type"),
                "selection_method": prov.get("selection_reason") or selection_method,
                "quality_flags": flags,
            }
        )
    graph_entities = []
    mentions_edges = []
    for entity in graph_entities_src:
        entity_flags = list(flags) + list(entity.get("quality_flags") or [])
        graph_entities.append(
            {
                "schema_version": "1.0",
                "entity_id": entity["entity_id"],
                "canonical_id": canonical_by_entity.get(entity["entity_id"]),
                "doc_id": entity["doc_id"],
                "source_doc_id": entity.get("source_doc_id") or document["source_doc_id"],
                "split": "inference",
                "sentence_id": entity["sentence_id"],
                "text": entity["text"],
                "original_type": entity["original_type"],
                "graph_type": entity["graph_type"],
                "graph_display_type": entity["graph_display_type"],
                "token_start": entity["token_start"],
                "token_end": entity["token_end"],
                "page": page_by_sentence.get(entity["sentence_id"]),
                "model_name": entity["model_name"],
                "model_version": entity["model_version"],
                "is_gold": False,
                "score": entity["score"],
                "quality_flags": entity_flags,
                "selection_method": selection_method,
            }
        )
        mentions_edges.append(
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "sentence_id": entity["sentence_id"],
                "entity_id": entity["entity_id"],
                "canonical_id": canonical_by_entity.get(entity["entity_id"]),
                "page": page_by_sentence.get(entity["sentence_id"]),
            }
        )
    sentence_text = {row["sentence_id"]: row["text"] for row in sentences}
    graph_relations = []
    for relation in graph_relations_src:
        sentence_id = relation["relation_id"].split("/")[3].split("#", 1)[0]
        graph_relations.append(
            {
                "schema_version": "1.0",
                "relation_id": relation["relation_id"],
                "doc_id": doc_id,
                "source_doc_id": document["source_doc_id"],
                "split": "inference",
                "sentence_id": sentence_id,
                "evidence_sentence": relation["evidence_sentence"],
                "page": relation.get("page") or page_by_sentence.get(sentence_id),
                "head_entity_id": relation["head_entity_id"],
                "tail_entity_id": relation["tail_entity_id"],
                "original_label": relation["original_label"],
                "graph_label": relation["graph_label"],
                "symmetric": relation["original_label"] in symmetric,
                "model_name": relation["model_name"],
                "model_version": relation["model_version"],
                "is_gold": False,
                "score": relation["score"],
                "head_canonical_id": canonical_by_entity.get(relation["head_entity_id"]),
                "tail_canonical_id": canonical_by_entity.get(relation["tail_entity_id"]),
                "quality_flags": flags,
                "selection_method": selection_method,
            }
        )

    persons = []
    organizations = []
    authored = []
    affiliated = []
    match_method = document.get("match_method") or "unresolved"
    authors = resolution.get("authors") or document.get("authors") or []
    grobid_authors = parsed.get("authors") or []
    for index, author in enumerate(authors):
        person_id = author.get("openalex_id") or local_person_id(doc_id, author["name"])
        source = "openalex" if author.get("openalex_id") else "grobid"
        grobid_name = grobid_authors[index]["name"] if index < len(grobid_authors) else None
        persons.append(
            {
                "schema_version": "1.0",
                "person_id": person_id,
                "name": author["name"],
                "openalex_id": author.get("openalex_id"),
                "orcid": author.get("orcid"),
                "doc_id": doc_id,
                "grobid_name": grobid_name,
                "metadata_source": "both" if author.get("openalex_id") and grobid_name else source,
                "match_method": match_method,
            }
        )
        authored.append(
            {
                "schema_version": "1.0",
                "person_id": person_id,
                "doc_id": doc_id,
                "match_method": match_method,
                "metadata_source": "both" if author.get("openalex_id") and grobid_name else source,
            }
        )
        for institution in author.get("institutions") or []:
            if not institution.get("name"):
                continue
            org_id = institution.get("openalex_id") or local_org_id(doc_id, institution["name"])
            org_source = institution.get("institutions_source") or (
                "openalex" if institution.get("openalex_id") else "grobid"
            )
            organizations.append(
                {
                    "schema_version": "1.0",
                    "organization_id": org_id,
                    "name": institution["name"],
                    "openalex_id": institution.get("openalex_id"),
                    "doc_id": doc_id,
                    "metadata_source": org_source if org_source in {"grobid", "openalex", "both"} else "grobid",
                    "match_method": match_method,
                }
            )
            affiliated.append(
                {
                    "schema_version": "1.0",
                    "person_id": person_id,
                    "organization_id": org_id,
                    "doc_id": doc_id,
                    "match_method": match_method,
                    "metadata_source": org_source if org_source in {"grobid", "openalex", "both"} else "grobid",
                }
            )

    cites = []
    if resolution.get("openalex_id"):
        for cited in resolution.get("referenced_works") or []:
            cites.append(
                {
                    "schema_version": "1.0",
                    "citing_openalex_id": resolution["openalex_id"],
                    "cited_openalex_id": cited,
                    "doc_id": doc_id,
                    "metadata_source": "openalex",
                }
            )

    package_dir = write_document_package(
        project,
        doc_id,
        {
            "documents": [graph_document],
            "sentences": graph_sentences,
            "entities": graph_entities,
            "relations": graph_relations,
            "persons": persons,
            "organizations": organizations,
            "authored": authored,
            "affiliated_with": affiliated,
            "cites": cites,
            "mentions": mentions_edges,
        },
        output_root=package_root,
    )
    return {
        "document": document,
        "resolution": resolution,
        "filtered": filtered,
        "garbled_entities": garbled_entities,
        "conflicts": conflicts,
        "resolved": resolved,
        "package_dir": str(package_dir),
        "sentence_text": sentence_text,
    }


def write_resolution_sample(project: Path, config: dict[str, Any]) -> Path:
    mentions = []
    garbled_ids: set[str] = set()
    interim_root = project / "data" / "interim" / "ingestion"
    for directory in sorted(path for path in interim_root.iterdir() if path.is_dir()):
        mentions.extend(_read_jsonl(directory / "resolved_mentions.jsonl"))
        garbled_ids.update(row["entity_id"] for row in _read_jsonl(directory / "entities_garbled.jsonl"))
    mentions = [item for item in mentions if item["entity_id"] not in garbled_ids]
    aliases = load_aliases(project / "configs" / "resolution" / "aliases_v1.json")
    threshold = float(config.get("resolution_similarity_threshold", 90))
    close_min = float(config.get("resolution_close_similarity_min", 80))
    global_resolved = resolve_mentions(
        [
            {
                "entity_id": item["entity_id"],
                "doc_id": item["doc_id"],
                "sentence_id": item["sentence_id"],
                "text": item["text"],
                "graph_type": item["graph_type"],
            }
            for item in mentions
        ],
        aliases=aliases,
        similarity_threshold=threshold,
    )
    mentions = global_resolved["mentions"]
    (interim_root / "possible_matches.json").write_text(
        json.dumps(global_resolved["possible_matches"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    by_canonical: dict[str, list[dict[str, Any]]] = {}
    for mention in mentions:
        by_canonical.setdefault(mention["canonical_id"], []).append(mention)

    stratum_a = []
    stratum_b = []
    for group in by_canonical.values():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda item: item["entity_id"])
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                if left["text"] == right["text"]:
                    stratum_a.append((left, right, "merged", "A"))
                else:
                    stratum_b.append((left, right, "merged", "B"))

    possible_pairs = {
        (item["left_canonical_id"], item["right_canonical_id"])
        for item in global_resolved["possible_matches"]
    }
    possible_pairs |= {(right, left) for left, right in possible_pairs}
    stratum_c = []
    stratum_d = []
    items = sorted(mentions, key=lambda item: item["entity_id"])
    for index, left in enumerate(items):
        for right in items[index + 1 :]:
            if left["graph_type"] != right["graph_type"]:
                continue
            if left["canonical_id"] == right["canonical_id"]:
                continue
            score = float(fuzz.ratio(left["normalized_name"], right["normalized_name"]))
            is_possible = (left["canonical_id"], right["canonical_id"]) in possible_pairs
            if is_possible or (close_min <= score < threshold):
                decision = "possible_match" if is_possible else "unmerged_close"
                stratum_c.append((left, right, decision, "C"))
            else:
                stratum_d.append((left, right, "unmerged", "D"))

    seed = int(config.get("resolution_sample_seed", 11))
    size = int(config.get("resolution_sample_size", 80))
    targets = {"A": 10, "B": 30, "C": 25}
    rng = random.Random(seed)
    pools = {"A": list(stratum_a), "B": list(stratum_b), "C": list(stratum_c), "D": list(stratum_d)}
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    shortfalls = {}
    for name, target in targets.items():
        take = pools[name][:target]
        chosen.extend(take)
        if len(take) < target:
            shortfalls[name] = {"requested": target, "available": len(pools[name]), "taken": len(take)}
    remaining = size - len(chosen)
    chosen.extend(pools["D"][:remaining])
    if len(chosen) < size:
        leftover = pools["A"][targets["A"] :] + pools["B"][targets["B"] :] + pools["C"][targets["C"] :]
        rng.shuffle(leftover)
        chosen.extend(leftover[: size - len(chosen)])

    populations = {
        "A": len(stratum_a),
        "B": len(stratum_b),
        "C": len(stratum_c),
        "D": len(stratum_d),
        "sample_counts": {
            "A": sum(1 for item in chosen if item[3] == "A"),
            "B": sum(1 for item in chosen if item[3] == "B"),
            "C": sum(1 for item in chosen if item[3] == "C"),
            "D": sum(1 for item in chosen if item[3] == "D"),
        },
        "shortfalls": shortfalls,
        "seed": seed,
        "excluded_garbled_mentions": len(garbled_ids),
    }
    (interim_root / "resolution_sample_strata.json").write_text(
        json.dumps(populations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    output = interim_root / "resolution_sample.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "pair_id",
                "mention_1",
                "mention_2",
                "type_1",
                "type_2",
                "document_1",
                "document_2",
                "strate",
                "system_decision",
                "label",
            ],
        )
        writer.writeheader()
        for index, (left, right, decision, strate) in enumerate(chosen, 1):
            writer.writerow(
                {
                    "pair_id": f"pair-{index:03d}",
                    "mention_1": left["text"],
                    "mention_2": right["text"],
                    "type_1": left["graph_type"],
                    "type_2": right["graph_type"],
                    "document_1": left["doc_id"],
                    "document_2": right["doc_id"],
                    "strate": strate,
                    "system_decision": decision,
                    "label": "",
                }
            )
    return output
