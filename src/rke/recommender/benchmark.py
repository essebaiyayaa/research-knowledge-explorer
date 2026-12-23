"""Construction d'un jeu d'évaluation objectif basé sur les citations OpenAlex."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from rke.data.graph import convert_graph_label
from rke.evaluation.io import read_jsonl, write_jsonl
from rke.ingestion.config import load_ingestion_config
from rke.ingestion.names import normalize_entity_name
from rke.ingestion.openalex import OpenAlexClient, build_openalex_client
from rke.ingestion.resolution import canonical_id as build_canonical_id
from rke.ingestion.tokenize import _nlp
from rke.recommender.corpus import DocumentRecord


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruit un résumé lisible depuis `abstract_inverted_index` d'OpenAlex."""

    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for pos in idxs:
            positions.append((int(pos), word))
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _short_openalex_id(raw: str | None) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    return text.rsplit("/", 1)[-1] if "/" in text else text


def fetch_openalex_neighborhood_docs(
    project_root: Path,
    seed_package_dirs: Sequence[Path],
    *,
    max_works: int = 50,
    ner_predictor: Any = None,
    relation_predictor: Any = None,
) -> list[DocumentRecord]:
    """Récupère via OpenAlex (avec cache) les titres, résumés, auteurs et citations des références des PDF."""

    config = load_ingestion_config(project_root / "configs" / "ingestion.yaml")
    client: OpenAlexClient | None = build_openalex_client(project_root, config, no_openalex=False)
    assert client is not None

    seed_docs: dict[str, DocumentRecord] = {}
    cited_candidates: list[str] = []
    seen_cited: set[str] = set()

    for pkg in seed_package_dirs:
        pkg_path = pkg if pkg.is_absolute() else project_root / pkg
        doc_rows = read_jsonl(pkg_path / "documents.jsonl")
        if not doc_rows:
            continue
        row = doc_rows[0]
        sents = read_jsonl(pkg_path / "sentences.jsonl")
        text = " ".join(s["text"].strip() for s in sents if s.get("text"))
        cites = {c["cited_openalex_id"] for c in read_jsonl(pkg_path / "cites.jsonl") if c.get("cited_openalex_id")}
        persons = {p["person_id"]: p["name"] for p in read_jsonl(pkg_path / "persons.jsonl")}
        doc = DocumentRecord(
            doc_id=row["doc_id"],
            source_doc_id=row["source_doc_id"],
            split="eval_seed",
            title=row.get("title"),
            year=row.get("year"),
            doi=row.get("doi"),
            arxiv_id=row.get("arxiv_id"),
            openalex_id=row.get("openalex_id"),
            status=row.get("status", "done"),
            text=text,
            persons=persons,
            cited_openalex_ids=cites,
        )
        seed_docs[doc.doc_id] = doc
        for cid in sorted(cites):
            short = _short_openalex_id(cid)
            if short and short not in seen_cited:
                seen_cited.add(short)
                cited_candidates.append(short)

    batch_size = 25
    fetched_works: list[dict[str, Any]] = []
    for start in range(0, min(len(cited_candidates), max_works), batch_size):
        chunk = cited_candidates[start : start + batch_size]
        payload = client.get_sync(
            "/works",
            {
                "filter": "openalex_id:" + "|".join(chunk),
                "per-page": len(chunk),
                "select": "id,title,publication_year,doi,abstract_inverted_index,authorships,referenced_works",
            },
        )
        fetched_works.extend(payload.get("results") or [])

    type_map = json.loads((project_root / "configs" / "graph" / "scierc_type_map.json").read_text(encoding="utf-8"))
    relation_map = json.loads((project_root / "configs" / "graph" / "scierc_relation_map.json").read_text(encoding="utf-8"))
    docs: list[DocumentRecord] = list(seed_docs.values())
    existing_oa = {d.openalex_id for d in docs if d.openalex_id}

    for work in fetched_works:
        oa_id = _short_openalex_id(work.get("id"))
        if not oa_id or oa_id in existing_oa:
            continue
        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        title = work.get("title")
        if not title or not abstract:
            continue
        existing_oa.add(oa_id)
        persons = {}
        for auth in work.get("authorships") or []:
            author = auth.get("author") or {}
            pid = _short_openalex_id(author.get("id"))
            name = author.get("display_name")
            if pid and name:
                persons[pid] = name
        refs = {_short_openalex_id(r) for r in (work.get("referenced_works") or []) if _short_openalex_id(r)}
        doc = DocumentRecord(
            doc_id=oa_id,
            source_doc_id=oa_id,
            split="eval_openalex",
            title=title,
            year=work.get("publication_year"),
            doi=(work.get("doi") or "").replace("https://doi.org/", "") or None,
            openalex_id=oa_id,
            status="done",
            text=abstract,
            persons=persons,
            cited_openalex_ids=refs,
        )
        docs.append(doc)

    # Enrichit les documents récupérés avec NER/RE par phrase (intra-phrase, beaucoup plus rapide sur CPU)
    if ner_predictor is not None:
        nlp = _nlp()
        all_sentences: list[dict[str, Any]] = []
        docs_by_id = {doc.doc_id: doc for doc in docs if not doc.concepts and doc.text}
        for doc in docs_by_id.values():
            spacy_doc = nlp(doc.text)
            for s_idx, span in enumerate(spacy_doc.sents):
                tokens = [tok.text for tok in span if tok.text.strip()]
                if not tokens:
                    continue
                all_sentences.append(
                    {
                        "corpus": "ingestion",
                        "split": "inference",
                        "doc_id": doc.doc_id,
                        "sentence_id": str(s_idx),
                        "tokens": tokens,
                        "text": span.text.strip(),
                    }
                )
        if all_sentences:
            print(
                f"[benchmark] NER sur {len(all_sentences)} phrases ({len(docs_by_id)} résumés)...",
                flush=True,
            )
            all_entities = ner_predictor.predict(all_sentences)
            entities_by_sent: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for ent in all_entities:
                if ent["type"] not in type_map:
                    continue
                mapped = convert_graph_label(ent["type"], type_map, "type")
                norm = normalize_entity_name(ent["text"])
                cid = build_canonical_id(mapped["graph_type"], norm)
                ent_copy = {**ent, "canonical_id": cid}
                entities_by_sent.setdefault((ent["doc_id"], ent["sentence_id"]), []).append(ent_copy)
                doc = docs_by_id.get(ent["doc_id"])
                if doc is not None:
                    entry = doc.concepts.setdefault(
                        cid,
                        {
                            "canonical_id": cid,
                            "name": ent["text"],
                            "normalized_name": norm,
                            "graph_type": mapped["graph_type"],
                            "graph_display_type": mapped["display_name"],
                            "count": 0,
                        },
                    )
                    entry["count"] += 1

            if relation_predictor is not None:
                candidate_sents = [
                    sent
                    for sent in all_sentences
                    if len(entities_by_sent.get((sent["doc_id"], sent["sentence_id"]), [])) >= 2
                ]
                print(
                    f"[benchmark] Extraction de relations sur {len(candidate_sents)} phrases...",
                    flush=True,
                )
                for idx, sent in enumerate(candidate_sents, start=1):
                    kept_entities = entities_by_sent[(sent["doc_id"], sent["sentence_id"])]
                    ent_by_id = {e["entity_id"]: e["canonical_id"] for e in kept_entities}
                    doc = docs_by_id[sent["doc_id"]]
                    for rel in relation_predictor.predict(sent, kept_entities):
                        if float(rel.get("score") or 0.0) < 0.5:
                            continue
                        hcid = ent_by_id.get(rel["head_entity_id"])
                        tcid = ent_by_id.get(rel["tail_entity_id"])
                        if hcid and tcid and rel["label"] in relation_map:
                            graph_label = convert_graph_label(rel["label"], relation_map, "relation")
                            doc.relations.add((hcid, graph_label, tcid))
                    if idx % 25 == 0 or idx == len(candidate_sents):
                        print(f"[benchmark] RE : {idx}/{len(candidate_sents)} phrases traitées", flush=True)
    return docs


def build_citation_benchmark_queries(
    documents: Sequence[DocumentRecord],
    *,
    min_relevant: int = 2,
) -> list[dict[str, Any]]:
    """Construit des requêtes de vérité terrain à partir des citations et co-citations dans le pool."""

    by_openalex = {doc.openalex_id: doc.doc_id for doc in documents if doc.openalex_id}
    queries: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents):
        relevant: dict[str, float] = {}
        for cand in documents:
            if cand.doc_id == doc.doc_id:
                continue
            direct = (
                (cand.openalex_id and cand.openalex_id in doc.cited_openalex_ids)
                or (doc.openalex_id and doc.openalex_id in cand.cited_openalex_ids)
            )
            shared_refs = len(doc.cited_openalex_ids & cand.cited_openalex_ids)
            if direct:
                relevant[cand.doc_id] = 2.0
            elif shared_refs >= 2:
                relevant[cand.doc_id] = 1.0
        # Garde uniquement les requêtes ayant suffisamment de documents pertinents dans le pool
        if len(relevant) >= min_relevant and (doc.openalex_id in by_openalex or doc.cited_openalex_ids):
            queries.append(
                {
                    "query_id": f"cit-{idx + 1:03d}",
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "split": "dev" if idx % 3 == 0 else "test",
                    "relevant": relevant,
                }
            )
    return queries


def save_benchmark_bundle(
    out_dir: Path,
    documents: Sequence[DocumentRecord],
    queries: Sequence[dict[str, Any]],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_path = out_dir / "benchmark_documents.json"
    queries_path = out_dir / "benchmark_queries.jsonl"
    docs_payload = [
        {
            "doc_id": d.doc_id,
            "source_doc_id": d.source_doc_id,
            "split": d.split,
            "title": d.title,
            "year": d.year,
            "doi": d.doi,
            "arxiv_id": d.arxiv_id,
            "openalex_id": d.openalex_id,
            "status": d.status,
            "text": d.text,
            "concepts": d.concepts,
            "relations": [list(r) for r in sorted(d.relations)],
            "persons": d.persons,
            "cited_openalex_ids": sorted(d.cited_openalex_ids),
        }
        for d in documents
    ]
    docs_path.write_text(json.dumps(docs_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(queries_path, queries)
    return docs_path, queries_path


def load_benchmark_documents(path: Path) -> list[DocumentRecord]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        DocumentRecord(
            doc_id=item["doc_id"],
            source_doc_id=item["source_doc_id"],
            split=item["split"],
            title=item.get("title"),
            year=item.get("year"),
            doi=item.get("doi"),
            arxiv_id=item.get("arxiv_id"),
            openalex_id=item.get("openalex_id"),
            status=item.get("status", "done"),
            text=item.get("text", ""),
            concepts=item.get("concepts") or {},
            relations={tuple(r) for r in (item.get("relations") or [])},
            persons=item.get("persons") or {},
            cited_openalex_ids=set(item.get("cited_openalex_ids") or []),
        )
        for item in raw
    ]
