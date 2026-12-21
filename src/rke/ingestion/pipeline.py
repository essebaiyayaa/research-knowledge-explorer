"""Pipeline d'ingestion PDF : GROBID, TEI, phrases, baselines."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rke.baselines.candidates import candidate_pairs_from_entities
from rke.evaluation.io import sha256, write_jsonl
from rke.ids import build_relation_id
from rke.inference.predictors import NerPredictor, RelationPredictor
from rke.inference.validation import (
    stamp_predictor_identity,
    validate_external_ner_output,
    validate_external_relation_output,
)
from rke.ingestion.defaults import load_scierc_baselines
from rke.ingestion.grobid import GrobidClient, GrobidError
from rke.ingestion.metadata import quality_flags
from rke.ingestion.scores import unthresholded_pair_scores
from rke.ingestion.tei_parser import TeiParser, sentence_identifier
from rke.ingestion.tokenize import sentence_record


def _validator(project: Path, name: str) -> Draft202012Validator:
    schema = json.loads((project / "schemas" / f"{name}.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _write_status(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.is_file():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row.get("document_id") != record["document_id"]]
    rows.append(record)
    write_jsonl(path, rows)
    history = path.with_name("status_history.jsonl")
    with history.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _schema_authors(authors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for author in authors:
        cleaned.append(
            {
                "name": author["name"],
                "openalex_id": author.get("openalex_id"),
                "orcid": author.get("orcid"),
                "institutions": [
                    {"name": item["name"], "openalex_id": item.get("openalex_id")}
                    for item in author.get("institutions") or []
                ],
            }
        )
    return cleaned


def _schema_citations(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"openalex_id": item.get("openalex_id"), "doi": item.get("doi"), "title": item.get("title")}
        for item in references
    ]


def ingest_pdf(
    project: Path,
    pdf_path: Path,
    config: dict[str, Any],
    *,
    client: GrobidClient | None = None,
    ner: NerPredictor | None = None,
    relations: RelationPredictor | None = None,
    run_models: bool = True,
    openalex_client: Any = None,
    no_openalex: bool = False,
    interim_root: Path | None = None,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Ingère un PDF et écrit les sorties intermédiaires, sans doublon de phrase."""

    started = time.perf_counter()
    pdf_path = pdf_path.resolve()
    digest = sha256(pdf_path)
    doc_id = digest
    source_doc_id = pdf_path.name
    interim = Path(interim_root) if interim_root is not None else project / "data" / "interim" / "ingestion"
    cache = Path(cache_root) if cache_root is not None else interim
    status_path = interim / "status.jsonl"
    document_dir = interim / doc_id
    parser = TeiParser()
    grobid = client or GrobidClient(
        str(config["grobid_url"]),
        cache / "cache",
        cache / "tei",
        timeout_seconds=float(config["timeout_seconds"]),
        max_retries=int(config["max_retries"]),
        retry_backoff_seconds=float(config["retry_backoff_seconds"]),
        max_pdf_bytes=int(config["max_pdf_bytes"]),
        health_timeout_seconds=float(config.get("health_timeout_seconds", 10)),
    )
    state = {
        "document_id": doc_id,
        "source_doc_id": source_doc_id,
        "pdf_sha256": digest,
        "state": "downloaded",
        "status_message": None,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    _write_status(status_path, state)

    def fail(kind: str, message: str) -> dict[str, Any]:
        state.update({"state": kind, "status_message": message, "updated_at": datetime.now(UTC).isoformat()})
        _write_status(status_path, state)
        document = {
            "schema_version": "1.0",
            "document_id": doc_id,
            "source_doc_id": source_doc_id,
            "pdf_sha256": digest,
            "title": None,
            "doi": None,
            "arxiv_id": None,
            "year": None,
            "venue": None,
            "openalex_id": None,
            "status": "failed",
            "status_message": message,
            "metadata_source": {},
            "authors": [],
            "citations": [],
        }
        document_dir.mkdir(parents=True, exist_ok=True)
        (document_dir / "document.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"document": document, "sentences": [], "state": state, "elapsed_seconds": time.perf_counter() - started}

    try:
        if client is None and not grobid.is_alive():
            return fail("failed", "GROBID n'est pas disponible.")
        grobid_version = grobid.version() if client is None or hasattr(grobid, "version") else "simulated"
        processed = grobid.process_pdf(pdf_path)
    except GrobidError as error:
        message = str(error)
        if "NO_BLOCKS" in message or "empty content" in message.lower():
            return fail("scanned_suspected", "No text found; this looks like a scanned document")
        return fail("failed", message)

    parsed = parser.parse(processed["tei"])
    if parsed["scanned_suspected"]:
        result = fail("scanned_suspected", "No text found; this looks like a scanned document")
        result["parsed"] = parsed
        return result
    if parsed["language"] and parsed["language"] != "en":
        result = fail("failed", "Only English papers are supported")
        result["parsed"] = parsed
        return result

    selected, selection_meta = parser.select_sections(
        parsed["sections"],
        str(config["section_mode"]),
        keywords=list(config.get("key_section_keywords") or []),
        exclude=list(config.get("key_section_exclude") or []),
        min_selected_sentences=int(config.get("min_selected_sentences", 20)),
        abstract=parsed.get("abstract"),
    )
    sentences: list[dict[str, Any]] = []
    sentence_provenance: list[dict[str, Any]] = []
    seen: set[str] = set()
    section_trace = []
    for section in selected:
        section_trace.append(
            {
                "title": section["title"],
                "kind": section["kind"],
                "included": section["included"],
                "reason": section["reason"],
                "sentence_count": len(section["sentences"]),
            }
        )
        if not section["included"]:
            continue
        for item in section["sentences"]:
            if item.get("element_type") == "table":
                continue
            sentence_id = sentence_identifier(section["title"], item["rank"], section["index"])
            record = sentence_record(
                doc_id=doc_id,
                source_doc_id=source_doc_id,
                sentence_id=sentence_id,
                text=item["text"],
                section=section["title"],
                page=item["page"],
                source="grobid",
            )
            if record is None:
                continue
            example_id = f"{record['corpus']}/{record['split']}/{record['doc_id']}/{record['sentence_id']}"
            if example_id in seen:
                continue
            seen.add(example_id)
            sentences.append(record)
            sentence_provenance.append(
                {
                    "example_id": example_id,
                    "pdf_sha256": digest,
                    "grobid_version": grobid_version,
                    "section": section["title"],
                    "page": item["page"],
                    "selection_fallback": selection_meta["selection_fallback"],
                    "selection_reason": section["reason"],
                    "element_type": item.get("element_type") or "body",
                }
            )

    flags = quality_flags(
        abstract=parsed.get("abstract"),
        references=parsed["references"],
        sections=parsed["sections"],
        sentences=parsed["sentences"],
        few_references_max=int(config.get("few_references_max", 10)),
    )
    document = {
        "schema_version": "1.0",
        "document_id": doc_id,
        "source_doc_id": source_doc_id,
        "pdf_sha256": digest,
        "title": parsed["title"],
        "doi": parsed["doi"],
        "arxiv_id": parsed["arxiv_id"],
        "year": None,
        "venue": None,
        "openalex_id": None,
        "status": "done",
        "status_message": None,
        "metadata_source": {
            key: "grobid"
            for key, value in (("title", parsed["title"]), ("doi", parsed["doi"]), ("arxiv_id", parsed["arxiv_id"]))
            if value
        },
        "authors": _schema_authors(parsed["authors"]),
        "citations": _schema_citations(parsed["references"]),
    }
    doc_validator = _validator(project, "document_record")
    sent_validator = _validator(project, "sentence_record")
    doc_errors = list(doc_validator.iter_errors(document))
    if doc_errors:
        return fail("failed", f"document_record invalide : {doc_errors[0].message}")
    for sentence in sentences:
        errors = list(sent_validator.iter_errors(sentence))
        if errors:
            return fail("failed", f"sentence_record invalide : {errors[0].message}")

    document_dir.mkdir(parents=True, exist_ok=True)
    (document_dir / "document.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(document_dir / "sentences.jsonl", sentences)
    write_jsonl(document_dir / "sentence_provenance.jsonl", sentence_provenance)
    (document_dir / "sections.json").write_text(json.dumps(section_trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "pdf_sha256": digest,
        "grobid_version": grobid_version,
        "tei_path": str(processed["tei_path"]),
        "from_cache": processed["from_cache"],
        "section_mode": config["section_mode"],
        "section_mode_applied": selection_meta["section_mode_applied"],
        "selection_fallback": selection_meta["selection_fallback"],
        "selection_fallback_reason": selection_meta["selection_fallback_reason"],
    }
    (document_dir / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "title_raw": parsed.get("title_raw"),
        "arxiv_id": parsed.get("arxiv_id"),
        "arxiv_version": parsed.get("arxiv_version"),
        "arxiv_category": parsed.get("arxiv_category"),
        "arxiv_id_raw": parsed.get("arxiv_id_raw"),
        "doi": parsed.get("doi"),
        "authors_raw": [
            {"name_raw": author.get("name_raw"), "name": author.get("name")}
            for author in parsed["authors"]
        ],
        "citations_raw": [
            {"title_raw": item.get("title_raw"), "title": item.get("title"), "doi": item.get("doi")}
            for item in parsed["references"]
        ],
        "quality_flags": flags,
        "figure_or_table_sentences": parsed.get("figure_or_table_sentences") or [],
    }
    (document_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    entities: list[dict[str, Any]] = []
    predicted_relations: list[dict[str, Any]] = []
    if run_models:
        loaded_ner, loaded_re = (None, None)
        if ner is None or relations is None:
            loaded_ner, loaded_re = load_scierc_baselines(project)
        ner_predictor = ner or loaded_ner
        relation_predictor = relations or loaded_re
        entities = ner_predictor.predict(sentences)
        if ner is not None:
            entities = stamp_predictor_identity(list(entities), ner_predictor)
            entities = validate_external_ner_output(project, sentences, entities)
        by_sentence: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entity in entities:
            by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
        min_score = float(config.get("relation_min_score", 0.5))
        page_by_sentence = {(row["doc_id"], row["sentence_id"]): row.get("page") for row in sentences}
        below_threshold: list[dict[str, Any]] = []
        for sentence in sentences:
            sentence_entities = by_sentence.get((sentence["doc_id"], sentence["sentence_id"]), [])
            predicted = relation_predictor.predict(sentence, sentence_entities)
            if relations is not None:
                predicted = stamp_predictor_identity(list(predicted), relation_predictor)
                predicted = validate_external_relation_output(
                    project, sentence, sentence_entities, predicted
                )
            for row in predicted:
                row = {**row, "page": page_by_sentence.get((sentence["doc_id"], sentence["sentence_id"]))}
                if float(row["score"]) >= min_score:
                    predicted_relations.append(row)
            pairs = candidate_pairs_from_entities(sentence, sentence_entities)
            scored = unthresholded_pair_scores(relation_predictor, pairs)
            if scored:
                by_pair = {pair["pair_id"]: pair for pair in pairs}
                below_index = 0
                for row in scored:
                    if row["label"] == "no_relation" or float(row["score"]) >= min_score:
                        continue
                    pair = by_pair[row["pair_id"]]
                    below_threshold.append(
                        {
                            "schema_version": "1.0",
                            "relation_id": build_relation_id(
                                sentence["corpus"],
                                sentence["split"],
                                sentence["doc_id"],
                                sentence["sentence_id"],
                                below_index,
                            ),
                            "head_entity_id": pair["head"]["entity_id"],
                            "tail_entity_id": pair["tail"]["entity_id"],
                            "label": row["label"],
                            "score": row["score"],
                            "evidence_sentence": sentence["text"],
                            "page": sentence.get("page"),
                            "model_name": row["model_name"],
                            "model_version": row["model_version"],
                            "is_gold": False,
                        }
                    )
                    below_index += 1
        if len(entities) < 3:
            print("Few scientific entities found")
        entity_validator = _validator(project, "entity_record")
        relation_validator = _validator(project, "relation_record")
        for entity in entities:
            errors = list(entity_validator.iter_errors(entity))
            if errors:
                return fail("failed", f"entity_record invalide : {errors[0].message}")
        for relation in predicted_relations:
            errors = list(relation_validator.iter_errors(relation))
            if errors:
                return fail("failed", f"relation_record invalide : {errors[0].message}")
        write_jsonl(document_dir / "entities.jsonl", entities)
        write_jsonl(document_dir / "relations.jsonl", predicted_relations)
        write_jsonl(document_dir / "relations_below_threshold.jsonl", below_threshold)

    state.update(
        {
            "state": "parsed",
            "status_message": None,
            "updated_at": datetime.now(UTC).isoformat(),
            "n_sections": len(parsed["sections"]),
            "n_sentences": len(sentences),
            "n_references": len(parsed["references"]),
            "title": parsed["title"],
            "doi": parsed["doi"],
            "arxiv_id": parsed["arxiv_id"],
            "authors": [author["name"] for author in parsed["authors"]],
            "quality_flags": flags,
            "selection_fallback": selection_meta["selection_fallback"],
            "selection_fallback_reason": selection_meta["selection_fallback_reason"],
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    _write_status(status_path, state)
    return {
        "document": document,
        "sentences": sentences,
        "parsed": parsed,
        "sections": section_trace,
        "entities": entities,
        "relations": predicted_relations,
        "relations_below_threshold": below_threshold if run_models else [],
        "state": state,
        "provenance": provenance,
        "metadata": metadata,
        "elapsed_seconds": state["elapsed_seconds"],
        "openalex_client": openalex_client,
        "no_openalex": no_openalex,
    }
