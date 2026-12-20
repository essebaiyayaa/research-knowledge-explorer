"""Pipeline d'ingestion PDF : GROBID, TEI, phrases, baselines."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from rke.evaluation.io import sha256, write_jsonl
from rke.inference.predictors import NerPredictor, RelationPredictor
from rke.ingestion.defaults import load_scierc_baselines
from rke.ingestion.grobid import GrobidClient, GrobidError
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


def ingest_pdf(
    project: Path,
    pdf_path: Path,
    config: dict[str, Any],
    *,
    client: GrobidClient | None = None,
    ner: NerPredictor | None = None,
    relations: RelationPredictor | None = None,
    run_models: bool = True,
) -> dict[str, Any]:
    """Ingère un PDF et écrit les sorties intermédiaires, sans doublon de phrase."""

    started = time.perf_counter()
    pdf_path = pdf_path.resolve()
    digest = sha256(pdf_path)
    doc_id = digest
    source_doc_id = pdf_path.name
    interim = project / "data" / "interim" / "ingestion"
    status_path = interim / "status.jsonl"
    document_dir = interim / doc_id
    parser = TeiParser()
    grobid = client or GrobidClient(
        str(config["grobid_url"]),
        interim / "cache",
        interim / "tei",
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

    selected = parser.select_sections(parsed["sections"], str(config["section_mode"]))
    sentences: list[dict[str, Any]] = []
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
        "authors": parsed["authors"],
        "citations": parsed["references"],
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
    (document_dir / "sections.json").write_text(json.dumps(section_trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "pdf_sha256": digest,
        "grobid_version": grobid_version,
        "tei_path": str(processed["tei_path"]),
        "from_cache": processed["from_cache"],
        "section_mode": config["section_mode"],
    }
    (document_dir / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    entities: list[dict[str, Any]] = []
    predicted_relations: list[dict[str, Any]] = []
    if run_models:
        loaded_ner, loaded_re = (None, None)
        if ner is None or relations is None:
            loaded_ner, loaded_re = load_scierc_baselines(project)
        ner_predictor = ner or loaded_ner
        relation_predictor = relations or loaded_re
        entities = ner_predictor.predict(sentences)
        by_sentence: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entity in entities:
            by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
        min_score = float(config.get("relation_min_score", 0.5))
        for sentence in sentences:
            predicted = relation_predictor.predict(
                sentence, by_sentence.get((sentence["doc_id"], sentence["sentence_id"]), [])
            )
            predicted_relations.extend(row for row in predicted if float(row["score"]) >= min_score)
        if len(entities) < 3:
            print("Few scientific entities found")
        write_jsonl(document_dir / "entities.jsonl", entities)
        write_jsonl(document_dir / "relations.jsonl", predicted_relations)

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
            "authors": [author["name"] for author in parsed["authors"]],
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
        "state": state,
        "provenance": provenance,
        "elapsed_seconds": state["elapsed_seconds"],
    }
