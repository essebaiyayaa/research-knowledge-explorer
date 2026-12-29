"""Background PDF ingestion: download (optional), GROBID, NER and RE models, OpenAlex, Neo4j.

Jobs run one at a time (a module-level lock), so several uploads queue up
instead of competing for the CPU and the models. Each job reports a stage and a
0–100 progress value; entity and relation extraction report progress sentence
by sentence.
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

from rke.api.state import AppState
from rke.graph.loader import load_graph_directory
from rke.ingestion.enrich import enrich_document
from rke.ingestion.openalex import MissingOpenAlexKey, build_openalex_client
from rke.ingestion.pipeline import ingest_pdf

_RUN_LOCK = threading.Lock()

# stage -> (progress when the stage starts, label shown to the user)
STAGES: dict[str, tuple[int, str]] = {
    "queued": (0, "Waiting in queue"),
    "downloading": (2, "Downloading the PDF"),
    "parsing": (10, "Reading the PDF (GROBID)"),
    "entities": (30, "Finding scientific terms"),
    "relations": (55, "Finding relations between terms"),
    "enriching": (82, "Looking up authors and citations"),
    "loading_graph": (90, "Adding to the knowledge graph"),
    "updating_recommender": (95, "Updating recommendations"),
    "done": (100, "Done"),
    "failed": (100, "Failed"),
}


def _now() -> float:
    return round(time.time(), 3)


def create_ingest_job(
    state: AppState,
    filename: str,
    *,
    source: str = "file",
    identifier: str | None = None,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    payload = {
        "job_id": job_id,
        "filename": filename,
        "source": source,
        "identifier": identifier,
        "status": "queued",
        "stage_label": STAGES["queued"][1],
        "message": "Waiting for earlier papers to finish",
        "progress": 0,
        "detail": None,
        "doc_id": None,
        "title": None,
        "state": None,
        "predictor_mode": state.predictor_mode,
        "quality_flags": [],
        "graph_counts": None,
        "created_at": _now(),
        "updated_at": _now(),
    }
    state.set_job(job_id, payload)
    return payload


def _update(state: AppState, job: dict[str, Any], stage: str | None = None, **fields: Any) -> None:
    if stage is not None:
        start, label = STAGES.get(stage, (job.get("progress", 0), stage))
        job["status"] = stage
        job["stage_label"] = label
        job["progress"] = max(int(job.get("progress") or 0), start)
        job.setdefault("detail", None)
        if "detail" not in fields:
            job["detail"] = None
    job.update(fields)
    job["updated_at"] = _now()
    state.set_job(job["job_id"], job)


class _ProgressNer:
    """Wraps a NER predictor to report progress chunk by chunk (same output)."""

    def __init__(self, inner: Any, report: Callable[[int, int], None], chunk: int = 8) -> None:
        self._inner = inner
        self._report = report
        self._chunk = chunk

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def predict(self, sentences: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        sentences = list(sentences)
        total = len(sentences)
        out: list[dict[str, Any]] = []
        self._report(0, total)
        for start in range(0, total, self._chunk):
            out.extend(self._inner.predict(sentences[start:start + self._chunk]))
            self._report(min(start + self._chunk, total), total)
        return out


class _ProgressRelations:
    """Wraps a relation predictor to report progress sentence by sentence."""

    def __init__(self, inner: Any, total: int, report: Callable[[int, int], None]) -> None:
        self._inner = inner
        self._total = total
        self._done = 0
        self._report = report

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def predict(self, sentence: dict[str, Any], entities: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        result = self._inner.predict(sentence, entities)
        self._done += 1
        self._report(self._done, self._total)
        return result


def run_ingest_job(
    state: AppState,
    job_id: str,
    pdf_path: Path,
    *,
    no_openalex: bool = False,
) -> dict[str, Any]:
    """Full ingestion of one PDF, then load it into Neo4j and refresh recommendations."""

    job = state.get_job(job_id) or create_ingest_job(state, pdf_path.name)
    with _RUN_LOCK:
        return _run_locked(state, job, pdf_path, no_openalex=no_openalex)


def run_identifier_job(
    state: AppState,
    job_id: str,
    identifier: str,
    *,
    no_openalex: bool = False,
) -> dict[str, Any]:
    """Resolve an arXiv ID / DOI / OpenAlex ID / link to an open-access PDF, then ingest it."""

    from rke.api.paper_fetch import PaperFetchError, download_pdf, parse_identifier, resolve_paper
    from rke.ingestion.secrets import load_openalex_key

    job = state.get_job(job_id) or create_ingest_job(state, identifier, source="identifier", identifier=identifier)
    with _RUN_LOCK:
        try:
            _update(state, job, "downloading", message="Looking up the paper")
            parsed = parse_identifier(identifier)
            config = state.ingestion_config()
            resolved = resolve_paper(
                parsed,
                openalex_url=str(config.get("openalex_url") or "https://api.openalex.org"),
                api_key=load_openalex_key(state.settings.project_root / ".env"),
            )
            if resolved.title:
                job["title"] = resolved.title
            _update(state, job, message=f"Downloading {parsed.display}")

            def _on_bytes(done: int, total: int | None) -> None:
                if total:
                    pct = 2 + int(8 * done / total)
                    _update(state, job, progress=pct, detail=f"{done // 1024} of {total // 1024} KB")
                else:
                    _update(state, job, detail=f"{done // 1024} KB")

            max_bytes = int(config.get("max_pdf_bytes", 20 * 1024 * 1024))
            pdf_path = download_pdf(
                resolved,
                state.settings.upload_dir / f"id_{uuid.uuid4().hex[:8]}",
                max_bytes=max_bytes,
                on_progress=_on_bytes,
            )
            job["filename"] = parsed.display
        except PaperFetchError as error:
            _update(state, job, "failed", message=str(error), progress=100)
            return job
        except Exception as error:  # network or unexpected failure
            _update(state, job, "failed", message=f"Download failed: {error}", progress=100)
            return job
        return _run_locked(state, job, pdf_path, no_openalex=no_openalex)


def _run_locked(state: AppState, job: dict[str, Any], pdf_path: Path, *, no_openalex: bool) -> dict[str, Any]:
    project_root = state.settings.project_root
    config = state.ingestion_config()
    try:
        _update(state, job, "parsing", message="Extracting text and sections from the PDF")

        ner_pred, rel_pred, pred_mode = state.ensure_predictors()
        job["predictor_mode"] = pred_mode

        try:
            openalex_client = build_openalex_client(project_root, config, no_openalex=no_openalex)
        except MissingOpenAlexKey:
            _update(
                state, job, "failed", progress=100,
                message="No OpenAlex API key is configured. Turn off “Look up authors and citations” and try again.",
            )
            return job

        def _ner_progress(done: int, total: int) -> None:
            if job["status"] != "entities":
                _update(state, job, "entities", message="Running the entity model on each sentence")
            span = STAGES["relations"][0] - STAGES["entities"][0]
            pct = STAGES["entities"][0] + int(span * done / max(total, 1))
            _update(state, job, progress=pct, detail=f"Sentence {done} of {total}")

        def _re_progress(done: int, total: int) -> None:
            if job["status"] != "relations":
                _update(state, job, "relations", message="Running the relation model on each sentence")
            span = STAGES["enriching"][0] - 2 - STAGES["relations"][0]
            pct = STAGES["relations"][0] + int(span * done / max(total, 1))
            _update(state, job, progress=pct, detail=f"Sentence {done} of {total}")

        sentence_total = {"n": 0}

        def _ner_and_count(done: int, total: int) -> None:
            sentence_total["n"] = total
            _ner_progress(done, total)

        ner_wrapped = _ProgressNer(ner_pred, _ner_and_count)
        rel_wrapped = _LazyTotalRelations(rel_pred, sentence_total, _re_progress)

        result = ingest_pdf(
            project_root,
            pdf_path,
            config,
            ner=ner_wrapped,
            relations=rel_wrapped,
            run_models=True,
            openalex_client=openalex_client,
            no_openalex=no_openalex,
        )
        doc_state = result["state"]["state"]
        job["doc_id"] = result["document"].get("document_id")
        job["state"] = doc_state
        job["quality_flags"] = (result.get("metadata") or {}).get("quality_flags") or []
        if result["document"].get("title") and not job.get("title"):
            job["title"] = result["document"].get("title")

        if doc_state != "parsed":
            reason = result["state"].get("status_message") or f"Ingestion stopped ({doc_state})"
            if doc_state == "scanned_suspected":
                reason = "This PDF looks like a scanned image without a text layer, so it cannot be read."
            _update(state, job, "failed", progress=100, message=reason)
            return job

        _update(state, job, "enriching", message="Matching authors, affiliations and references")
        enriched = enrich_document(
            project_root,
            result,
            config,
            openalex_client=openalex_client,
            no_openalex=no_openalex,
        )
        job["title"] = enriched["document"].get("title") or job.get("title")
        package_dir = Path(enriched["package_dir"])

        _update(state, job, "loading_graph", message="Writing concepts and relations to the graph")
        load_summary = load_graph_directory(
            state.graph_client,
            package_dir,
            project_root,
            replace_existing=True,
        )
        job["graph_counts"] = load_summary["counts"]

        _update(state, job, "updating_recommender", message="Re-indexing papers for recommendations")
        state.refresh_recommender_from_neo4j()

        _update(state, job, "done", progress=100, message="Paper added to the knowledge graph.")
        return job
    except Exception as error:
        _update(state, job, "failed", progress=100, message=f"Ingestion failed: {error}")
        return job


class _LazyTotalRelations(_ProgressRelations):
    """Relation wrapper whose sentence total is only known once NER has run."""

    def __init__(self, inner: Any, total_ref: dict[str, int], report: Callable[[int, int], None]) -> None:
        super().__init__(inner, 0, report)
        self._total_ref = total_ref

    def predict(self, sentence: dict[str, Any], entities: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        self._total = self._total_ref.get("n") or self._total
        return super().predict(sentence, entities)
