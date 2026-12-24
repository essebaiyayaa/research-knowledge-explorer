"""Service d'ingestion asynchrone de PDF via GROBID, prédicteurs, OpenAlex et Neo4j."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from rke.api.state import AppState
from rke.graph.loader import load_graph_directory
from rke.ingestion.enrich import enrich_document
from rke.ingestion.openalex import MissingOpenAlexKey, build_openalex_client
from rke.ingestion.pipeline import ingest_pdf


def create_ingest_job(state: AppState, filename: str) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    payload = {
        "job_id": job_id,
        "filename": filename,
        "status": "queued",
        "message": "En attente d'ingestion",
        "doc_id": None,
        "title": None,
        "state": None,
        "predictor_mode": state.predictor_mode,
        "quality_flags": [],
        "graph_counts": None,
    }
    state.set_job(job_id, payload)
    return payload


def run_ingest_job(
    state: AppState,
    job_id: str,
    pdf_path: Path,
    *,
    no_openalex: bool = False,
) -> dict[str, Any]:
    """Exécute l'ingestion complète d'un PDF puis le charge dans Neo4j."""

    job = state.get_job(job_id) or create_ingest_job(state, pdf_path.name)
    project_root = state.settings.project_root
    config = state.ingestion_config()

    try:
        job.update({"status": "ingesting", "message": "Chargement des modèles et extraction GROBID..."})
        state.set_job(job_id, job)

        ner_pred, rel_pred, pred_mode = state.ensure_predictors()
        job["predictor_mode"] = pred_mode

        try:
            openalex_client = build_openalex_client(project_root, config, no_openalex=no_openalex)
        except MissingOpenAlexKey as error:
            job.update({"status": "failed", "message": str(error)})
            state.set_job(job_id, job)
            return job

        result = ingest_pdf(
            project_root,
            pdf_path,
            config,
            ner=ner_pred,
            relations=rel_pred,
            run_models=True,
            openalex_client=openalex_client,
            no_openalex=no_openalex,
        )
        doc_state = result["state"]["state"]
        job["doc_id"] = result["document"].get("document_id")
        job["state"] = doc_state
        job["quality_flags"] = (result.get("metadata") or {}).get("quality_flags") or []

        if doc_state != "parsed":
            job.update(
                {
                    "status": doc_state,
                    "message": result["state"].get("status_message") or f"Ingestion arrêtée ({doc_state})",
                }
            )
            state.set_job(job_id, job)
            return job

        job.update({"status": "enriching", "message": "Enrichissement OpenAlex et résolution d'entités..."})
        state.set_job(job_id, job)
        enriched = enrich_document(
            project_root,
            result,
            config,
            openalex_client=openalex_client,
            no_openalex=no_openalex,
        )
        job["title"] = enriched["document"].get("title")
        package_dir = Path(enriched["package_dir"])

        job.update({"status": "loading_graph", "message": "Chargement dans Neo4j..."})
        state.set_job(job_id, job)
        load_summary = load_graph_directory(
            state.graph_client,
            package_dir,
            project_root,
            replace_existing=True,
        )
        job["graph_counts"] = load_summary["counts"]

        job.update({"status": "updating_recommender", "message": "Mise à jour de l'index de recommandation..."})
        state.set_job(job_id, job)
        state.refresh_recommender_from_neo4j()

        job.update({"status": "done", "message": "Document ingéré et indexé avec succès."})
        state.set_job(job_id, job)
        return job
    except Exception as error:
        job.update({"status": "failed", "message": str(error)})
        state.set_job(job_id, job)
        return job
