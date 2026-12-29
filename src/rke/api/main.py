"""Application FastAPI exposant le graphe Neo4j, le recommandeur hybride et l'ingestion PDF."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from rke.api.config import ApiSettings
from rke.api.graph_queries import (
    get_document_detail,
    get_graph_overview,
    get_neighbors,
    get_relation_evidence,
    list_documents,
    search_graph,
)
from rke.api.explore import (
    compare_papers,
    get_concept_detail,
    get_explore_overview,
    get_paper_graph,
    get_relation_instances,
    search_explorer,
)
from rke.api.ingest_service import create_ingest_job, run_identifier_job, run_ingest_job
from rke.api.schemas import (
    CompareRequest,
    DocumentDetail,
    IngestIdentifiersRequest,
    DocumentListResponse,
    HealthResponse,
    IngestJobResponse,
    RecommendQueryRequest,
    RecommendResponse,
    RelationEvidenceResponse,
    SearchResponse,
    SubgraphResponse,
)
from rke.api.state import AppState


def _check_grobid_alive(grobid_url: str, timeout: float = 2.0) -> bool:
    try:
        resp = httpx.get(f"{grobid_url.rstrip('/')}/api/isalive", timeout=timeout)
        return resp.status_code == 200 and resp.text.strip().lower() == "true"
    except Exception:
        return False


def _openalex_configured(state: AppState) -> bool:
    try:
        from rke.ingestion.secrets import load_openalex_key

        return bool(load_openalex_key(state.settings.project_root / ".env"))
    except Exception:
        return False


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [part.strip() for part in value.split(",") if part.strip()]
    return items or None


def create_app(state: AppState | None = None) -> FastAPI:
    """Construit l'instance FastAPI avec état injectable pour les tests."""

    owns_state = state is None
    app_state = state or AppState(ApiSettings.from_env())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            app_state.get_recommender()
            if app_state.settings.eager_load_models:
                app_state.ensure_predictors()
        except Exception:
            pass
        yield
        if owns_state:
            app_state.close()

    app = FastAPI(
        title="Research Knowledge Explorer API",
        version="0.1.0",
        description="API REST pour l'exploration de graphes scientifiques Neo4j, la recommandation hybride et l'ingestion PDF.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_state.settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        neo4j_ok = False
        try:
            app_state.graph_client.verify_connectivity()
            neo4j_ok = True
        except Exception:
            neo4j_ok = False

        cfg = app_state.ingestion_config()
        grobid_url = str(cfg["grobid_url"])
        grobid_ok = _check_grobid_alive(grobid_url)
        rec = app_state.get_recommender()
        return HealthResponse(
            status="ok" if neo4j_ok else "degraded",
            neo4j_connected=neo4j_ok,
            grobid_alive=grobid_ok,
            grobid_url=grobid_url,
            predictor_mode=app_state.predictor_mode,
            recommender_loaded=rec is not None,
            indexed_documents=len(rec.docs) if rec is not None else 0,
            openalex_configured=_openalex_configured(app_state),
        )

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        try:
            return app_state.graph_client.get_stats()
        except Exception as error:
            raise HTTPException(status_code=503, detail=f"Neo4j indisponible : {error}") from error

    @app.get("/api/documents", response_model=DocumentListResponse)
    def api_list_documents(
        split: str | None = None,
        status: str | None = None,
        q: str | None = None,
        include_external: bool = False,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return list_documents(
            app_state.graph_client,
            split=split,
            status=status,
            q=q,
            include_external=include_external,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/documents/{doc_id}", response_model=DocumentDetail)
    def api_document_detail(doc_id: str) -> dict[str, Any]:
        detail = get_document_detail(app_state.graph_client, doc_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Document introuvable : {doc_id}")
        return detail

    @app.get("/api/graph/overview", response_model=SubgraphResponse)
    def api_graph_overview(
        limit: int = Query(default=80, ge=1, le=500),
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        split: str | None = None,
    ) -> dict[str, Any]:
        return get_graph_overview(app_state.graph_client, limit=limit, min_score=min_score, split=split)

    @app.get("/api/graph/search", response_model=SearchResponse)
    def api_graph_search(
        q: str = Query(..., min_length=1),
        node_type: str | None = None,
        limit: int = Query(default=25, ge=1, le=100),
    ) -> dict[str, Any]:
        return search_graph(app_state.graph_client, q, node_type=node_type, limit=limit)

    @app.get("/api/graph/neighbors", response_model=SubgraphResponse)
    def api_graph_neighbors_query(
        node_id: str = Query(..., min_length=1),
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        entity_types: str | None = None,
        relation_labels: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        types_list = [t.strip() for t in entity_types.split(",") if t.strip()] if entity_types else None
        rels_list = [r.strip() for r in relation_labels.split(",") if r.strip()] if relation_labels else None
        return get_neighbors(
            app_state.graph_client,
            node_id,
            min_score=min_score,
            entity_types=types_list,
            relation_labels=rels_list,
            limit=limit,
        )

    @app.get("/api/graph/neighbors/{node_id:path}", response_model=SubgraphResponse)
    def api_graph_neighbors_path(
        node_id: str,
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        entity_types: str | None = None,
        relation_labels: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        return api_graph_neighbors_query(
            node_id=node_id,
            min_score=min_score,
            entity_types=entity_types,
            relation_labels=relation_labels,
            limit=limit,
        )

    @app.get("/api/relations/evidence", response_model=RelationEvidenceResponse)
    def api_relation_evidence_query(relation_id: str = Query(..., min_length=1)) -> dict[str, Any]:
        evidence = get_relation_evidence(app_state.graph_client, relation_id)
        if evidence is None:
            raise HTTPException(status_code=404, detail=f"Relation introuvable : {relation_id}")
        return evidence

    @app.get("/api/relations/{relation_id:path}/evidence", response_model=RelationEvidenceResponse)
    def api_relation_evidence_path(relation_id: str) -> dict[str, Any]:
        return api_relation_evidence_query(relation_id=relation_id)

    @app.get("/api/recommend/{doc_id}", response_model=RecommendResponse)
    def api_recommend_doc(
        doc_id: str,
        k: int = Query(default=5, ge=1, le=50),
        mode: str = Query(default="hybrid", pattern="^(hybrid|tfidf|specter2|graph)$"),
        w_tfidf: float = Query(default=0.20, ge=0.0, le=1.0),
        w_specter2: float = Query(default=0.50, ge=0.0, le=1.0),
        w_graph: float = Query(default=0.30, ge=0.0, le=1.0),
        splits: str | None = None,
        only_with_title: bool = False,
    ) -> RecommendResponse:
        rec = app_state.get_recommender()
        if rec is None:
            raise HTTPException(
                status_code=503,
                detail="Index de recommandation indisponible. Lancez `build-recommender`.",
            )
        split_list = [s.strip() for s in splits.split(",") if s.strip()] if splits else None
        try:
            items = rec.recommend_for_document(
                doc_id,
                top_k=k,
                mode=mode,
                weights=(w_tfidf, w_specter2, w_graph),
                splits=split_list,
                only_with_title=only_with_title,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return RecommendResponse(
            query_doc_id=doc_id,
            mode=mode,
            weights={"tfidf": w_tfidf, "specter2": w_specter2, "graph": w_graph},
            items=items,
        )

    @app.post("/api/recommend/query", response_model=RecommendResponse)
    def api_recommend_query(payload: RecommendQueryRequest) -> RecommendResponse:
        rec = app_state.get_recommender()
        if rec is None:
            raise HTTPException(
                status_code=503,
                detail="Index de recommandation indisponible. Lancez `build-recommender`.",
            )
        items = rec.recommend_for_query(
            payload.query,
            top_k=payload.k,
            mode=payload.mode,
            weights=(payload.w_tfidf, payload.w_specter2, payload.w_graph),
            splits=payload.splits,
            only_with_title=payload.only_with_title,
        )
        return RecommendResponse(
            query_text=payload.query,
            mode=payload.mode,
            weights={"tfidf": payload.w_tfidf, "specter2": payload.w_specter2, "graph": payload.w_graph},
            items=items,
        )

    async def _accept_pdf(file: UploadFile) -> tuple[str, bytes]:
        filename = Path(file.filename or "upload.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"“{filename}” is not a PDF. Only .pdf files are accepted.")
        cfg = app_state.ingestion_config()
        max_bytes = int(cfg.get("max_pdf_bytes", 20971520))
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"“{filename}” is empty.")
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"“{filename}” is larger than the {max_bytes // (1024 * 1024)} MB limit.",
            )
        if not content.lstrip()[:5].startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail=f"“{filename}” is not a valid PDF file.")
        return filename, content

    def _queue_pdf(background_tasks: BackgroundTasks, filename: str, content: bytes, no_openalex: bool) -> dict[str, Any]:
        app_state.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        target_path = app_state.settings.upload_dir / safe_name
        target_path.write_bytes(content)
        job = create_ingest_job(app_state, filename)
        background_tasks.add_task(run_ingest_job, app_state, job["job_id"], target_path, no_openalex=no_openalex)
        return job

    @app.post("/api/ingest", response_model=IngestJobResponse)
    async def api_ingest_pdf(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        no_openalex: bool = Form(default=False),
    ) -> IngestJobResponse:
        filename, content = await _accept_pdf(file)
        return IngestJobResponse(**_queue_pdf(background_tasks, filename, content, no_openalex))

    @app.post("/api/ingest/batch", response_model=list[IngestJobResponse])
    async def api_ingest_batch(
        background_tasks: BackgroundTasks,
        files: list[UploadFile] = File(...),
        no_openalex: bool = Form(default=False),
    ) -> list[IngestJobResponse]:
        if len(files) > 20:
            raise HTTPException(status_code=400, detail="At most 20 PDFs can be added at once.")
        accepted = [await _accept_pdf(file) for file in files]
        return [IngestJobResponse(**_queue_pdf(background_tasks, name, data, no_openalex)) for name, data in accepted]

    @app.post("/api/ingest/ids", response_model=list[IngestJobResponse])
    def api_ingest_identifiers(payload: IngestIdentifiersRequest, background_tasks: BackgroundTasks) -> list[IngestJobResponse]:
        from rke.api.paper_fetch import PaperFetchError, parse_identifier

        cleaned = [item.strip() for item in payload.identifiers if item.strip()]
        problems = []
        for item in cleaned:
            try:
                parse_identifier(item)
            except PaperFetchError as error:
                problems.append(str(error))
        if problems:
            raise HTTPException(status_code=400, detail=" ".join(problems))
        jobs = []
        for item in cleaned:
            job = create_ingest_job(app_state, item, source="identifier", identifier=item)
            background_tasks.add_task(run_identifier_job, app_state, job["job_id"], item, no_openalex=payload.no_openalex)
            jobs.append(IngestJobResponse(**job))
        return jobs

    @app.get("/api/ingest/jobs", response_model=list[IngestJobResponse])
    def api_ingest_jobs() -> list[IngestJobResponse]:
        jobs = sorted(app_state.jobs.values(), key=lambda j: j.get("created_at") or 0, reverse=True)
        return [IngestJobResponse(**job) for job in jobs]

    # ---- Concept-level explorer -------------------------------------------------------

    @app.get("/api/explore/overview")
    def api_explore_overview(
        scope: str = Query(default="uploaded", pattern="^(uploaded|benchmark|all)$"),
        max_concepts: int = Query(default=45, ge=5, le=150),
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        relations: str | None = None,
        include_conjunction: bool = False,
        concept_types: str | None = None,
    ) -> dict[str, Any]:
        return get_explore_overview(
            app_state.graph_client,
            scope=scope,
            max_concepts=max_concepts,
            min_score=min_score,
            relations=_split_csv(relations),
            include_conjunction=include_conjunction,
            concept_types=_split_csv(concept_types),
        )

    @app.get("/api/explore/concept")
    def api_explore_concept(
        concept_id: str = Query(..., min_length=1),
        scope: str = Query(default="all", pattern="^(uploaded|benchmark|all)$"),
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        relations: str | None = None,
        include_conjunction: bool = False,
    ) -> dict[str, Any]:
        detail = get_concept_detail(
            app_state.graph_client,
            concept_id,
            scope=scope,
            min_score=min_score,
            relations=_split_csv(relations),
            include_conjunction=include_conjunction,
        )
        if detail is None:
            raise HTTPException(status_code=404, detail="Concept not found.")
        return detail

    @app.get("/api/explore/relation")
    def api_explore_relation(
        source: str = Query(..., min_length=1),
        target: str = Query(..., min_length=1),
        relation: str = Query(..., min_length=1),
        scope: str = Query(default="all", pattern="^(uploaded|benchmark|all)$"),
        min_score: float = Query(default=0.0, ge=0.0, le=1.0),
        papers: str | None = None,
    ) -> dict[str, Any]:
        return get_relation_instances(
            app_state.graph_client,
            source=source,
            target=target,
            relation=relation,
            scope=scope,
            min_score=min_score,
            paper_ids=_split_csv(papers),
        )

    @app.get("/api/explore/paper")
    def api_explore_paper(
        doc_id: str = Query(..., min_length=1),
        min_score: float = Query(default=0.5, ge=0.0, le=1.0),
        relations: str | None = None,
        include_conjunction: bool = False,
    ) -> dict[str, Any]:
        graph = get_paper_graph(
            app_state.graph_client,
            doc_id,
            min_score=min_score,
            relations=_split_csv(relations),
            include_conjunction=include_conjunction,
        )
        if graph is None:
            raise HTTPException(status_code=404, detail="Paper not found.")
        return graph

    @app.get("/api/explore/search")
    def api_explore_search(q: str = Query(..., min_length=1), limit: int = Query(default=12, ge=1, le=50)) -> dict[str, Any]:
        return search_explorer(app_state.graph_client, q, limit=limit)

    @app.post("/api/compare")
    def api_compare(payload: CompareRequest) -> dict[str, Any]:
        return compare_papers(
            app_state.graph_client,
            payload.doc_ids,
            min_score=payload.min_score,
            include_conjunction=payload.include_conjunction,
            recommender=app_state.get_recommender(),
        )

    @app.get("/api/ingest/{job_id}", response_model=IngestJobResponse)
    def api_ingest_status(job_id: str) -> IngestJobResponse:
        job = app_state.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job d'ingestion introuvable : {job_id}")
        return IngestJobResponse(**job)

    return app


app = create_app()
