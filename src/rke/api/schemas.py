"""Schémas Pydantic de l'API REST FastAPI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    neo4j_connected: bool
    grobid_alive: bool
    grobid_url: str
    predictor_mode: str
    recommender_loaded: bool
    indexed_documents: int
    openalex_configured: bool = False


class DocumentSummary(BaseModel):
    doc_id: str
    source_doc_id: str
    split: str
    title: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    status: str
    match_method: str | None = None
    quality_flags: list[str] = Field(default_factory=list)
    entity_count: int = 0
    relation_count: int = 0


class DocumentListResponse(BaseModel):
    total: int
    items: list[DocumentSummary]


class DocumentDetail(DocumentSummary):
    status_message: str | None = None
    venue: str | None = None
    metadata_source: dict[str, str] = Field(default_factory=dict)
    grobid_reference_count: int | None = None
    openalex_referenced_works_count: int | None = None
    authors: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    concepts: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    sentence_count: int = 0


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)


class SubgraphResponse(BaseModel):
    center_id: str | None = None
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class SearchHit(BaseModel):
    id: str
    label: str
    node_type: str
    score: float
    subtitle: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class RelationEvidenceResponse(BaseModel):
    relation_id: str
    graph_label: str
    original_label: str
    symmetric: bool
    score: float | None = None
    model_name: str
    model_version: str
    is_gold: bool
    evidence_sentence: str
    page: int | None = None
    section: str | None = None
    doc_id: str
    source_doc_id: str
    doc_title: str | None = None
    head: dict[str, Any]
    tail: dict[str, Any]


class RecommendQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(hybrid|tfidf|specter2|graph)$")
    w_tfidf: float = Field(default=0.20, ge=0.0, le=1.0)
    w_specter2: float = Field(default=0.50, ge=0.0, le=1.0)
    w_graph: float = Field(default=0.30, ge=0.0, le=1.0)
    splits: list[str] | None = None
    only_with_title: bool = False


class RecommendResponse(BaseModel):
    query_doc_id: str | None = None
    query_text: str | None = None
    mode: str
    weights: dict[str, float]
    items: list[dict[str, Any]]


class IngestJobResponse(BaseModel):
    job_id: str
    filename: str
    status: str
    message: str | None = None
    doc_id: str | None = None
    title: str | None = None
    state: str | None = None
    predictor_mode: str | None = None
    quality_flags: list[str] = Field(default_factory=list)
    graph_counts: dict[str, int] | None = None
    source: str = "file"
    identifier: str | None = None
    stage_label: str | None = None
    progress: int = 0
    detail: str | None = None
    created_at: float | None = None
    updated_at: float | None = None


class IngestIdentifiersRequest(BaseModel):
    identifiers: list[str] = Field(min_length=1, max_length=20)
    no_openalex: bool = False


class CompareRequest(BaseModel):
    doc_ids: list[str] = Field(min_length=2, max_length=8)
    min_score: float = Field(default=0.5, ge=0.0, le=1.0)
    include_conjunction: bool = False
