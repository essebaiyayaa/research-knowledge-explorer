from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import rke.api.main as api_main
from rke.api.config import ApiSettings
from rke.api.state import AppState
from rke.graph.client import GraphClient
from rke.graph.config import Neo4jConfig
from rke.recommender.corpus import DocumentRecord
from rke.recommender.hybrid import HybridRecommender
from rke.recommender.specter2 import Specter2Recommender


ROOT = Path(__file__).resolve().parents[2]


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = rows or []

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class _FakeTx:
    def run(self, query: str, **params: Any) -> _FakeResult:
        if "UNWIND labels(n)" in query:
            return _FakeResult([{"label": "Document", "total": 2}, {"label": "Entity", "total": 3}])
        if "RETURN type(r) AS type" in query:
            return _FakeResult([{"type": "USED_FOR", "total": 1}])
        if "RETURN count(d) AS total" in query:
            return _FakeResult([{"total": 1}])
        if "MATCH (d:Document)" in query and "SKIP $offset LIMIT $limit" in query:
            return _FakeResult(
                [
                    {
                        "doc_id": "d1",
                        "source_doc_id": "paper1.pdf",
                        "split": "inference",
                        "title": "SciBERT Paper",
                        "year": 2024,
                        "doi": "10.1000/test",
                        "arxiv_id": "2401.00001",
                        "openalex_id": "W1",
                        "status": "done",
                        "match_method": "doi",
                        "quality_flags": [],
                        "entity_count": 2,
                        "relation_count": 1,
                    }
                ]
            )
        if "MATCH (d:Document {doc_id: $doc_id})" in query:
            if params["doc_id"] != "d1":
                return _FakeResult([])
            return _FakeResult(
                [
                    {
                        "d": {
                            "doc_id": "d1",
                            "source_doc_id": "paper1.pdf",
                            "split": "inference",
                            "title": "SciBERT Paper",
                            "year": 2024,
                            "doi": "10.1000/test",
                            "arxiv_id": "2401.00001",
                            "openalex_id": "W1",
                            "status": "done",
                            "match_method": "doi",
                            "metadata_source_json": '{"title":"both"}',
                            "quality_flags": [],
                        },
                        "sentence_count": 4,
                    }
                ]
            )
        if "MATCH (p:Person)-[:AUTHORED]->(d:Document {doc_id: $doc_id})" in query:
            return _FakeResult(
                [
                    {
                        "person_id": "A1",
                        "name": "Alice",
                        "openalex_id": "A1",
                        "orcid": None,
                        "orgs": [{"organization_id": "I1", "name": "Uni", "openalex_id": "I1"}],
                    }
                ]
            )
        if "MATCH (:Document {doc_id: $doc_id})-[:CITES]->(c:Document)" in query:
            return _FakeResult([])
        if "OPTIONAL MATCH (e)-[:INSTANCE_OF]->(c:Concept)" in query:
            return _FakeResult(
                [
                    {
                        "canonical_id": "Method:scibert",
                        "name": "SciBERT",
                        "graph_type": "Method",
                        "graph_display_type": "Method",
                        "mentions": 1,
                    }
                ]
            )
        if "MATCH (h:Entity {doc_id: $doc_id})-[r]->(t:Entity {doc_id: $doc_id})" in query:
            return _FakeResult(
                [
                    {
                        "relation_id": "ingestion/inference/d1/0#r0",
                        "head_entity_id": "ingestion/inference/d1/0#e0",
                        "head_text": "SciBERT",
                        "head_type": "Method",
                        "tail_entity_id": "ingestion/inference/d1/0#e1",
                        "tail_text": "NER",
                        "tail_type": "Task",
                        "graph_label": "USED_FOR",
                        "score": 0.96,
                        "page": 1,
                        "evidence_sentence": "We use SciBERT for NER.",
                        "model_name": "scibert-re",
                        "is_gold": False,
                    }
                ]
            )
        if "MATCH (h:Entity)-[r]->(t:Entity)" in query and "LIMIT $limit" in query:
            return _FakeResult(
                [
                    {
                        "h": {"entity_id": "e0", "text": "SciBERT", "graph_type": "Method", "graph_display_type": "Method", "doc_id": "d1", "score": 0.95, "is_gold": False},
                        "t": {"entity_id": "e1", "text": "NER", "graph_type": "Task", "graph_display_type": "Task", "doc_id": "d1", "score": 0.92, "is_gold": False},
                        "r": {"relation_id": "ingestion/inference/d1/0#r0", "score": 0.96, "page": 1, "doc_id": "d1", "evidence_sentence": "We use SciBERT for NER.", "model_name": "scibert-re", "is_gold": False, "symmetric": False},
                        "rel_type": "USED_FOR",
                    }
                ]
            )
        if "concept_fulltext" in query:
            return _FakeResult(
                [{"id": "Method:scibert", "label": "SciBERT", "gtype": "Method", "dtype": "Method", "score": 2.4}]
            )
        if "document_fulltext" in query:
            return _FakeResult([])
        if "MATCH (e:Entity)" in query and "toLower(e.text)" in query:
            return _FakeResult([])
        if "MATCH (p:Person)" in query and "toLower(p.name)" in query:
            return _FakeResult([])
        if "MATCH (d:Document {doc_id: $id}) RETURN d" in query:
            return _FakeResult(
                [
                    {
                        "d": {
                            "doc_id": "d1",
                            "source_doc_id": "paper1.pdf",
                            "title": "SciBERT Paper",
                            "split": "inference",
                            "year": 2024,
                            "status": "done",
                        }
                    }
                ]
            )
        if "MATCH (p:Person)-[r:AUTHORED]->(d:Document {doc_id: $id})" in query:
            return _FakeResult([{"p": {"person_id": "A1", "name": "Alice", "openalex_id": "A1"}, "r": {}}])
        if "MATCH (d:Document {doc_id: $id})-[r:CITES]->(c:Document)" in query:
            return _FakeResult([])
        if "MATCH (h:Entity {doc_id: $id})-[r]->(t:Entity {doc_id: $id})" in query:
            return _FakeResult(
                [
                    {
                        "h": {"entity_id": "e0", "text": "SciBERT", "graph_type": "Method", "graph_display_type": "Method", "doc_id": "d1"},
                        "t": {"entity_id": "e1", "text": "NER", "graph_type": "Task", "graph_display_type": "Task", "doc_id": "d1"},
                        "r": {"relation_id": "r0", "score": 0.96, "page": 1, "doc_id": "d1"},
                        "rel_type": "USED_FOR",
                    }
                ]
            )
        if "MATCH (h:Entity)-[r {relation_id: $relation_id}]->(t:Entity)" in query:
            if params["relation_id"] != "ingestion/inference/d1/0#r0":
                return _FakeResult([])
            return _FakeResult(
                [
                    {
                        "h": {"entity_id": "e0", "text": "SciBERT", "graph_type": "Method", "graph_display_type": "Method", "canonical_id": "Method:scibert", "doc_id": "d1"},
                        "t": {"entity_id": "e1", "text": "NER", "graph_type": "Task", "graph_display_type": "Task", "canonical_id": "Task:ner", "doc_id": "d1"},
                        "r": {
                            "relation_id": "ingestion/inference/d1/0#r0",
                            "original_label": "USED-FOR",
                            "symmetric": False,
                            "score": 0.96,
                            "model_name": "scibert-re",
                            "model_version": "scibert-mlp_seed42",
                            "is_gold": False,
                            "evidence_sentence": "We use SciBERT for NER.",
                            "page": 1,
                            "doc_id": "d1",
                            "source_doc_id": "paper1.pdf",
                        },
                        "rel_type": "USED_FOR",
                        "doc_title": "SciBERT Paper",
                        "section": "abstract",
                    }
                ]
            )
        return _FakeResult([])


class _FakeSession:
    def execute_read(self, fn):
        return fn(_FakeTx())

    def execute_write(self, fn):
        return fn(_FakeTx())

    def close(self) -> None:
        return None


class _FakeDriver:
    def verify_connectivity(self) -> None:
        return None

    def session(self, database: str | None = None) -> _FakeSession:
        return _FakeSession()

    def close(self) -> None:
        return None


def _toy_embed_fn(texts):
    return np.asarray(
        [[1.0 + t.lower().count("scibert"), 1.0 + t.lower().count("graph"), 0.5] for t in texts],
        dtype=np.float32,
    )


def _build_test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api_main, "_check_grobid_alive", lambda _url: True)
    docs = [
        DocumentRecord(
            doc_id="d1",
            source_doc_id="paper1.pdf",
            split="inference",
            title="SciBERT Paper",
            year=2024,
            text="We use SciBERT for named entity recognition.",
            concepts={"Method:scibert": {"canonical_id": "Method:scibert", "name": "SciBERT", "normalized_name": "scibert", "graph_type": "Method", "graph_display_type": "Method", "count": 1}},
        ),
        DocumentRecord(
            doc_id="d2",
            source_doc_id="paper2.pdf",
            split="inference",
            title="SciBERT Graph Paper",
            year=2023,
            text="SciBERT extraction builds a scientific knowledge graph.",
            concepts={"Method:scibert": {"canonical_id": "Method:scibert", "name": "SciBERT", "normalized_name": "scibert", "graph_type": "Method", "graph_display_type": "Method", "count": 1}},
        ),
    ]
    rec = HybridRecommender(specter2=Specter2Recommender(embed_fn=_toy_embed_fn)).fit(docs)
    settings = ApiSettings(
        project_root=ROOT,
        neo4j=Neo4jConfig(),
        recommender_index_dir=tmp_path / "rec",
        dl_model_dir=tmp_path / "missing_dl",
        upload_dir=tmp_path / "uploads",
        grobid_url_override="http://localhost:8070",
        cors_origins=("http://localhost:5173",),
    )
    state = AppState(
        settings=settings,
        graph_client=GraphClient(Neo4jConfig(), driver=_FakeDriver()),
        recommender=rec,
        predictor_mode="scibert:scibert-mlp_seed42",
    )
    return TestClient(api_main.create_app(state))


def test_health_stats_documents_and_graph_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["neo4j_connected"] is True
    assert health.json()["grobid_alive"] is True
    assert health.json()["indexed_documents"] == 2

    assert client.get("/api/stats").json()["nodes"]["Document"] == 2
    assert client.get("/api/documents").json()["total"] == 1
    assert client.get("/api/documents/d1").json()["authors"][0]["name"] == "Alice"
    assert client.get("/api/documents/missing").status_code == 404

    overview = client.get("/api/graph/overview").json()
    assert len(overview["nodes"]) == 2
    assert overview["edges"][0]["label"] == "USED_FOR"

    search = client.get("/api/graph/search?q=SciBERT").json()
    assert search["hits"][0]["id"] == "Method:scibert"

    neighbors = client.get("/api/graph/neighbors?node_id=d1").json()
    assert neighbors["center_id"] == "d1"
    assert any(edge["label"] == "AUTHORED" for edge in neighbors["edges"])

    ev = client.get("/api/relations/evidence", params={"relation_id": "ingestion/inference/d1/0#r0"})
    assert ev.status_code == 200
    assert ev.json()["evidence_sentence"] == "We use SciBERT for NER."
    assert client.get("/api/relations/evidence", params={"relation_id": "missing"}).status_code == 404


def test_recommend_and_ingest_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)

    rec_doc = client.get("/api/recommend/d1?k=1")
    assert rec_doc.status_code == 200
    assert rec_doc.json()["items"][0]["doc_id"] == "d2"
    assert client.get("/api/recommend/unknown").status_code == 404

    rec_q = client.post("/api/recommend/query", json={"query": "SciBERT NER", "k": 2})
    assert rec_q.status_code == 200
    assert len(rec_q.json()["items"]) == 2

    bad_ext = client.post("/api/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400

    monkeypatch.setattr(
        api_main,
        "run_ingest_job",
        lambda state, job_id, pdf_path, no_openalex=False: state.set_job(
            job_id,
            {
                "job_id": job_id,
                "filename": pdf_path.name,
                "status": "done",
                "message": "ok",
                "doc_id": "d_new",
                "title": "New Paper",
                "state": "parsed",
                "predictor_mode": state.predictor_mode,
                "quality_flags": [],
                "graph_counts": {"documents": 1},
            },
        ),
    )
    ok_upload = client.post(
        "/api/ingest",
        files={"file": ("sample.pdf", b"%PDF-1.4\n...", "application/pdf")},
        data={"no_openalex": "true"},
    )
    assert ok_upload.status_code == 200
    job_id = ok_upload.json()["job_id"]
    status_resp = client.get(f"/api/ingest/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "done"
    assert client.get("/api/ingest/nonexistent").status_code == 404
