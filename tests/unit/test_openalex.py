"""Tests OpenAlex simulés, étiquetés synthétiques."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rke.ingestion.filtering import filter_for_graph
from rke.ingestion.names import normalize_entity_name
from rke.ingestion.openalex import MissingOpenAlexKey, OpenAlexClient, OpenAlexError, build_openalex_client
from rke.ingestion.package import write_document_package
from rke.ingestion.resolution import canonical_id, resolve_mentions
from rke.ingestion.resolve import resolve_document_sync
from rke.ingestion.secrets import url_without_secret


ROOT = Path(__file__).resolve().parents[2]


def _work(**overrides):
    payload = {
        "id": "https://openalex.org/W111",
        "doi": "https://doi.org/10.1000/synthetic.doi",
        "ids": {"arxiv": "https://arxiv.org/abs/1234.56789"},
        "display_name": "Synthetic Title Match Paper",
        "publication_year": 2020,
        "authorships": [
            {
                "raw_author_name": "Ada Lovelace",
                "author": {"id": "https://openalex.org/A1", "display_name": "Ada Lovelace", "orcid": None},
                "institutions": [{"id": "https://openalex.org/I1", "display_name": "Analytical Engine Lab"}],
            }
        ],
        "referenced_works": ["https://openalex.org/W999"],
        "referenced_works_count": 1,
    }
    payload.update(overrides)
    return payload


class _ScriptedTransport(httpx.BaseTransport):
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        if not self.script:
            raise AssertionError("requete OpenAlex inattendue")
        status, body = self.script.pop(0)
        return httpx.Response(status, json=body, request=request)


def _client(tmp_path: Path, transport: _ScriptedTransport, **kwargs) -> OpenAlexClient:
    return OpenAlexClient(
        "https://api.openalex.org",
        tmp_path / kwargs.pop("cache_name", "cache"),
        api_key="synthetic-key",
        sync_transport=transport,
        requests_per_second=0,
        **kwargs,
    )


def test_match_by_doi_arxiv_title_and_unresolved(tmp_path: Path) -> None:
    transport = _ScriptedTransport(
        [
            (200, _work()),
            (200, _work(id="https://openalex.org/W222")),
            (200, {"results": [_work()]}),
            (200, {"results": [_work(display_name="Other Paper", authorships=[{"raw_author_name": "Someone Else", "author": {"display_name": "Someone Else"}, "institutions": []}])]}),
        ]
    )
    client = _client(tmp_path, transport)
    doi = resolve_document_sync(client, {"doi": "10.1000/synthetic.doi", "arxiv_id": None, "title": "Synthetic Title Match Paper", "authors": [{"name": "Ada Lovelace"}], "references": []})
    assert doi["match_method"] == "doi"
    arxiv = resolve_document_sync(client, {"doi": None, "arxiv_id": "1234.56789", "title": "Synthetic Title Match Paper", "authors": [{"name": "Ada Lovelace"}], "references": []})
    assert arxiv["match_method"] == "arxiv"
    title_ok = resolve_document_sync(client, {"doi": None, "arxiv_id": None, "title": "Synthetic Title Match Paper", "authors": [{"name": "Ada Lovelace"}], "references": []})
    assert title_ok["match_method"] == "title"
    title_no = resolve_document_sync(client, {"doi": None, "arxiv_id": None, "title": "Ambiguous Synthetic Paper", "authors": [{"name": "Ada Lovelace"}], "references": []})
    assert title_no["match_method"] == "unresolved"
    missing = resolve_document_sync(client, {"doi": None, "arxiv_id": None, "title": None, "authors": [], "references": []})
    assert missing["match_method"] == "unresolved"


def test_retry_429_then_success_and_409_generic(tmp_path: Path) -> None:
    transport = _ScriptedTransport([(429, {"error": "rate"}), (200, {"id": "https://openalex.org/W1"})])
    client = _client(
        tmp_path,
        transport,
        cache_name="cache429",
        retry_backoff_seconds=0,
        retry_status_codes=[429, 409],
    )
    body = client.get_sync("/works/W1")
    assert body["id"].endswith("W1")
    transport_409 = _ScriptedTransport([(409, {"error": "conflict"}), (409, {"error": "conflict"}), (409, {"error": "conflict"})])
    client_409 = _client(
        tmp_path,
        transport_409,
        cache_name="cache409",
        retry_backoff_seconds=0,
        max_retries=3,
        retry_status_codes=[429, 409],
    )
    with pytest.raises(OpenAlexError, match="HTTP 409"):
        client_409.get_sync("/works/W2")


def test_missing_key_with_and_without_flag(tmp_path: Path) -> None:
    with pytest.raises(MissingOpenAlexKey, match="OPENALEX_API_KEY"):
        build_openalex_client(tmp_path, {}, no_openalex=False, api_key=None)
    assert build_openalex_client(tmp_path, {}, no_openalex=True) is None
    unresolved = resolve_document_sync(None, {"title": "X", "authors": [], "references": []}, no_openalex=True)
    assert unresolved["status"] == "unresolved"
    assert unresolved["match_method"] == "unresolved"


def test_cache_reuse_without_request_and_secret_absent(tmp_path: Path) -> None:
    transport = _ScriptedTransport([(200, {"id": "https://openalex.org/W3", "meta": {"count": 1}})])
    cache = tmp_path / "cache"
    client = OpenAlexClient(
        "https://api.openalex.org",
        cache,
        api_key="synthetic-secret-key",
        sync_transport=transport,
        requests_per_second=0,
    )
    first = client.get_sync("/works", {"filter": "arxiv:1234.56789"})
    second = client.get_sync("/works", {"filter": "arxiv:1234.56789"})
    assert first == second
    assert len(transport.calls) == 1
    blob = "\n".join(path.read_text(encoding="utf-8") for path in cache.rglob("*") if path.is_file())
    assert "synthetic-secret-key" not in blob
    assert "api_key=" not in blob
    assert "Authorization" not in blob
    assert "synthetic-secret-key" not in url_without_secret("https://api.openalex.org/works?api_key=synthetic-secret-key")


def test_generic_filter_threshold_normalization_and_canonical_id() -> None:
    type_map = json.loads((ROOT / "configs" / "graph" / "scierc_type_map.json").read_text(encoding="utf-8"))
    relation_map = json.loads((ROOT / "configs" / "graph" / "scierc_relation_map.json").read_text(encoding="utf-8"))
    entities = [
        {"entity_id": "ingestion/inference/doc/s#e0", "type": "Generic", "text": "it", "score": 0.9, "doc_id": "doc", "sentence_id": "s", "token_start": 0, "token_end": 1, "model_name": "crf", "model_version": "v"},
        {"entity_id": "ingestion/inference/doc/s#e1", "type": "Material", "text": "The datasets", "score": 0.9, "doc_id": "doc", "sentence_id": "s", "token_start": 1, "token_end": 3, "model_name": "crf", "model_version": "v"},
        {"entity_id": "ingestion/inference/doc/s#e2", "type": "Method", "text": "BERT", "score": 0.9, "doc_id": "doc", "sentence_id": "s", "token_start": 3, "token_end": 4, "model_name": "crf", "model_version": "v"},
    ]
    relations = [
        {"relation_id": "ingestion/inference/doc/s#r0", "head_entity_id": "ingestion/inference/doc/s#e0", "tail_entity_id": "ingestion/inference/doc/s#e1", "label": "USED-FOR", "score": 0.9, "model_name": "lr", "model_version": "v", "evidence_sentence": "x", "page": 1, "is_gold": False},
        {"relation_id": "ingestion/inference/doc/s#r1", "head_entity_id": "ingestion/inference/doc/s#e1", "tail_entity_id": "ingestion/inference/doc/s#e2", "label": "USED-FOR", "score": 0.4, "model_name": "lr", "model_version": "v", "evidence_sentence": "x", "page": 1, "is_gold": False},
        {"relation_id": "ingestion/inference/doc/s#r2", "head_entity_id": "ingestion/inference/doc/s#e2", "tail_entity_id": "ingestion/inference/doc/s#e1", "label": "USED-FOR", "score": 0.8, "model_name": "lr", "model_version": "v", "evidence_sentence": "x", "page": 1, "is_gold": False},
    ]
    filtered = filter_for_graph(entities, relations, type_map=type_map, relation_map=relation_map, min_score=0.5)
    assert filtered["generic_entities_removed"] == 1
    assert filtered["relations_removed_with_generic"] == 1
    assert filtered["relations_removed_below_threshold"] == 1
    assert filtered["entities"][0]["graph_type"] == "Dataset"
    assert normalize_entity_name("Scientific Information Extractor ( SCIIE") == "scientific information extractor"
    assert normalize_entity_name("The Datasets") == "dataset"
    assert canonical_id("Dataset", "dataset") == canonical_id("Dataset", "dataset")
    resolved = resolve_mentions(
        [
            {"entity_id": "ingestion/inference/doc/s#e1", "doc_id": "doc", "sentence_id": "s", "text": "BERT", "graph_type": "Method"},
            {"entity_id": "ingestion/inference/doc/s#e2", "doc_id": "doc", "sentence_id": "s", "text": "SciBERT", "graph_type": "Dataset"},
        ],
        aliases={"mapping": {}},
        similarity_threshold=50,
    )
    assert resolved["mentions"][0]["canonical_id"] != resolved["mentions"][1]["canonical_id"]
    assert resolved["possible_matches"] == []


def test_package_validates_against_schemas(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "schemas").mkdir(parents=True)
    for schema in (ROOT / "schemas").glob("graph_*.json"):
        (project / "schemas" / schema.name).write_text(schema.read_text(encoding="utf-8"), encoding="utf-8")
    write_document_package(
        project,
        "doc1",
        {
            "documents": [{
                "schema_version": "1.0", "doc_id": "doc1", "source_doc_id": "paper.pdf", "split": "inference",
                "title": "Synthetic", "doi": None, "arxiv_id": None, "year": None, "venue": None, "openalex_id": None,
                "status": "unresolved", "status_message": None,
            }],
            "sentences": [{
                "schema_version": "1.0", "doc_id": "doc1", "source_doc_id": "paper.pdf", "split": "inference",
                "sentence_id": "s1", "text": "A sentence.", "tokens": ["A", "sentence", "."], "page": 1, "source": "grobid",
            }],
            "entities": [{
                "schema_version": "1.0", "entity_id": "ingestion/inference/doc1/s1#e0", "canonical_id": "Method:abc",
                "doc_id": "doc1", "source_doc_id": "paper.pdf", "split": "inference", "sentence_id": "s1", "text": "BERT",
                "original_type": "Method", "graph_type": "Method", "graph_display_type": "Method", "token_start": 0, "token_end": 1,
                "page": 1, "model_name": "crf", "model_version": "v", "is_gold": False, "score": 0.9,
            }],
            "relations": [],
            "persons": [],
            "organizations": [],
            "authored": [],
            "affiliated_with": [],
            "cites": [],
            "mentions": [{
                "schema_version": "1.0", "doc_id": "doc1", "sentence_id": "s1",
                "entity_id": "ingestion/inference/doc1/s1#e0", "canonical_id": "Method:abc", "page": 1,
            }],
        },
    )
