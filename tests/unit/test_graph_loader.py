from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rke.cli import build_parser
from rke.evaluation.io import sha256, write_jsonl
from rke.graph.client import GraphClient
from rke.graph.config import Neo4jConfig
from rke.graph.loader import load_graph_directory, verify_manifest
from rke.graph.schema import SCHEMA_STATEMENTS, ensure_schema


ROOT = Path(__file__).resolve().parents[2]


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = rows or []

    def consume(self) -> None:
        return None

    def __iter__(self):
        return iter(self._rows)


class _FakeTx:
    def __init__(self, recorded: list[tuple[str, dict[str, Any]]]) -> None:
        self.recorded = recorded

    def run(self, query: str, **params: Any) -> _FakeResult:
        self.recorded.append((query, params))
        return _FakeResult()


class _FakeSession:
    def __init__(self, recorded: list[tuple[str, dict[str, Any]]]) -> None:
        self.recorded = recorded
        self.closed = False

    def run(self, query: str, **params: Any) -> _FakeResult:
        self.recorded.append((query, params))
        return _FakeResult()

    def execute_write(self, fn):
        return fn(_FakeTx(self.recorded))

    def execute_read(self, fn):
        return fn(_FakeTx(self.recorded))

    def close(self) -> None:
        self.closed = True


class _FakeDriver:
    def __init__(self) -> None:
        self.recorded: list[tuple[str, dict[str, Any]]] = []
        self.verified = False
        self.closed = False

    def verify_connectivity(self) -> None:
        self.verified = True

    def session(self, database: str | None = None) -> _FakeSession:
        return _FakeSession(self.recorded)

    def close(self) -> None:
        self.closed = True


def _write_manifest(directory: Path) -> None:
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "schema_version": "1.0",
        "files": {path.name: {"sha256": sha256(path), "size_bytes": path.stat().st_size} for path in files},
    }
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _build_scierc_sample(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        directory / "documents.jsonl",
        [
            {
                "schema_version": "1.0",
                "doc_id": "D1",
                "source_doc_id": "D1",
                "split": "train",
                "title": None,
                "doi": None,
                "arxiv_id": None,
                "year": None,
                "venue": None,
                "openalex_id": None,
                "status": "done",
                "status_message": None,
            }
        ],
    )
    write_jsonl(
        directory / "sentences.jsonl",
        [
            {
                "schema_version": "1.0",
                "doc_id": "D1",
                "source_doc_id": "D1",
                "split": "train",
                "sentence_id": "0",
                "text": "BERT solves NER .",
                "tokens": ["BERT", "solves", "NER", "."],
                "page": None,
                "source": "gold-annotation",
            }
        ],
    )
    write_jsonl(
        directory / "entities.jsonl",
        [
            {
                "schema_version": "1.0",
                "entity_id": "scierc/train/D1/0#e0",
                "canonical_id": None,
                "doc_id": "D1",
                "source_doc_id": "D1",
                "split": "train",
                "sentence_id": "0",
                "text": "BERT",
                "original_type": "Method",
                "graph_type": "Method",
                "graph_display_type": "Method",
                "token_start": 0,
                "token_end": 1,
                "page": None,
                "model_name": "gold-annotation",
                "model_version": "scierc-v1",
                "is_gold": True,
                "score": None,
            },
            {
                "schema_version": "1.0",
                "entity_id": "scierc/train/D1/0#e1",
                "canonical_id": None,
                "doc_id": "D1",
                "source_doc_id": "D1",
                "split": "train",
                "sentence_id": "0",
                "text": "NER",
                "original_type": "Task",
                "graph_type": "Task",
                "graph_display_type": "Task",
                "token_start": 2,
                "token_end": 3,
                "page": None,
                "model_name": "gold-annotation",
                "model_version": "scierc-v1",
                "is_gold": True,
                "score": None,
            },
        ],
    )
    write_jsonl(
        directory / "relations.jsonl",
        [
            {
                "schema_version": "1.0",
                "relation_id": "scierc/train/D1/0#r0",
                "doc_id": "D1",
                "source_doc_id": "D1",
                "split": "train",
                "sentence_id": "0",
                "evidence_sentence": "BERT solves NER .",
                "page": None,
                "head_entity_id": "scierc/train/D1/0#e0",
                "tail_entity_id": "scierc/train/D1/0#e1",
                "original_label": "USED-FOR",
                "graph_label": "USED_FOR",
                "symmetric": False,
                "model_name": "gold-annotation",
                "model_version": "scierc-v1",
                "is_gold": True,
                "score": None,
            }
        ],
    )
    _write_manifest(directory)


def _build_ingestion_sample(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    doc_id = "pdfsha256"
    write_jsonl(
        directory / "documents.jsonl",
        [
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "source_doc_id": "paper.pdf",
                "split": "inference",
                "title": "Sample Paper",
                "doi": "10.1000/test",
                "arxiv_id": "2401.00001",
                "year": 2024,
                "venue": None,
                "openalex_id": "W100",
                "status": "done",
                "status_message": None,
                "match_method": "doi",
                "metadata_source": {"title": "both", "doi": "openalex"},
                "quality_flags": ["figure_titles_as_sections"],
                "grobid_reference_count": 2,
                "openalex_referenced_works_count": 1,
            }
        ],
    )
    write_jsonl(
        directory / "sentences.jsonl",
        [
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "source_doc_id": "paper.pdf",
                "split": "inference",
                "sentence_id": "0-abstract-0",
                "text": "SciBERT outperforms CRF .",
                "tokens": ["SciBERT", "outperforms", "CRF", "."],
                "page": 1,
                "source": "grobid",
                "section": "abstract",
                "element_type": "abstract",
                "selection_method": "abstract toujours retenu",
                "quality_flags": [],
            }
        ],
    )
    write_jsonl(
        directory / "entities.jsonl",
        [
            {
                "schema_version": "1.0",
                "entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e0",
                "canonical_id": "Method:abc",
                "doc_id": doc_id,
                "source_doc_id": "paper.pdf",
                "split": "inference",
                "sentence_id": "0-abstract-0",
                "text": "SciBERT",
                "original_type": "Method",
                "graph_type": "Method",
                "graph_display_type": "Method",
                "token_start": 0,
                "token_end": 1,
                "page": 1,
                "model_name": "scibert-ner",
                "model_version": "scibert-mlp_seed42",
                "is_gold": False,
                "score": 0.95,
                "quality_flags": [],
                "selection_method": "key_sections",
            },
            {
                "schema_version": "1.0",
                "entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e1",
                "canonical_id": "Method:def",
                "doc_id": doc_id,
                "source_doc_id": "paper.pdf",
                "split": "inference",
                "sentence_id": "0-abstract-0",
                "text": "CRF",
                "original_type": "Method",
                "graph_type": "Method",
                "graph_display_type": "Method",
                "token_start": 2,
                "token_end": 3,
                "page": 1,
                "model_name": "scibert-ner",
                "model_version": "scibert-mlp_seed42",
                "is_gold": False,
                "score": 0.90,
                "quality_flags": [],
                "selection_method": "key_sections",
            },
        ],
    )
    write_jsonl(
        directory / "relations.jsonl",
        [
            {
                "schema_version": "1.0",
                "relation_id": f"ingestion/inference/{doc_id}/0-abstract-0#r0",
                "doc_id": doc_id,
                "source_doc_id": "paper.pdf",
                "split": "inference",
                "sentence_id": "0-abstract-0",
                "evidence_sentence": "SciBERT outperforms CRF .",
                "page": 1,
                "head_entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e0",
                "tail_entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e1",
                "original_label": "COMPARE",
                "graph_label": "COMPARE",
                "symmetric": True,
                "model_name": "scibert-re",
                "model_version": "scibert-mlp_seed42",
                "is_gold": False,
                "score": 0.92,
                "head_canonical_id": "Method:abc",
                "tail_canonical_id": "Method:def",
                "quality_flags": [],
                "selection_method": "key_sections",
            }
        ],
    )
    write_jsonl(
        directory / "persons.jsonl",
        [
            {
                "schema_version": "1.0",
                "person_id": "A1",
                "name": "Alice",
                "openalex_id": "A1",
                "orcid": None,
                "doc_id": doc_id,
                "grobid_name": "Alice",
                "metadata_source": "both",
                "match_method": "doi",
            },
            {
                "schema_version": "1.0",
                "person_id": "A2",
                "name": "Bob",
                "openalex_id": "A2",
                "orcid": None,
                "doc_id": doc_id,
                "grobid_name": "Bob",
                "metadata_source": "both",
                "match_method": "doi",
            },
        ],
    )
    # Duplication volontaire d'organisation (même pattern que les paquets réels)
    org_row = {
        "schema_version": "1.0",
        "organization_id": "I1",
        "name": "Uni",
        "openalex_id": "I1",
        "doc_id": doc_id,
        "metadata_source": "openalex",
        "match_method": "doi",
    }
    write_jsonl(directory / "organizations.jsonl", [org_row, org_row])
    write_jsonl(
        directory / "authored.jsonl",
        [
            {
                "schema_version": "1.0",
                "person_id": "A1",
                "doc_id": doc_id,
                "match_method": "doi",
                "metadata_source": "both",
            },
            {
                "schema_version": "1.0",
                "person_id": "A2",
                "doc_id": doc_id,
                "match_method": "doi",
                "metadata_source": "both",
            },
        ],
    )
    write_jsonl(
        directory / "affiliated_with.jsonl",
        [
            {
                "schema_version": "1.0",
                "person_id": "A1",
                "organization_id": "I1",
                "doc_id": doc_id,
                "match_method": "doi",
                "metadata_source": "openalex",
            },
            {
                "schema_version": "1.0",
                "person_id": "A2",
                "organization_id": "I1",
                "doc_id": doc_id,
                "match_method": "doi",
                "metadata_source": "openalex",
            },
        ],
    )
    write_jsonl(
        directory / "cites.jsonl",
        [
            {
                "schema_version": "1.0",
                "citing_openalex_id": "W100",
                "cited_openalex_id": "W200",
                "doc_id": doc_id,
                "metadata_source": "openalex",
            }
        ],
    )
    write_jsonl(
        directory / "mentions.jsonl",
        [
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "sentence_id": "0-abstract-0",
                "entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e0",
                "canonical_id": "Method:abc",
                "page": 1,
            },
            {
                "schema_version": "1.0",
                "doc_id": doc_id,
                "sentence_id": "0-abstract-0",
                "entity_id": f"ingestion/inference/{doc_id}/0-abstract-0#e1",
                "canonical_id": "Method:def",
                "page": 1,
            },
        ],
    )
    _write_manifest(directory)


def test_neo4j_config_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NEO4J_URI=bolt://db:7687\nNEO4J_USER=alice\nNEO4J_PASSWORD=secret\nNEO4J_DATABASE=rke\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("NEO4J_USER", raising=False)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    monkeypatch.delenv("NEO4J_DATABASE", raising=False)
    cfg = Neo4jConfig.from_env(env_file)
    assert cfg == Neo4jConfig(uri="bolt://db:7687", user="alice", password="secret", database="rke")


def test_ensure_schema_runs_all_statements() -> None:
    driver = _FakeDriver()
    count = ensure_schema(driver.session())
    assert count == len(SCHEMA_STATEMENTS)
    assert len(driver.recorded) == len(SCHEMA_STATEMENTS)
    assert any("doc_id_unique" in stmt for stmt, _ in driver.recorded)
    assert any("document_fulltext" in stmt for stmt, _ in driver.recorded)


def test_verify_manifest_detects_tampering(tmp_path: Path) -> None:
    sample = tmp_path / "scierc"
    _build_scierc_sample(sample)
    verify_manifest(sample)
    (sample / "documents.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Taille inattendue|Empreinte SHA-256"):
        verify_manifest(sample)


def test_load_scierc_sample_default_and_resolve_concepts(tmp_path: Path) -> None:
    sample = tmp_path / "scierc"
    _build_scierc_sample(sample)
    driver = _FakeDriver()
    client = GraphClient(Neo4jConfig(), driver=driver)

    summary = load_graph_directory(client, sample, ROOT, resolve_missing_concepts=False)
    assert summary["kind"] == "scierc_gold"
    assert summary["counts"] == {
        "documents": 1,
        "sentences": 1,
        "entities": 2,
        "concepts": 0,
        "relations": 1,
        "mentions": 2,
        "persons": 0,
        "organizations": 0,
        "authored": 0,
        "affiliated_with": 0,
        "cites": 0,
    }
    assert any("MERGE (h)-[r:USED_FOR" in q for q, _ in driver.recorded)

    driver_resolved = _FakeDriver()
    client_resolved = GraphClient(Neo4jConfig(), driver=driver_resolved)
    summary_resolved = load_graph_directory(client_resolved, sample, ROOT, resolve_missing_concepts=True)
    assert summary_resolved["counts"]["concepts"] == 2
    concept_queries = [params["rows"] for q, params in driver_resolved.recorded if "MERGE (c:Concept" in q]
    assert len(concept_queries) == 1
    assert len(concept_queries[0]) == 2


def test_load_ingestion_sample_dedupes_and_serializes_metadata(tmp_path: Path) -> None:
    sample = tmp_path / "pkg"
    _build_ingestion_sample(sample)
    driver = _FakeDriver()
    client = GraphClient(Neo4jConfig(), driver=driver)

    summary = load_graph_directory(client, sample, ROOT, replace_existing=True)
    assert summary["kind"] == "ingestion"
    assert summary["counts"]["organizations"] == 1
    assert summary["counts"]["persons"] == 2
    assert summary["counts"]["cites"] == 1
    assert summary["counts"]["concepts"] == 2

    # metadata_source dict sérialisé en JSON pour compatibilité propriétés primitives Neo4j
    doc_batches = [params["rows"] for q, params in driver.recorded if "MERGE (d:Document" in q]
    assert len(doc_batches) == 1
    assert isinstance(doc_batches[0][0]["metadata_source_json"], str)
    assert json.loads(doc_batches[0][0]["metadata_source_json"]) == {"doi": "openalex", "title": "both"}

    # Purge déclenchée avec replace_existing=True
    assert any("DETACH DELETE e" in q for q, _ in driver.recorded)


def test_load_graph_rejects_unmapped_relation_label(tmp_path: Path) -> None:
    sample = tmp_path / "scierc_bad"
    _build_scierc_sample(sample)
    bad_rel = json.loads((sample / "relations.jsonl").read_text(encoding="utf-8").splitlines()[0])
    bad_rel["graph_label"] = "INVENTED_REL"
    write_jsonl(sample / "relations.jsonl", [bad_rel])
    _write_manifest(sample)

    client = GraphClient(Neo4jConfig(), driver=_FakeDriver())
    with pytest.raises(ValueError, match="non autorisé"):
        load_graph_directory(client, sample, ROOT)


def test_cli_parses_load_graph_options() -> None:
    args = build_parser().parse_args(
        ["load-graph", "--scierc", "--ingestion", "--resolve-missing-concepts", "--replace", "--stats"]
    )
    assert args.command == "load-graph"
    assert args.scierc is True
    assert args.ingestion is True
    assert args.resolve_missing_concepts is True
    assert args.replace is True
    assert args.stats is True
