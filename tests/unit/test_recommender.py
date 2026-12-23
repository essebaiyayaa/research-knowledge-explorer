from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rke.cli import build_parser
from rke.recommender.benchmark import (
    build_citation_benchmark_queries,
    load_benchmark_documents,
    reconstruct_abstract,
    save_benchmark_bundle,
)
from rke.recommender.corpus import DocumentRecord
from rke.recommender.evaluate import (
    evaluate_recommender,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    tune_hybrid_weights,
)
from rke.recommender.graph_signals import GraphRecommender
from rke.recommender.hybrid import HybridRecommender
from rke.recommender.specter2 import Specter2Recommender
from rke.recommender.tfidf import TfidfRecommender


def _toy_embed_fn(texts):
    """Plongement déterministe 4D sur des mots-clés pour tester SPECTER2 hors-ligne."""

    vecs = []
    for text in texts:
        low = text.lower()
        vecs.append(
            [
                1.0 + low.count("ner") + low.count("entity") + low.count("scibert"),
                1.0 + low.count("graph") + low.count("neo4j") + low.count("knowledge"),
                1.0 + low.count("vision") + low.count("image") + low.count("segmentation"),
                0.2,
            ]
        )
    return np.asarray(vecs, dtype=np.float32)


def _toy_docs() -> list[DocumentRecord]:
    return [
        DocumentRecord(
            doc_id="d1",
            source_doc_id="p1.pdf",
            split="inference",
            title="SciBERT for Scientific NER",
            year=2024,
            openalex_id="W1",
            text="We fine-tune SciBERT for named entity recognition and relation extraction on SciERC.",
            concepts={
                "Method:scibert": {"canonical_id": "Method:scibert", "name": "SciBERT", "normalized_name": "scibert", "graph_type": "Method", "graph_display_type": "Method", "count": 2},
                "Task:ner": {"canonical_id": "Task:ner", "name": "NER", "normalized_name": "ner", "graph_type": "Task", "graph_display_type": "Task", "count": 1},
                "Dataset:scierc": {"canonical_id": "Dataset:scierc", "name": "SciERC", "normalized_name": "scierc", "graph_type": "Dataset", "graph_display_type": "Dataset", "count": 1},
            },
            relations={("Method:scibert", "USED_FOR", "Task:ner")},
            persons={"A1": "Alice"},
            cited_openalex_ids={"W2", "W99"},
        ),
        DocumentRecord(
            doc_id="d2",
            source_doc_id="p2.pdf",
            split="inference",
            title="Entity and Relation Extraction with SciBERT",
            year=2023,
            openalex_id="W2",
            text="Scientific entity recognition and relation extraction using SciBERT on SciERC.",
            concepts={
                "Method:scibert": {"canonical_id": "Method:scibert", "name": "SciBERT", "normalized_name": "scibert", "graph_type": "Method", "graph_display_type": "Method", "count": 1},
                "Task:ner": {"canonical_id": "Task:ner", "name": "NER", "normalized_name": "ner", "graph_type": "Task", "graph_display_type": "Task", "count": 1},
                "Dataset:scierc": {"canonical_id": "Dataset:scierc", "name": "SciERC", "normalized_name": "scierc", "graph_type": "Dataset", "graph_display_type": "Dataset", "count": 1},
            },
            relations={("Method:scibert", "USED_FOR", "Task:ner")},
            persons={"A1": "Alice", "A2": "Bob"},
            cited_openalex_ids={"W99", "W100"},
        ),
        DocumentRecord(
            doc_id="d3",
            source_doc_id="p3.pdf",
            split="train",
            title="Knowledge Graph Construction with Neo4j",
            year=2022,
            openalex_id="W3",
            text="We store scientific knowledge graphs in Neo4j and query entity neighbors.",
            concepts={
                "Method:neo4j": {"canonical_id": "Method:neo4j", "name": "Neo4j", "normalized_name": "neo4j", "graph_type": "Method", "graph_display_type": "Method", "count": 1},
            },
            relations=set(),
            persons={"A3": "Carol"},
            cited_openalex_ids={"W99", "W100"},
        ),
        DocumentRecord(
            doc_id="d4",
            source_doc_id="p4.pdf",
            split="test",
            title="Semantic Segmentation for Vision",
            year=2021,
            openalex_id="W4",
            text="Convolutional networks for image semantic segmentation on urban scenes.",
            concepts={
                "Task:seg": {"canonical_id": "Task:seg", "name": "semantic segmentation", "normalized_name": "semantic segmentation", "graph_type": "Task", "graph_display_type": "Task", "count": 1},
            },
            relations=set(),
            persons={"A4": "Dave"},
            cited_openalex_ids={"W500"},
        ),
    ]


def test_tfidf_and_specter2_caching_and_persistence(tmp_path: Path) -> None:
    docs = _toy_docs()
    tfidf = TfidfRecommender().fit(docs)
    scores_t = tfidf.score_document("d1")
    assert scores_t["d2"] > scores_t["d4"]
    terms = tfidf.explain_terms(None, "d2", source_doc_id="d1")
    assert any(item["term"] == "scibert" for item in terms)

    calls = {"count": 0}

    def counting_embed(texts):
        calls["count"] += len(texts)
        return _toy_embed_fn(texts)

    cache_dir = tmp_path / "rec_cache"
    specter = Specter2Recommender(embed_fn=counting_embed).fit(docs, cache_dir=cache_dir)
    assert calls["count"] == 4
    scores_s = specter.score_document("d1")
    assert scores_s["d2"] > scores_s["d4"]

    # Deuxième fit avec le même cache : 0 ré-encodage
    Specter2Recommender(embed_fn=counting_embed).fit(docs, cache_dir=cache_dir)
    assert calls["count"] == 4

    hybrid = HybridRecommender(tfidf=tfidf, specter2=specter, graph=GraphRecommender().fit(docs))
    hybrid.docs = {d.doc_id: d for d in docs}
    hybrid.save(tmp_path / "saved_index")
    reloaded = HybridRecommender.load(tmp_path / "saved_index", embed_fn=counting_embed)
    recs = reloaded.recommend_for_document("d1", top_k=3)
    assert recs[0]["doc_id"] == "d2"
    assert "Concepts partagés" in recs[0]["explanation"]["summary"]


def test_graph_signals_and_free_text_query() -> None:
    docs = _toy_docs()
    graph = GraphRecommender().fit(docs)
    pair = graph.score_and_explain_pair("d1", "d2")
    assert pair["score"] > 0.7
    assert pair["citation_link"] == "direct_citing"
    assert pair["shared_citations_count"] == 1
    assert pair["shared_authors"][0]["name"] == "Alice"
    assert len(pair["shared_concepts"]) == 3
    assert len(pair["shared_relations"]) == 1

    hybrid = HybridRecommender(specter2=Specter2Recommender(embed_fn=_toy_embed_fn)).fit(docs)
    q_recs = hybrid.recommend_for_query("SciBERT for NER", top_k=2, splits=["inference"])
    assert len(q_recs) == 2
    assert all(r["split"] == "inference" for r in q_recs)
    assert q_recs[0]["doc_id"] in {"d1", "d2"}


def test_ranking_metrics_and_evaluation_pipeline(tmp_path: Path) -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d"}
    assert precision_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(0.5)
    # NDCG avec pertinence graduée
    rel_map = {"b": 2.0, "d": 1.0}
    expected_dcg = (3.0 / math.log2(3.0)) + (1.0 / math.log2(5.0))
    expected_idcg = (3.0 / math.log2(2.0)) + (1.0 / math.log2(3.0))
    assert ndcg_at_k(ranked, rel_map, 4) == pytest.approx(expected_dcg / expected_idcg)

    docs = _toy_docs()
    hybrid = HybridRecommender(specter2=Specter2Recommender(embed_fn=_toy_embed_fn)).fit(docs)
    queries = [
        {"query_id": "q1", "doc_id": "d1", "split": "dev", "relevant": {"d2": 2.0, "d3": 1.0}},
        {"query_id": "q2", "doc_id": "d2", "split": "test", "relevant": {"d1": 2.0, "d3": 1.0}},
    ]
    out_dir = tmp_path / "eval_out"
    report = evaluate_recommender(hybrid, queries, ks=(1, 2), out_dir=out_dir, mask_direct_citations=True)
    assert set(report["results"]) == {"tfidf", "specter2", "graph", "hybrid"}
    assert report["results"]["hybrid"]["ndcg@2"] > 0.5
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "comparison.csv").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "per_query.jsonl").is_file()

    # Vérifie que le masquage temporaire des citations est restauré après évaluation
    assert "W2" in hybrid.docs["d1"].cited_openalex_ids

    tuned = tune_hybrid_weights(hybrid, queries[:1], metric_k=2, step=0.5)
    assert sum(tuned["best_weights"]) == pytest.approx(1.0)


def test_benchmark_helpers_and_cli_parsing(tmp_path: Path) -> None:
    text = reconstruct_abstract({"SciBERT": [0], "for": [1], "NER": [2]})
    assert text == "SciBERT for NER"

    docs = _toy_docs()
    queries = build_citation_benchmark_queries(docs, min_relevant=1)
    assert any(q["doc_id"] == "d1" and q["relevant"].get("d2") == 2.0 for q in queries)
    docs_path, queries_path = save_benchmark_bundle(tmp_path / "bench", docs, queries)
    reloaded_docs = load_benchmark_documents(docs_path)
    assert len(reloaded_docs) == len(docs)
    assert queries_path.is_file()

    parser = build_parser()
    assert parser.parse_args(["build-recommender", "--source", "neo4j"]).source == "neo4j"
    assert parser.parse_args(["recommend", "--query", "ner", "--k", "3"]).k == 3
    assert parser.parse_args(["build-rec-benchmark", "--max-works", "30"]).max_works == 30
    assert parser.parse_args(["evaluate-recommender", "--benchmark", "b.jsonl", "--tune-weights"]).tune_weights is True
