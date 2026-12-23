"""Moteur de recommandation hybride (TF-IDF, SPECTER2, graphe) et évaluation."""

from rke.recommender.benchmark import (
    build_citation_benchmark_queries,
    fetch_openalex_neighborhood_docs,
    load_benchmark_documents,
    save_benchmark_bundle,
)
from rke.recommender.corpus import (
    DocumentRecord,
    load_corpus_from_directories,
    load_corpus_from_neo4j,
)
from rke.recommender.evaluate import (
    evaluate_recommender,
    load_benchmark_queries,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    tune_hybrid_weights,
)
from rke.recommender.graph_signals import GraphRecommender
from rke.recommender.hybrid import DEFAULT_HYBRID_WEIGHTS, HybridRecommender
from rke.recommender.specter2 import DEFAULT_SPECTER2_MODEL, Specter2Recommender
from rke.recommender.tfidf import TfidfRecommender

__all__ = [
    "DEFAULT_HYBRID_WEIGHTS",
    "DEFAULT_SPECTER2_MODEL",
    "DocumentRecord",
    "GraphRecommender",
    "HybridRecommender",
    "Specter2Recommender",
    "TfidfRecommender",
    "build_citation_benchmark_queries",
    "evaluate_recommender",
    "fetch_openalex_neighborhood_docs",
    "load_benchmark_documents",
    "load_benchmark_queries",
    "load_corpus_from_directories",
    "load_corpus_from_neo4j",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "save_benchmark_bundle",
    "tune_hybrid_weights",
]
