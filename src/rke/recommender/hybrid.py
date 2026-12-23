"""Recommandeur hybride combinant TF-IDF, SPECTER2 et signaux du graphe avec explications."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from rke.recommender.corpus import DocumentRecord
from rke.recommender.graph_signals import GraphRecommender
from rke.recommender.specter2 import DEFAULT_SPECTER2_MODEL, Specter2Recommender
from rke.recommender.tfidf import TfidfRecommender


DEFAULT_HYBRID_WEIGHTS: tuple[float, float, float] = (0.20, 0.50, 0.30)


def normalize_scores(scores: Mapping[str, float]) -> dict[str, float]:
    """Normalisation min-max par requête dans [0, 1]."""

    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if hi <= 0.0:
        return {k: 0.0 for k in scores}
    if math_is_close(hi, lo):
        return {k: 1.0 if v > 0.0 else 0.0 for k, v in scores.items()}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}


def math_is_close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol


def _format_explanation_summary(explanation: Mapping[str, Any]) -> str:
    parts: list[str] = []
    concepts = explanation.get("shared_concepts") or []
    if concepts:
        names = ", ".join(c["name"] for c in concepts[:3])
        parts.append(f"Concepts partagés : {names}")
    authors = explanation.get("shared_authors") or []
    if authors:
        parts.append(f"Auteurs communs : {', '.join(a['name'] for a in authors[:3])}")
    link = explanation.get("citation_link")
    if link == "direct_citing":
        parts.append("Cité directement par ce document")
    elif link == "direct_cited":
        parts.append("Cite directement ce document")
    shared_cites = explanation.get("shared_citations_count") or 0
    if shared_cites:
        parts.append(f"{shared_cites} référence(s) partagée(s)")
    terms = explanation.get("top_tfidf_terms") or []
    if terms and not concepts:
        parts.append(f"Termes clés : {', '.join(t['term'] for t in terms[:3])}")
    return " · ".join(parts) if parts else "Proximité sémantique et lexicale globale"


class HybridRecommender:
    """Orchestre TF-IDF, SPECTER2 et GraphRecommender avec pondération configurable."""

    def __init__(
        self,
        *,
        tfidf: TfidfRecommender | None = None,
        specter2: Specter2Recommender | None = None,
        graph: GraphRecommender | None = None,
        weights: tuple[float, float, float] = DEFAULT_HYBRID_WEIGHTS,
    ) -> None:
        self.tfidf = tfidf or TfidfRecommender()
        self.specter2 = specter2 or Specter2Recommender()
        self.graph = graph or GraphRecommender()
        self.weights = weights
        self.docs: dict[str, DocumentRecord] = {}

    def fit(
        self,
        documents: Sequence[DocumentRecord],
        *,
        cache_dir: Path | None = None,
    ) -> "HybridRecommender":
        self.docs = {doc.doc_id: doc for doc in documents}
        self.tfidf.fit(documents)
        self.specter2.fit(documents, cache_dir=cache_dir)
        self.graph.fit(documents)
        return self

    def _filtered_candidate_ids(
        self,
        *,
        exclude_doc_id: str | None = None,
        splits: Sequence[str] | None = None,
        only_with_title: bool = False,
    ) -> list[str]:
        split_set = set(splits) if splits else None
        candidates: list[str] = []
        for doc_id, doc in self.docs.items():
            if exclude_doc_id is not None and doc_id == exclude_doc_id:
                continue
            if split_set is not None and doc.split not in split_set:
                continue
            if only_with_title and not (doc.title or "").strip():
                continue
            candidates.append(doc_id)
        return candidates

    def _rank_candidates(
        self,
        candidate_ids: list[str],
        s_tfidf: Mapping[str, float],
        s_specter: Mapping[str, float],
        s_graph: Mapping[str, float],
        *,
        weights: tuple[float, float, float],
        mode: str,
        top_k: int,
        explain_fn: Callable[[str], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        sub_tfidf = {cid: s_tfidf.get(cid, 0.0) for cid in candidate_ids}
        sub_specter = {cid: s_specter.get(cid, 0.0) for cid in candidate_ids}
        sub_graph = {cid: s_graph.get(cid, 0.0) for cid in candidate_ids}

        n_tfidf = normalize_scores(sub_tfidf)
        n_specter = normalize_scores(sub_specter)
        n_graph = normalize_scores(sub_graph)

        w_t, w_s, w_g = weights
        w_sum = w_t + w_s + w_g
        if w_sum <= 0:
            w_t, w_s, w_g = 1.0 / 3, 1.0 / 3, 1.0 / 3
        else:
            w_t, w_s, w_g = w_t / w_sum, w_s / w_sum, w_g / w_sum

        scored: list[tuple[float, str]] = []
        for cid in candidate_ids:
            if mode == "tfidf":
                score = sub_tfidf[cid]
            elif mode == "specter2":
                score = sub_specter[cid]
            elif mode == "graph":
                score = sub_graph[cid]
            elif mode == "hybrid":
                score = w_t * n_tfidf[cid] + w_s * n_specter[cid] + w_g * n_graph[cid]
            else:
                raise ValueError(f"Mode de recommandation inconnu : {mode}")
            scored.append((score, cid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[dict[str, Any]] = []
        for score, cid in scored[:top_k]:
            doc = self.docs[cid]
            explanation = explain_fn(cid)
            explanation["summary"] = _format_explanation_summary(explanation)
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "source_doc_id": doc.source_doc_id,
                    "title": doc.title,
                    "split": doc.split,
                    "year": doc.year,
                    "doi": doc.doi,
                    "arxiv_id": doc.arxiv_id,
                    "openalex_id": doc.openalex_id,
                    "status": doc.status,
                    "score": round(float(score), 6),
                    "scores": {
                        "tfidf": round(float(sub_tfidf[cid]), 6),
                        "specter2": round(float(sub_specter[cid]), 6),
                        "graph": round(float(sub_graph[cid]), 6),
                        "tfidf_norm": round(float(n_tfidf[cid]), 6),
                        "specter2_norm": round(float(n_specter[cid]), 6),
                        "graph_norm": round(float(n_graph[cid]), 6),
                    },
                    "explanation": explanation,
                }
            )
        return results

    def recommend_for_document(
        self,
        doc_id: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        weights: tuple[float, float, float] | None = None,
        splits: Sequence[str] | None = None,
        only_with_title: bool = False,
    ) -> list[dict[str, Any]]:
        if doc_id not in self.docs:
            raise KeyError(f"Document inconnu dans l'index : {doc_id}")
        candidates = self._filtered_candidate_ids(
            exclude_doc_id=doc_id, splits=splits, only_with_title=only_with_title
        )
        s_tfidf = self.tfidf.score_document(doc_id)
        s_specter = self.specter2.score_document(doc_id)
        s_graph = self.graph.score_document(doc_id)

        def _explain(cid: str) -> dict[str, Any]:
            g_exp = self.graph.score_and_explain_pair(doc_id, cid)
            g_exp["top_tfidf_terms"] = self.tfidf.explain_terms(None, cid, source_doc_id=doc_id)
            return g_exp

        return self._rank_candidates(
            candidates,
            s_tfidf,
            s_specter,
            s_graph,
            weights=weights or self.weights,
            mode=mode,
            top_k=top_k,
            explain_fn=_explain,
        )

    def recommend_for_query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        weights: tuple[float, float, float] | None = None,
        splits: Sequence[str] | None = None,
        only_with_title: bool = False,
    ) -> list[dict[str, Any]]:
        candidates = self._filtered_candidate_ids(splits=splits, only_with_title=only_with_title)
        s_tfidf = self.tfidf.score_query(query_text)
        s_specter = self.specter2.score_query(query_text)
        s_graph = self.graph.score_query(query_text)

        def _explain(cid: str) -> dict[str, Any]:
            g_exp = self.graph.score_and_explain_query(query_text, cid)
            g_exp["top_tfidf_terms"] = self.tfidf.explain_terms(query_text, cid)
            return g_exp

        return self._rank_candidates(
            candidates,
            s_tfidf,
            s_specter,
            s_graph,
            weights=weights or self.weights,
            mode=mode,
            top_k=top_k,
            explain_fn=_explain,
        )

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.tfidf.save(directory)
        self.specter2.save(directory)
        docs_payload = [
            {
                "doc_id": doc.doc_id,
                "source_doc_id": doc.source_doc_id,
                "split": doc.split,
                "title": doc.title,
                "year": doc.year,
                "doi": doc.doi,
                "arxiv_id": doc.arxiv_id,
                "openalex_id": doc.openalex_id,
                "status": doc.status,
                "text": doc.text,
                "concepts": doc.concepts,
                "relations": [list(r) for r in sorted(doc.relations)],
                "persons": doc.persons,
                "cited_openalex_ids": sorted(doc.cited_openalex_ids),
            }
            for doc in self.docs.values()
        ]
        (directory / "documents_index.json").write_text(
            json.dumps(docs_payload, ensure_ascii=False), encoding="utf-8"
        )
        (directory / "hybrid_config.json").write_text(
            json.dumps({"weights": list(self.weights), "model_name": self.specter2.model_name}, indent=2),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        device: str = "auto",
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> "HybridRecommender":
        raw_docs = json.loads((directory / "documents_index.json").read_text(encoding="utf-8"))
        documents = [
            DocumentRecord(
                doc_id=item["doc_id"],
                source_doc_id=item["source_doc_id"],
                split=item["split"],
                title=item.get("title"),
                year=item.get("year"),
                doi=item.get("doi"),
                arxiv_id=item.get("arxiv_id"),
                openalex_id=item.get("openalex_id"),
                status=item.get("status", "done"),
                text=item.get("text", ""),
                concepts=item.get("concepts") or {},
                relations={tuple(r) for r in (item.get("relations") or [])},
                persons=item.get("persons") or {},
                cited_openalex_ids=set(item.get("cited_openalex_ids") or []),
            )
            for item in raw_docs
        ]
        cfg = json.loads((directory / "hybrid_config.json").read_text(encoding="utf-8"))
        weights_raw = cfg.get("weights") or list(DEFAULT_HYBRID_WEIGHTS)
        weights = (float(weights_raw[0]), float(weights_raw[1]), float(weights_raw[2]))
        tfidf = TfidfRecommender.load(directory)
        specter2 = Specter2Recommender.load(directory, device=device, embed_fn=embed_fn)
        graph = GraphRecommender().fit(documents)
        instance = cls(tfidf=tfidf, specter2=specter2, graph=graph, weights=weights)
        instance.docs = {doc.doc_id: doc for doc in documents}
        return instance
