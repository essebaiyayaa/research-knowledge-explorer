"""Signaux structurels du graphe et explications pour la recommandation."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

from rke.ingestion.names import normalize_entity_name
from rke.recommender.corpus import DocumentRecord


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class GraphRecommender:
    """Calcule la similarité structurelle (concepts pondérés IDF, relations, citations, auteurs)."""

    def __init__(
        self,
        *,
        concept_weight: float = 0.60,
        relation_weight: float = 0.15,
        citation_weight: float = 0.15,
        author_weight: float = 0.10,
    ) -> None:
        self.concept_weight = concept_weight
        self.relation_weight = relation_weight
        self.citation_weight = citation_weight
        self.author_weight = author_weight
        self.docs: dict[str, DocumentRecord] = {}
        self.concept_idf: dict[str, float] = {}
        self.concept_info: dict[str, dict[str, Any]] = {}
        self.concept_by_norm: dict[str, list[str]] = {}
        self.docs_by_concept: dict[str, set[str]] = {}
        self.citing_by_openalex: dict[str, set[str]] = {}
        self.doc_by_openalex: dict[str, str] = {}

    def fit(self, documents: Sequence[DocumentRecord]) -> "GraphRecommender":
        self.docs = {doc.doc_id: doc for doc in documents}
        n_docs = max(len(documents), 1)
        df: dict[str, int] = {}
        self.concept_info = {}
        self.concept_by_norm = {}
        self.docs_by_concept = {}
        self.citing_by_openalex = {}
        self.doc_by_openalex = {}

        for doc in documents:
            if doc.openalex_id:
                self.doc_by_openalex[doc.openalex_id] = doc.doc_id
            for cited in doc.cited_openalex_ids:
                self.citing_by_openalex.setdefault(cited, set()).add(doc.doc_id)
            for cid, info in doc.concepts.items():
                df[cid] = df.get(cid, 0) + 1
                self.docs_by_concept.setdefault(cid, set()).add(doc.doc_id)
                self.concept_info.setdefault(cid, info)
                norm = info.get("normalized_name") or normalize_entity_name(info.get("name", ""))
                if norm:
                    bucket = self.concept_by_norm.setdefault(norm, [])
                    if cid not in bucket:
                        bucket.append(cid)

        self.concept_idf = {
            cid: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for cid, count in df.items()
        }
        return self

    def _concept_similarity(
        self,
        left: DocumentRecord,
        right: DocumentRecord,
    ) -> tuple[float, list[dict[str, Any]]]:
        left_ids = set(left.concepts)
        right_ids = set(right.concepts)
        if not left_ids or not right_ids:
            return 0.0, []
        shared = left_ids & right_ids
        if not shared:
            return 0.0, []
        union = left_ids | right_ids
        shared_w = sum(self.concept_idf.get(cid, 1.0) for cid in shared)
        union_w = sum(self.concept_idf.get(cid, 1.0) for cid in union)
        score = shared_w / union_w if union_w > 0 else 0.0
        explained = sorted(
            (
                {
                    "canonical_id": cid,
                    "name": self.concept_info[cid]["name"],
                    "graph_type": self.concept_info[cid]["graph_type"],
                    "weight": round(self.concept_idf.get(cid, 1.0), 4),
                }
                for cid in shared
            ),
            key=lambda item: (-item["weight"], item["name"]),
        )
        return score, explained

    def _relation_similarity(
        self,
        left: DocumentRecord,
        right: DocumentRecord,
    ) -> tuple[float, list[dict[str, str]]]:
        if not left.relations or not right.relations:
            return 0.0, []
        shared = left.relations & right.relations
        if not shared:
            return 0.0, []
        union = left.relations | right.relations
        score = len(shared) / len(union)
        explained = [
            {
                "head_name": self.concept_info.get(h, {}).get("name", h),
                "graph_label": label,
                "tail_name": self.concept_info.get(t, {}).get("name", t),
            }
            for h, label, t in sorted(shared)[:5]
        ]
        return score, explained

    def _citation_similarity(
        self,
        left: DocumentRecord,
        right: DocumentRecord,
    ) -> tuple[float, str | None, int]:
        direct: str | None = None
        if right.openalex_id and right.openalex_id in left.cited_openalex_ids:
            direct = "direct_citing"
        elif left.openalex_id and left.openalex_id in right.cited_openalex_ids:
            direct = "direct_cited"

        shared_refs = left.cited_openalex_ids & right.cited_openalex_ids
        union_refs = left.cited_openalex_ids | right.cited_openalex_ids
        bib_coupling = len(shared_refs) / len(union_refs) if union_refs else 0.0

        left_citers = self.citing_by_openalex.get(left.openalex_id or "", set())
        right_citers = self.citing_by_openalex.get(right.openalex_id or "", set())
        union_citers = left_citers | right_citers
        co_citation = len(left_citers & right_citers) / len(union_citers) if union_citers else 0.0

        sim = max(1.0 if direct else 0.0, 0.5 * bib_coupling + 0.5 * co_citation)
        return min(1.0, sim), direct, len(shared_refs)

    def _author_similarity(
        self,
        left: DocumentRecord,
        right: DocumentRecord,
    ) -> tuple[float, list[dict[str, str]]]:
        left_ids = set(left.persons)
        right_ids = set(right.persons)
        if not left_ids or not right_ids:
            return 0.0, []
        shared = left_ids & right_ids
        if not shared:
            return 0.0, []
        union = left_ids | right_ids
        score = len(shared) / len(union)
        explained = [
            {"person_id": pid, "name": left.persons.get(pid) or right.persons.get(pid) or pid}
            for pid in sorted(shared)
        ]
        return score, explained

    def score_and_explain_pair(self, query_doc_id: str, candidate_doc_id: str) -> dict[str, Any]:
        left = self.docs[query_doc_id]
        right = self.docs[candidate_doc_id]
        c_sim, shared_concepts = self._concept_similarity(left, right)
        r_sim, shared_relations = self._relation_similarity(left, right)
        cit_sim, citation_link, shared_citations_count = self._citation_similarity(left, right)
        a_sim, shared_authors = self._author_similarity(left, right)

        total = (
            self.concept_weight * c_sim
            + self.relation_weight * r_sim
            + self.citation_weight * cit_sim
            + self.author_weight * a_sim
        )
        return {
            "score": float(total),
            "components": {
                "concept_sim": float(c_sim),
                "relation_sim": float(r_sim),
                "citation_sim": float(cit_sim),
                "author_sim": float(a_sim),
            },
            "shared_concepts": shared_concepts[:8],
            "shared_relations": shared_relations,
            "shared_authors": shared_authors,
            "citation_link": citation_link,
            "shared_citations_count": shared_citations_count,
        }

    def score_document(self, doc_id: str) -> dict[str, float]:
        if doc_id not in self.docs:
            return {}
        return {
            cid: self.score_and_explain_pair(doc_id, cid)["score"]
            for cid in self.docs
            if cid != doc_id
        }

    def _match_query_concepts(self, query_text: str) -> list[str]:
        norm_query = normalize_entity_name(query_text)
        query_tokens = set(_TOKEN_RE.findall(norm_query))
        if not norm_query and not query_tokens:
            return []
        matched: list[str] = []
        for norm_name, cids in self.concept_by_norm.items():
            if not norm_name:
                continue
            name_tokens = set(_TOKEN_RE.findall(norm_name))
            if norm_name in norm_query or (name_tokens and name_tokens.issubset(query_tokens)):
                matched.extend(cids)
        return matched

    def score_and_explain_query(self, query_text: str, candidate_doc_id: str) -> dict[str, Any]:
        matched_cids = self._match_query_concepts(query_text)
        doc = self.docs[candidate_doc_id]
        if not matched_cids:
            return {
                "score": 0.0,
                "shared_concepts": [],
                "shared_relations": [],
                "shared_authors": [],
                "citation_link": None,
                "shared_citations_count": 0,
            }
        matched_set = set(matched_cids)
        shared = matched_set & set(doc.concepts)
        denom = sum(self.concept_idf.get(cid, 1.0) for cid in matched_set)
        numer = sum(self.concept_idf.get(cid, 1.0) for cid in shared)
        score = numer / denom if denom > 0 else 0.0
        explained = sorted(
            (
                {
                    "canonical_id": cid,
                    "name": self.concept_info[cid]["name"],
                    "graph_type": self.concept_info[cid]["graph_type"],
                    "weight": round(self.concept_idf.get(cid, 1.0), 4),
                }
                for cid in shared
            ),
            key=lambda item: (-item["weight"], item["name"]),
        )
        return {
            "score": float(score),
            "shared_concepts": explained[:8],
            "shared_relations": [],
            "shared_authors": [],
            "citation_link": None,
            "shared_citations_count": 0,
        }

    def score_query(self, query_text: str) -> dict[str, float]:
        return {
            cid: self.score_and_explain_query(query_text, cid)["score"]
            for cid in self.docs
        }
