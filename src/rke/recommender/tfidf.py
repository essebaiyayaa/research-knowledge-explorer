"""Recommandation basée sur le contenu via TF-IDF et similarité cosinus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rke.recommender.corpus import DocumentRecord


class TfidfRecommender:
    """Index TF-IDF sur les documents scientifiques (unigrammes + bigrammes)."""

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 25000,
        min_df: int = 1,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            stop_words="english",
            sublinear_tf=True,
            max_features=max_features,
            min_df=min_df,
        )
        self.doc_ids: list[str] = []
        self._doc_index: dict[str, int] = {}
        self.matrix: Any = None
        self._feature_names: np.ndarray | None = None

    def fit(self, documents: Sequence[DocumentRecord]) -> "TfidfRecommender":
        self.doc_ids = [doc.doc_id for doc in documents]
        self._doc_index = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        texts = [doc.tfidf_text() or doc.doc_id for doc in documents]
        self.matrix = self.vectorizer.fit_transform(texts)
        self._feature_names = self.vectorizer.get_feature_names_out()
        return self

    def score_document(self, doc_id: str) -> dict[str, float]:
        if self.matrix is None or doc_id not in self._doc_index:
            return {}
        idx = self._doc_index[doc_id]
        sims = (self.matrix @ self.matrix[idx].T).toarray().ravel()
        return {
            cid: max(0.0, float(sims[i]))
            for i, cid in enumerate(self.doc_ids)
            if cid != doc_id
        }

    def score_query(self, query_text: str) -> dict[str, float]:
        if self.matrix is None or not query_text.strip():
            return {cid: 0.0 for cid in self.doc_ids}
        q_vec = self.vectorizer.transform([query_text])
        sims = (self.matrix @ q_vec.T).toarray().ravel()
        return {cid: max(0.0, float(sims[i])) for i, cid in enumerate(self.doc_ids)}

    def explain_terms(
        self,
        query: str | None,
        candidate_doc_id: str,
        *,
        source_doc_id: str | None = None,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Retourne les termes TF-IDF communs contribuant le plus à la similarité."""

        if self.matrix is None or self._feature_names is None or candidate_doc_id not in self._doc_index:
            return []
        cand_vec = self.matrix[self._doc_index[candidate_doc_id]]
        if source_doc_id is not None and source_doc_id in self._doc_index:
            q_vec = self.matrix[self._doc_index[source_doc_id]]
        elif query:
            q_vec = self.vectorizer.transform([query])
        else:
            return []
        product = q_vec.multiply(cand_vec)
        if product.nnz == 0:
            return []
        order = np.argsort(-product.data)[:top_n]
        return [
            {
                "term": str(self._feature_names[product.indices[idx]]),
                "weight": round(float(product.data[idx]), 4),
            }
            for idx in order
        ]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "matrix": self.matrix}, directory / "tfidf.joblib")
        (directory / "tfidf_doc_ids.json").write_text(
            json.dumps(self.doc_ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory: Path) -> "TfidfRecommender":
        instance = cls()
        payload = joblib.load(directory / "tfidf.joblib")
        instance.vectorizer = payload["vectorizer"]
        instance.matrix = payload["matrix"]
        instance._feature_names = instance.vectorizer.get_feature_names_out()
        instance.doc_ids = json.loads((directory / "tfidf_doc_ids.json").read_text(encoding="utf-8"))
        instance._doc_index = {doc_id: idx for idx, doc_id in enumerate(instance.doc_ids)}
        return instance
