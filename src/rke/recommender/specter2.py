"""Recommandation sémantique par embeddings SPECTER2 (allenai/specter2_base)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from rke.recommender.corpus import DocumentRecord


DEFAULT_SPECTER2_MODEL = "allenai/specter2_base"


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class Specter2Recommender:
    """Encodeur SPECTER2 avec pooling [CLS], normalisation L2 et cache incrémental."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_SPECTER2_MODEL,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._embed_fn = embed_fn
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch_device: Any = None
        self.doc_ids: list[str] = []
        self._doc_index: dict[str, int] = {}
        self._hashes: dict[str, str] = {}
        self.embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def _ensure_model(self) -> None:
        if self._embed_fn is not None or self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device in ("", "auto"):
            self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._torch_device = torch.device(self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self._torch_device).eval()

    def _sep_token(self) -> str:
        if self._tokenizer is not None and getattr(self._tokenizer, "sep_token", None):
            return f" {self._tokenizer.sep_token} "
        return " [SEP] "

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self.embeddings.shape[1] if self.embeddings.ndim == 2 and self.embeddings.shape[1] > 0 else 0
            return np.zeros((0, dim), dtype=np.float32)
        if self._embed_fn is not None:
            return _l2_normalize(np.asarray(self._embed_fn(texts), dtype=np.float32))

        import torch

        self._ensure_model()
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[start : start + self.batch_size])
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                encoded = {k: v.to(self._torch_device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                cls_vec = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()
                chunks.append(cls_vec)
        return _l2_normalize(np.vstack(chunks))

    def fit(
        self,
        documents: Sequence[DocumentRecord],
        *,
        cache_dir: Path | None = None,
    ) -> "Specter2Recommender":
        """Calcule (ou recharge depuis le cache) les embeddings SPECTER2 des documents."""

        cached_vecs: dict[str, np.ndarray] = {}
        cached_hashes: dict[str, str] = {}
        if cache_dir is not None and (cache_dir / "specter2_embeddings.npy").is_file() and (cache_dir / "specter2_meta.json").is_file():
            meta = json.loads((cache_dir / "specter2_meta.json").read_text(encoding="utf-8"))
            if meta.get("model_name") == self.model_name:
                old_vecs = np.load(cache_dir / "specter2_embeddings.npy")
                old_ids = meta.get("doc_ids") or []
                old_hashes = meta.get("hashes") or {}
                if len(old_ids) == len(old_vecs):
                    for idx, did in enumerate(old_ids):
                        cached_vecs[did] = old_vecs[idx]
                        if did in old_hashes:
                            cached_hashes[did] = old_hashes[did]

        sep = self._sep_token()
        ordered_ids: list[str] = []
        ordered_hashes: dict[str, str] = {}
        to_encode_ids: list[str] = []
        to_encode_texts: list[str] = []

        for doc in documents:
            text = doc.specter_text(sep_token=sep) or doc.doc_id
            digest = _text_hash(text)
            ordered_ids.append(doc.doc_id)
            ordered_hashes[doc.doc_id] = digest
            if doc.doc_id not in cached_vecs or cached_hashes.get(doc.doc_id) != digest:
                to_encode_ids.append(doc.doc_id)
                to_encode_texts.append(text)

        if to_encode_texts:
            new_vecs = self.encode_texts(to_encode_texts)
            for idx, did in enumerate(to_encode_ids):
                cached_vecs[did] = new_vecs[idx]

        self.doc_ids = ordered_ids
        self._doc_index = {did: idx for idx, did in enumerate(self.doc_ids)}
        self._hashes = ordered_hashes
        if self.doc_ids:
            self.embeddings = _l2_normalize(np.vstack([cached_vecs[did] for did in self.doc_ids]))
        else:
            self.embeddings = np.zeros((0, 0), dtype=np.float32)

        if cache_dir is not None and to_encode_texts:
            self.save(cache_dir)
        return self

    def score_document(self, doc_id: str) -> dict[str, float]:
        if self.embeddings.size == 0 or doc_id not in self._doc_index:
            return {}
        idx = self._doc_index[doc_id]
        sims = self.embeddings @ self.embeddings[idx]
        return {
            cid: max(0.0, float(sims[i]))
            for i, cid in enumerate(self.doc_ids)
            if cid != doc_id
        }

    def score_query(self, query_text: str) -> dict[str, float]:
        if self.embeddings.size == 0 or not query_text.strip():
            return {cid: 0.0 for cid in self.doc_ids}
        q_vec = self.encode_texts([query_text.strip()])[0]
        sims = self.embeddings @ q_vec
        return {cid: max(0.0, float(sims[i])) for i, cid in enumerate(self.doc_ids)}

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "specter2_embeddings.npy", self.embeddings)
        meta = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "doc_ids": self.doc_ids,
            "hashes": self._hashes,
        }
        (directory / "specter2_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return directory

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        device: str = "auto",
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> "Specter2Recommender":
        meta = json.loads((directory / "specter2_meta.json").read_text(encoding="utf-8"))
        instance = cls(
            model_name=meta.get("model_name", DEFAULT_SPECTER2_MODEL),
            device=device,
            max_length=int(meta.get("max_length", 512)),
            embed_fn=embed_fn,
        )
        instance.doc_ids = list(meta.get("doc_ids") or [])
        instance._doc_index = {did: idx for idx, did in enumerate(instance.doc_ids)}
        instance._hashes = dict(meta.get("hashes") or {})
        instance.embeddings = np.load(directory / "specter2_embeddings.npy")
        return instance
