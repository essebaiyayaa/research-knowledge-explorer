"""Tokenisation des phrases d'ingestion, distincte des corpus d'entraînement."""

from __future__ import annotations

from typing import Any

import spacy


_NLP = None


def _nlp() -> spacy.language.Language:
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def tokenize_exact_text(text: str) -> tuple[list[str], list[list[int]]]:
    """Découpe le texte GROBID sans le reconstruire."""

    doc = _nlp().make_doc(text)
    tokens: list[str] = []
    offsets: list[list[int]] = []
    for token in doc:
        if not token.text:
            continue
        tokens.append(token.text)
        offsets.append([token.idx, token.idx + len(token.text)])
    return tokens, offsets


def sentence_record(
    *,
    doc_id: str,
    source_doc_id: str,
    sentence_id: str,
    text: str,
    section: str | None,
    page: int | None,
    source: str,
) -> dict[str, Any] | None:
    tokens, offsets = tokenize_exact_text(text)
    if not tokens:
        return None
    return {
        "schema_version": "1.0",
        "corpus": "ingestion",
        "split": "inference",
        "doc_id": doc_id,
        "source_doc_id": source_doc_id,
        "sentence_id": sentence_id,
        "tokens": tokens,
        "text": text,
        "token_char_offsets": offsets,
        "section": section,
        "page": page,
        "source": source,
    }
