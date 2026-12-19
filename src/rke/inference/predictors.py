"""Interfaces stables entre l'ingestion et les modèles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

SentenceRecord = Mapping[str, Any]
EntityRecord = dict[str, Any]
RelationRecord = dict[str, Any]


class NerPredictor(ABC):
    """Produit des entités au format entity_record."""

    @abstractmethod
    def predict(self, sentences: Sequence[SentenceRecord]) -> list[EntityRecord]:
        """Prédit les entités des phrases fournies."""


class RelationPredictor(ABC):
    """Produit des relations au format relation_record."""

    @abstractmethod
    def predict(
        self, sentence: SentenceRecord, entities: Sequence[EntityRecord]
    ) -> list[RelationRecord]:
        """Prédit les relations entre les entités d'une phrase."""
