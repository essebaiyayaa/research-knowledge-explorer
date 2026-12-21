"""Faux prédicteurs pour tester le branchement d'ingest-pdf, sans modèle entraîné."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rke.ids import build_entity_id, build_relation_id
from rke.inference.predictors import EntityRecord, NerPredictor, RelationPredictor, RelationRecord, SentenceRecord


class FakeNerPredictor(NerPredictor):
    """Prédit une entité Method sur le premier token de chaque phrase."""

    def __init__(self, model_path: str | None = None, **_kwargs: Any) -> None:
        self.model_path = model_path
        self.model_name = "fake_ner"
        self.model_version = "fixture-1"

    def predict(self, sentences: Sequence[SentenceRecord]) -> list[EntityRecord]:
        outputs: list[EntityRecord] = []
        for sentence in sentences:
            tokens = list(sentence["tokens"])
            if not tokens:
                continue
            outputs.append(
                {
                    "schema_version": "1.0",
                    "entity_id": build_entity_id(
                        sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], 0
                    ),
                    "canonical_id": None,
                    "doc_id": sentence["doc_id"],
                    "source_doc_id": sentence.get("source_doc_id"),
                    "sentence_id": sentence["sentence_id"],
                    "text": tokens[0],
                    "type": "Method",
                    "token_start": 0,
                    "token_end": 1,
                    "char_start": None,
                    "char_end": None,
                    "score": 0.91,
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "is_gold": False,
                }
            )
            if len(tokens) > 1:
                outputs.append(
                    {
                        "schema_version": "1.0",
                        "entity_id": build_entity_id(
                            sentence["corpus"],
                            sentence["split"],
                            sentence["doc_id"],
                            sentence["sentence_id"],
                            1,
                        ),
                        "canonical_id": None,
                        "doc_id": sentence["doc_id"],
                        "source_doc_id": sentence.get("source_doc_id"),
                        "sentence_id": sentence["sentence_id"],
                        "text": tokens[1],
                        "type": "Task",
                        "token_start": 1,
                        "token_end": 2,
                        "char_start": None,
                        "char_end": None,
                        "score": 0.87,
                        "model_name": self.model_name,
                        "model_version": self.model_version,
                        "is_gold": False,
                    }
                )
        return outputs


class FakeRelationPredictor(RelationPredictor):
    """Prédit USED-FOR entre les deux premières entités d'une phrase."""

    def __init__(self, model_path: str | None = None, **_kwargs: Any) -> None:
        self.model_path = model_path
        self.model_name = "fake_re"
        self.model_version = "fixture-1"

    def predict(
        self, sentence: SentenceRecord, entities: Sequence[EntityRecord]
    ) -> list[RelationRecord]:
        if len(entities) < 2:
            return []
        head, tail = entities[0], entities[1]
        return [
            {
                "schema_version": "1.0",
                "relation_id": build_relation_id(
                    sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], 0
                ),
                "head_entity_id": head["entity_id"],
                "tail_entity_id": tail["entity_id"],
                "label": "USED-FOR",
                "score": 0.88,
                "evidence_sentence": str(sentence.get("text") or " ".join(sentence["tokens"])),
                "page": sentence.get("page"),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "is_gold": False,
            }
        ]


class MissingScoreNerPredictor(FakeNerPredictor):
    """Même prédiction que FakeNerPredictor, sans le champ score."""

    def predict(self, sentences: Sequence[SentenceRecord]) -> list[EntityRecord]:
        rows = super().predict(sentences)
        for row in rows:
            row.pop("score", None)
        return rows


class NotAPredictor:
    """Classe volontairement hors interface, pour le test de refus de chargement."""

    def predict(self, *_args: Any, **_kwargs: Any) -> list[Mapping[str, Any]]:
        return []
