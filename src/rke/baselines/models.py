"""Prédicteurs CRF et régression logistique sérialisables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd
import sklearn_crfsuite
import spacy

from rke.baselines.candidates import candidate_pairs_from_entities
from rke.baselines.features import crf_sentence_features, relation_feature_row
from rke.evaluation.ner import decode_iob2_strict
from rke.ids import build_entity_id, build_relation_id
from rke.inference.predictors import EntityRecord, NerPredictor, RelationPredictor, RelationRecord, SentenceRecord


def mean_span_marginal(
    token_marginals: Sequence[Mapping[str, float]], tags: Sequence[str], start: int, end: int
) -> float:
    """Moyenne des marginales du label BIO prédit sur le span.

    Cette règle est celle du contrat de données : chaque token contribue avec
    la probabilité de son propre tag prédit (`B-Type`, puis `I-Type`).
    """

    if not 0 <= start < end <= len(tags) or len(token_marginals) != len(tags):
        raise ValueError("Bornes ou marginales du span incohérentes.")
    return sum(token_marginals[index].get(tags[index], 0.0) for index in range(start, end)) / (end - start)


def sentence_text(sentence: Mapping[str, Any]) -> str:
    return str(sentence.get("text") or " ".join(sentence["tokens"]))


class CrfNerPredictor(NerPredictor):
    def __init__(
        self,
        model: sklearn_crfsuite.CRF,
        nlp: spacy.language.Language,
        model_version: str,
        seed: int,
    ):
        self.model = model
        self.nlp = nlp
        self.model_version = model_version
        self.seed = seed

    @classmethod
    def load(cls, path: Path) -> "CrfNerPredictor":
        bundle = joblib.load(path)
        return cls(bundle["model"], spacy.load(bundle["spacy_model"]), bundle["model_version"], bundle["seed"])

    def _decode(self, sentences: Sequence[SentenceRecord]) -> tuple[list[list[str]], list[list[dict[str, float]]]]:
        features = [crf_sentence_features(list(sentence["tokens"]), self.nlp) for sentence in sentences]
        tags = [list(row) for row in self.model.predict(features)]
        marginals = self.model.predict_marginals(features)
        return tags, marginals

    def predict_rows(self, sentences: Sequence[SentenceRecord]) -> list[dict[str, Any]]:
        tags, marginals = self._decode(sentences)
        rows: list[dict[str, Any]] = []
        for sentence, sentence_tags, sentence_marginals in zip(sentences, tags, marginals):
            spans, _invalid = decode_iob2_strict(sentence_tags)
            entities = []
            for span in spans:
                start, end = span["token_start"], span["token_end"]
                entities.append(
                    {
                        "token_start": start,
                        "token_end": end,
                        "type": span["type"],
                        "score": mean_span_marginal(sentence_marginals, sentence_tags, start, end),
                    }
                )
            rows.append(
                {
                    "example_id": f"{sentence['corpus']}/{sentence['split']}/{sentence['doc_id']}/{sentence['sentence_id']}",
                    "bio_tags": sentence_tags,
                    "entities": entities,
                    "model_name": "crf",
                    "model_version": self.model_version,
                    "seed": self.seed,
                }
            )
        return rows

    def predict(self, sentences: Sequence[SentenceRecord]) -> list[EntityRecord]:
        outputs: list[EntityRecord] = []
        tags, marginals = self._decode(sentences)
        for sentence, sentence_tags, sentence_marginals in zip(sentences, tags, marginals):
            spans, _invalid = decode_iob2_strict(sentence_tags)
            for index, span in enumerate(spans):
                start, end = span["token_start"], span["token_end"]
                outputs.append(
                    {
                        "schema_version": "1.0",
                        "entity_id": build_entity_id(
                            sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], index
                        ),
                        "canonical_id": None,
                        "doc_id": sentence["doc_id"],
                        "source_doc_id": sentence.get("source_doc_id"),
                        "sentence_id": sentence["sentence_id"],
                        "text": " ".join(sentence["tokens"][start:end]),
                        "type": span["type"],
                        "token_start": start,
                        "token_end": end,
                        "char_start": None,
                        "char_end": None,
                        "score": mean_span_marginal(sentence_marginals, sentence_tags, start, end),
                        "model_name": "crf",
                        "model_version": self.model_version,
                        "is_gold": False,
                    }
                )
        return outputs


class LogisticRelationPredictor(RelationPredictor):
    def __init__(self, bundle: Mapping[str, Any]):
        self.bundle = bundle

    @classmethod
    def load(cls, path: Path) -> "LogisticRelationPredictor":
        return cls(joblib.load(path))

    def _frame(self, pairs: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame([relation_feature_row(pair) for pair in pairs])

    def predict_pairs(self, pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not pairs:
            return []
        preprocessor = self.bundle["preprocessor"]
        classifier = self.bundle["classifier"]
        encoder = self.bundle["label_encoder"]
        threshold = float(self.bundle["rejection_threshold"])
        matrix = preprocessor.transform(self._frame(pairs))
        probabilities = classifier.predict_proba(matrix)
        encoded_classes = list(classifier.classes_)
        rows: list[dict[str, Any]] = []
        for pair, vector in zip(pairs, probabilities):
            best = int(vector.argmax())
            label = str(encoder.inverse_transform([encoded_classes[best]])[0])
            score = float(vector[best])
            if label != "no_relation" and score < threshold:
                no_relation_index = encoded_classes.index(int(encoder.transform(["no_relation"])[0]))
                label = "no_relation"
                score = float(vector[no_relation_index])
            rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "label": label,
                    "score": score,
                    "model_name": "logistic_regression",
                    "model_version": self.bundle["model_version"],
                    "seed": self.bundle["seed"],
                }
            )
        return rows

    def predict(self, sentence: SentenceRecord, entities: Sequence[EntityRecord]) -> list[RelationRecord]:
        pairs = candidate_pairs_from_entities(sentence, entities)
        predictions = self.predict_pairs(pairs)
        by_id = {pair["pair_id"]: pair for pair in pairs}
        results: list[RelationRecord] = []
        relation_index = 0
        for row in predictions:
            if row["label"] == "no_relation":
                continue
            pair = by_id[row["pair_id"]]
            results.append(
                {
                    "schema_version": "1.0",
                    "relation_id": build_relation_id(
                        sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], relation_index
                    ),
                    "head_entity_id": pair["head"]["entity_id"],
                    "tail_entity_id": pair["tail"]["entity_id"],
                    "label": row["label"],
                    "score": row["score"],
                    "evidence_sentence": sentence_text(sentence),
                    "page": None,
                    "model_name": "logistic_regression",
                    "model_version": self.bundle["model_version"],
                    "is_gold": False,
                }
            )
            relation_index += 1
        return results
