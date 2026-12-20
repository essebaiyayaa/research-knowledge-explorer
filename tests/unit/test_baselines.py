"""Tests calculables des baselines, sans corpus SciERC réel."""

from __future__ import annotations

import joblib
import pytest
import spacy

from rke.baselines.candidates import candidate_pairs_from_entities
from rke.baselines.features import (
    corpus_doc,
    crf_sentence_features,
    refuse_gold_feature,
    relation_feature_row,
    relation_structural_features,
    relation_text,
    token_shape,
)
from rke.baselines.models import CrfNerPredictor, LogisticRelationPredictor, mean_span_marginal
from rke.baselines.train import _fit_lr


def _pair(label: str, pair_id: str) -> dict[str, object]:
    return {
        "pair_id": pair_id,
        "label": label,
        "tokens": ["neural", "using", "accuracy"],
        "text": "neural using accuracy",
        "tokens_between": ["using"],
        "head": {"text": "neural", "type": "Method", "token_start": 0, "token_end": 1, "entity_id": "scierc/train/d/0#e0"},
        "tail": {"text": "accuracy", "type": "Metric", "token_start": 2, "token_end": 3, "entity_id": "scierc/train/d/0#e1"},
        "distance": 1,
        "e1_before_e2": True,
        "spans_overlap": False,
        "gold_relation_id": "scierc/train/d/0#r0" if label != "no_relation" else None,
    }


def test_crf_features_are_hand_computable_on_three_tokens() -> None:
    """`Neural` : minuscules, forme Xxxx, préfixe `ne`, voisin `model`, début de phrase."""
    nlp = spacy.blank("en")
    tokens = ["Neural", "model", "2"]
    features = crf_sentence_features(tokens, nlp)
    first = features[0]
    assert first["word.lower"] == "neural"
    assert first["shape"] == "Xxxx"
    assert first["prefix2"] == "ne"
    assert first["prefix3"] == "neu"
    assert first["prefix4"] == "neur"
    assert first["suffix2"] == "al"
    assert first["suffix3"] == "ral"
    assert first["suffix4"] == "ural"
    assert first["has_digit"] is False
    assert first["has_hyphen"] is False
    assert first["word+1.lower"] == "model"
    assert first["word+2.lower"] == "2"
    assert first["is_first"] is True and first["is_last"] is False
    assert features[1]["shape"] == "xxx"
    assert features[2]["shape"] == "ddd"
    assert features[2]["has_digit"] is True
    assert features[2]["is_last"] is True
    assert token_shape("HMM") == "XXX"
    assert token_shape("BiLSTM") == "mixte"
    assert token_shape("state-of-the-art") == "xxx"
    assert token_shape("ResNet50") == "mixte"


def test_crf_features_keep_token_alignment_and_window() -> None:
    """Trois tokens donnent trois dictionnaires ; le voisin de `Neural` est `model`."""
    nlp = spacy.blank("en")
    tokens = ["Neural", "model", "2"]
    doc = corpus_doc(nlp, tokens)
    features = crf_sentence_features(tokens, nlp)
    assert [token.text for token in doc] == tokens
    assert len(features) == len(tokens)
    assert features[0]["word+1.lower"] == "model"
    assert features[0]["is_first"] is True and features[-1]["is_last"] is True


def test_pos_is_aligned_without_retokenization() -> None:
    """`don't` reste un seul token du corpus ; POS a exactement trois positions."""
    nlp = spacy.load("en_core_web_sm")
    tokens = ["Graph", "don't", "."]
    doc = corpus_doc(nlp, tokens)
    features = crf_sentence_features(tokens, nlp)
    assert [token.text for token in doc] == tokens
    assert len(doc) == 3
    assert len(features) == 3
    assert all(feature["pos"] for feature in features)
    assert features[0]["pos+1"] == features[1]["pos"]


def test_entity_score_is_mean_of_predicted_tag_marginals() -> None:
    """(0,90 + 0,60) / 2 = 0,75 pour B-Method puis I-Method."""
    score = mean_span_marginal(
        [{"B-Method": 0.90}, {"I-Method": 0.60}], ["B-Method", "I-Method"], 0, 2
    )
    assert score == 0.75


def test_relation_features_do_not_include_gold_label() -> None:
    """Changer `USED-FOR` en `FEATURE-OF` ne change ni le texte ni les features."""
    pair = _pair("USED-FOR", "scierc/train/d/0#p0-1")
    other = _pair("FEATURE-OF", "scierc/train/d/0#p0-1")
    assert relation_text(pair) == relation_text(other)
    assert relation_feature_row(pair) == relation_feature_row(other)
    assert "USED-FOR" not in relation_text(pair)
    structure = relation_structural_features(pair)
    assert structure["head_type"] == "Method" and structure["distance"] == 1
    assert "BETWEEN using" in relation_text(pair)
    assert "[HEAD_Method]" in relation_text(pair)
    assert "[TAIL_Metric]" in relation_text(pair)


def test_feature_that_reads_gold_is_refused() -> None:
    """Le nom `label` est refusé avant tout calcul de feature."""
    with pytest.raises(ValueError, match="gold"):
        refuse_gold_feature("label")
    with pytest.raises(ValueError, match="gold"):
        refuse_gold_feature("gold_relation_id")


def test_lr_sampling_is_reproducible_and_loaded_artifact_predicts(tmp_path) -> None:
    """Même seed, mêmes probabilités ; l'artefact rechargé prédit les deux paires."""
    rows = [_pair("USED-FOR", "scierc/train/d/0#p0-1"), _pair("no_relation", "scierc/train/d/0#p1-0")]
    params = {"negative_ratio": None, "C": 1.0, "class_weight": None, "rejection_threshold": 0.0}
    first = _fit_lr(rows, params, 7)
    second = _fit_lr(rows, params, 7)
    predictor = LogisticRelationPredictor(first)
    assert predictor.predict_pairs(rows) == LogisticRelationPredictor(second).predict_pairs(rows)
    path = tmp_path / "lr.joblib"
    joblib.dump(first, path)
    loaded = LogisticRelationPredictor.load(path)
    predicted = loaded.predict_pairs(rows)
    assert len(predicted) == 2
    assert "label_encoder" in first and "preprocessor" in first and "classifier" in first
    sentence = {
        "corpus": "scierc",
        "split": "train",
        "doc_id": "d",
        "sentence_id": "0",
        "tokens": ["neural", "using", "accuracy"],
        "text": "neural using accuracy",
    }
    entities = [
        {**rows[0]["head"], "schema_version": "1.0", "doc_id": "d", "sentence_id": "0", "score": 0.9, "model_name": "crf", "model_version": "t", "is_gold": False, "char_start": None, "char_end": None, "canonical_id": None},
        {**rows[0]["tail"], "schema_version": "1.0", "doc_id": "d", "sentence_id": "0", "score": 0.8, "model_name": "crf", "model_version": "t", "is_gold": False, "char_start": None, "char_end": None, "canonical_id": None},
    ]
    relations = loaded.predict(sentence, entities)
    assert all(row["label"] != "no_relation" for row in relations)
    pairs = candidate_pairs_from_entities(sentence, entities)
    assert len(pairs) == 2
    assert {pair["pair_id"] for pair in pairs} == {"scierc/train/d/0#p0-1", "scierc/train/d/0#p1-0"}


def test_crf_predictor_uses_predicted_tags_and_marginals() -> None:
    """Le faux CRF prédit un span Method score 0,8, sans dépendre d'un label gold."""

    class FakeCrf:
        def predict(self, features):
            return [["B-Method", "I-Method"] for _ in features]

        def predict_marginals(self, features):
            return [[{"B-Method": 0.8}, {"I-Method": 0.8}] for _ in features]

    predictor = CrfNerPredictor(FakeCrf(), spacy.blank("en"), "test", 1)
    sentence = {"corpus": "scierc", "split": "dev", "doc_id": "d", "source_doc_id": "d", "sentence_id": "0", "tokens": ["neural", "model"]}
    predicted = predictor.predict([sentence])
    rows = predictor.predict_rows([sentence])
    assert predicted[0]["text"] == "neural model"
    assert predicted[0]["score"] == 0.8
    assert rows[0]["bio_tags"] == ["B-Method", "I-Method"]
    assert rows[0]["entities"][0]["score"] == 0.8
