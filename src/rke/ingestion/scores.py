"""Scores de paires avant seuil, sans modifier les prédicteurs de baseline."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def unthresholded_pair_scores(predictor: Any, pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Retourne le meilleur label et son score avant le seuil de rejet."""

    if not pairs or not hasattr(predictor, "bundle") or not hasattr(predictor, "_frame"):
        return []
    bundle = predictor.bundle
    preprocessor = bundle["preprocessor"]
    classifier = bundle["classifier"]
    encoder = bundle["label_encoder"]
    matrix = preprocessor.transform(predictor._frame(pairs))
    probabilities = classifier.predict_proba(matrix)
    encoded_classes = list(classifier.classes_)
    rows: list[dict[str, Any]] = []
    for pair, vector in zip(pairs, probabilities):
        best = int(vector.argmax())
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "label": str(encoder.inverse_transform([encoded_classes[best]])[0]),
                "score": float(vector[best]),
                "model_name": "logistic_regression",
                "model_version": bundle["model_version"],
                "seed": bundle["seed"],
            }
        )
    return rows
