"""Prédicteurs par défaut : baselines SciERC déjà entraînées."""

from __future__ import annotations

from pathlib import Path

from rke.baselines.models import CrfNerPredictor, LogisticRelationPredictor
from rke.inference.predictors import NerPredictor, RelationPredictor


def load_scierc_baselines(project: Path, seed: int = 11) -> tuple[NerPredictor, RelationPredictor]:
    """Charge le CRF et la LR SciERC. Aucun autre modèle n'est appelé."""

    crf_path = project / "artifacts" / "models" / "crf" / "crf.joblib"
    lr_path = project / "artifacts" / "models" / "logistic_regression" / f"lr_seed_{seed}.joblib"
    if not crf_path.is_file() or not lr_path.is_file():
        raise FileNotFoundError("Les baselines SciERC entraînées sont absentes.")
    return CrfNerPredictor.load(crf_path), LogisticRelationPredictor.load(lr_path)
