"""Chargement de prédicteurs par chemin d'import `package.module:Classe`."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Mapping

from rke.inference.predictors import NerPredictor, RelationPredictor


class PredictorLoadError(ValueError):
    """Le prédicteur désigné ne peut pas être chargé."""


def parse_import_path(path: str) -> tuple[str, str]:
    text = (path or "").strip()
    if text.count(":") != 1:
        raise PredictorLoadError(
            f"Chemin d'import invalide : {path!r}. Attendu : package.module:NomDeClasse."
        )
    module_name, class_name = text.split(":")
    if not module_name or not class_name:
        raise PredictorLoadError(
            f"Chemin d'import invalide : {path!r}. Attendu : package.module:NomDeClasse."
        )
    return module_name, class_name


def parse_predictor_args(values: list[str] | tuple[str, ...] | str | None) -> dict[str, str]:
    if values is None or values == "":
        return {}
    if isinstance(values, str):
        items = [part.strip() for part in values.split(",") if part.strip()]
    else:
        items = [str(item).strip() for item in values if str(item).strip()]
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise PredictorLoadError(
                f"Argument de prédicteur invalide : {item!r}. Attendu : cle=valeur."
            )
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise PredictorLoadError(
                f"Argument de prédicteur invalide : {item!r}. Attendu : cle=valeur."
            )
        parsed[key] = value
    return parsed


def _ensure_import_roots(project: Path | None) -> None:
    roots = [Path.cwd()]
    if project is not None:
        roots.append(project)
    for root in roots:
        text = str(root.resolve())
        if text not in sys.path:
            sys.path.insert(0, text)


def load_predictor_class(path: str, expected: type, *, project: Path | None = None) -> type:
    _ensure_import_roots(project)
    module_name, class_name = parse_import_path(path)
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise PredictorLoadError(f"Module introuvable pour {path!r} : {error}") from error
    try:
        loaded = getattr(module, class_name)
    except AttributeError as error:
        raise PredictorLoadError(f"Classe introuvable : {path!r}.") from error
    if not isinstance(loaded, type):
        raise PredictorLoadError(f"{path!r} ne désigne pas une classe.")
    if not issubclass(loaded, expected):
        raise PredictorLoadError(
            f"{path!r} n'hérite pas de {expected.__name__}."
        )
    return loaded


def instantiate_predictor(cls: type, arguments: Mapping[str, Any] | None = None) -> Any:
    kwargs = dict(arguments or {})
    try:
        return cls(**kwargs)
    except TypeError as error:
        raise PredictorLoadError(
            f"Le constructeur de {cls.__module__}:{cls.__name__} a refusé les arguments {sorted(kwargs)} : {error}"
        ) from error


def load_ner_predictor(
    path: str, arguments: Mapping[str, Any] | None = None, *, project: Path | None = None
) -> NerPredictor:
    cls = load_predictor_class(path, NerPredictor, project=project)
    predictor = instantiate_predictor(cls, arguments)
    if not isinstance(predictor, NerPredictor):
        raise PredictorLoadError(f"{path!r} n'hérite pas de NerPredictor.")
    return predictor


def load_relation_predictor(
    path: str, arguments: Mapping[str, Any] | None = None, *, project: Path | None = None
) -> RelationPredictor:
    cls = load_predictor_class(path, RelationPredictor, project=project)
    predictor = instantiate_predictor(cls, arguments)
    if not isinstance(predictor, RelationPredictor):
        raise PredictorLoadError(f"{path!r} n'hérite pas de RelationPredictor.")
    return predictor
