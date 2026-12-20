"""Inventaires de labels par corpus, lus depuis `configs/datasets/`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_dataset_labels(corpus: str, project_root: Path | None = None) -> dict[str, Any]:
    """Charge la configuration de labels du corpus déduit des fichiers gold."""

    root = project_root or PROJECT_ROOT
    path = root / "configs" / "datasets" / f"{corpus}_labels.json"
    if not path.is_file():
        raise ValueError(f"Configuration de labels introuvable pour le corpus {corpus} : {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("corpus") != corpus:
        raise ValueError(f"Le fichier {path} ne déclare pas le corpus {corpus}.")
    for field in ("entity_types", "relation_labels", "symmetric_relation_labels"):
        if field not in payload or not isinstance(payload[field], list):
            raise ValueError(f"Champ {field} absent de {path}.")
    unknown_symmetric = set(payload["symmetric_relation_labels"]) - set(payload["relation_labels"])
    if unknown_symmetric:
        raise ValueError(f"Labels symétriques hors inventaire pour {corpus} : {sorted(unknown_symmetric)}.")
    return payload
