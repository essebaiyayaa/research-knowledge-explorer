"""Entrées/sorties reproductibles de l'évaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Fichier JSONL introuvable : {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_deduplicate(rows: Iterable[Mapping[str, Any]], key: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Conserve un doublon exact et refuse deux contenus sous le même identifiant."""

    output: dict[str, dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []
    for row in rows:
        if key not in row:
            raise ValueError(f"Champ obligatoire absent : {key}.")
        identifier = str(row[key])
        current = output.get(identifier)
        copied = dict(row)
        if current is None:
            output[identifier] = copied
        elif current == copied:
            warnings.append({"kind": "exact_duplicate", "identifier": identifier})
        else:
            raise ValueError(f"Doublon contradictoire pour {key}={identifier}.")
    return output, warnings


def id_split(identifier: str) -> tuple[str, str]:
    parts = identifier.split("/", 3)
    if len(parts) != 4:
        raise ValueError(f"Identifiant stable invalide : {identifier}.")
    return parts[0], parts[1]
