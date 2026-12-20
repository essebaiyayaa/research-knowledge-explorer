"""Gel SciER et lecture protégée de test / test_ood."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from rke.evaluation.io import sha256


PROTECTED_SPLITS = frozenset({"test", "test_ood"})
GitReader = Callable[[Path], str]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def git_head(project: Path) -> str:
    """Lit le commit courant. Aucune écriture Git."""

    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def git_tracked_status(project: Path) -> str:
    """État porcelain des seuls fichiers suivis."""

    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def freeze_path(project: Path) -> Path:
    return project / "artifacts" / "models" / "frozen_scier.json"


def reads_log_path(project: Path) -> Path:
    return project / "artifacts" / "models" / "test_reads.log"


def write_scier_freeze(
    project: Path,
    *,
    head_reader: GitReader = git_head,
    status_reader: GitReader = git_tracked_status,
) -> dict[str, Any]:
    """Écrit le gel SciER après le réglage dev, avant toute lecture de test."""

    model_root = project / "artifacts" / "models" / "scier"
    crf_frozen = json.loads((model_root / "crf" / "frozen.json").read_text(encoding="utf-8"))
    lr_frozen = json.loads((model_root / "logistic_regression" / "frozen.json").read_text(encoding="utf-8"))
    ner = project / "data" / "processed" / "scier" / "v1" / "ner"
    relations = project / "data" / "processed" / "scier" / "v1" / "relations"
    tracked = status_reader(project)
    payload = {
        "corpus": "scier",
        "frozen_at": _now(),
        "frozen_before_test": True,
        "commit": head_reader(project),
        "repo_clean": tracked.strip() == "",
        "tracked_status": tracked,
        "hyperparameters": {
            "crf": crf_frozen["hyperparameters"],
            "logistic_regression": lr_frozen["hyperparameters"],
        },
        "dev_f1": {
            "crf": crf_frozen["dev_f1"],
            "logistic_regression_mean": lr_frozen["dev_f1_mean"],
            "logistic_regression_std": lr_frozen["dev_f1_std"],
        },
        "seeds": lr_frozen["seeds"],
        "model_sha256": {
            "crf": crf_frozen["model_sha256"],
            "logistic_regression": lr_frozen["model_sha256"],
        },
        "data_sha256": {
            "ner_train": sha256(ner / "train.jsonl"),
            "ner_dev": sha256(ner / "dev.jsonl"),
            "relations_train": sha256(relations / "train.jsonl"),
            "relations_dev": sha256(relations / "dev.jsonl"),
        },
        "command": "python -m rke.cli freeze --corpus scier",
    }
    path = freeze_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _logged_splits(log_path: Path) -> set[str]:
    if not log_path.is_file():
        return set()
    splits: set[str] = set()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        splits.add(json.loads(line)["split"])
    return splits


def authorize_protected_read(
    project: Path,
    split: str,
    *,
    allow_reread: bool = False,
    head_reader: GitReader = git_head,
    status_reader: GitReader = git_tracked_status,
) -> dict[str, Any]:
    """Refuse une lecture de test ou test_ood hors protocole de gel."""

    if split not in PROTECTED_SPLITS:
        raise ValueError(f"Split protégé inconnu : {split}.")
    path = freeze_path(project)
    if not path.is_file():
        raise PermissionError("Le gel SciER est absent : lecture de test refusée.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    current_head = head_reader(project)
    if frozen.get("commit") != current_head:
        raise PermissionError(
            f"Le hash du gel ({frozen.get('commit')}) ne correspond pas au HEAD actuel ({current_head})."
        )
    if status_reader(project).strip():
        raise PermissionError("Le dépôt n'est pas propre : lecture de test refusée.")
    already = split in _logged_splits(reads_log_path(project))
    if already and not allow_reread:
        raise PermissionError(f"Le split {split} a déjà été lu. Relancer seulement avec --allow-reread.")
    return frozen


def log_protected_read(
    project: Path,
    split: str,
    command: str,
    file_path: Path,
    *,
    allow_reread: bool = False,
) -> dict[str, Any]:
    """Journalise une lecture autorisée de test ou test_ood."""

    record = {
        "timestamp": _now(),
        "split": split,
        "command": command,
        "path": str(file_path),
        "sha256": sha256(file_path),
        "allow_reread": allow_reread,
    }
    log_path = reads_log_path(project)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
