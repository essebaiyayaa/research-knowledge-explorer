"""Production des rapports communs d'évaluation."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from rke.evaluation.io import sha256, write_jsonl


def _code_version(project_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def write_report(
    output: Path,
    metrics: Mapping[str, Any],
    errors: Iterable[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    inputs: Iterable[Path],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": metrics, "metadata": {**metadata, "created_at": datetime.now(UTC).isoformat(), "code_version": _code_version(metadata["project_root"])}}
    payload["metadata"]["input_sha256"] = {str(path): sha256(path) for path in inputs if path.is_file()}
    payload["metadata"].pop("project_root", None)
    (output / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(output / "errors.jsonl", errors)
    per_label = metrics.get("per_type") or metrics.get("per_label") or {}
    with (output / "per_label.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "precision", "recall", "f1", "tp", "fp", "fn"])
        writer.writeheader()
        for label, values in sorted(per_label.items()):
            writer.writerow({"label": label, **values})
    confusion = metrics.get("confusion_tags") or metrics.get("pair_confusion") or {}
    with (output / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["gold", "predicted", "count"])
        writer.writeheader()
        for gold, predicted_counts in sorted(confusion.items()):
            for predicted, count in sorted(predicted_counts.items()):
                writer.writerow({"gold": gold, "predicted": predicted, "count": count})
    primary = metrics.get("strict", metrics)
    summary = [
        "# Rapport d'évaluation",
        "",
        f"- Corpus : {metadata.get('corpus', 'inconnu')}",
        f"- Split : {metadata.get('split', 'inconnu')}",
        f"- Commande : {metadata.get('command', '')}",
        f"- Truth : {metadata.get('truth', 'non applicable')}",
        f"- Min score : {metadata.get('min_score', 'aucun')}",
        f"- Modèles : {', '.join(metadata.get('models', [])) or 'aucun'}",
        f"- Horodatage : {payload['metadata']['created_at']}",
        f"- Version du code : {payload['metadata']['code_version']}",
        f"- Fichiers lus (SHA-256) : {len(payload['metadata']['input_sha256'])}",
        f"- Precision : {primary.get('precision', 0.0):.6f}",
        f"- Rappel : {primary.get('recall', 0.0):.6f}",
        f"- F1 : {primary.get('f1', 0.0):.6f}",
        "",
        "Les scores macro sont secondaires ; la métrique principale est le F1 micro strict.",
    ]
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
