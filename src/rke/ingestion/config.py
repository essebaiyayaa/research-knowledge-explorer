"""Lecture de configs/ingestion.yaml sans dépendance YAML supplémentaire."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _parse_scalar(value: str) -> Any:
    text = value.strip()
    if text in {"true", "True"}:
        return True
    if text in {"false", "False"}:
        return False
    if text in {"null", "None", ""}:
        return None
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text.strip("\"'")


def load_ingestion_config(path: Path) -> dict[str, Any]:
    """Lit un YAML plat `clé: valeur`."""

    payload: dict[str, Any] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Ligne de configuration invalide : {raw}")
        key, value = line.split(":", 1)
        payload[key.strip()] = _parse_scalar(value)
    required = (
        "grobid_url",
        "grobid_image",
        "timeout_seconds",
        "max_retries",
        "retry_backoff_seconds",
        "max_pdf_bytes",
        "section_mode",
        "min_selected_sentences",
        "key_section_keywords",
        "key_section_exclude",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Clés de configuration absentes : {missing}")
    if payload["section_mode"] not in {"abstract_only", "key_sections", "full_text"}:
        raise ValueError(f"section_mode inconnu : {payload['section_mode']}")
    return payload
