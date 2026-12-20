"""Normalisation des métadonnées d'ingestion, sans toucher au texte des phrases."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


ARXIV_NEW = re.compile(
    r"(?:arxiv\s*[:\s]*)?(?P<id>\d{4}\.\d{4,5})(?:v(?P<version>\d+))?(?:\[(?P<category>[^\]]+)\])?",
    re.IGNORECASE,
)
ARXIV_OLD = re.compile(
    r"(?:arxiv\s*[:\s]*)?(?P<category>[a-z\-]+(?:\.[A-Za-z\-]+)?)\/(?P<id>\d{7})(?:v(?P<version>\d+))?",
    re.IGNORECASE,
)
APPENDIX_TITLE = re.compile(
    r"^(?:appendix\b|[A-Z]\.\d+\b|[A-Z]\s+[A-Z][A-Za-z]+(?:\s|$))",
)
FIGURE_TITLE = re.compile(r"[\[\]~]|---|^\W|\W$")
OCR_NOISE = re.compile(r"[~°\ufffd]|[A-Za-z]°|~[A-Za-z]")


def nfkc(value: str | None) -> str | None:
    if value is None:
        return None
    return unicodedata.normalize("NFKC", value)


def parse_arxiv_id(raw: str | None) -> dict[str, str | None]:
    """Sépare identifiant nu, version, catégorie et chaîne brute. Ne produit aucun DOI."""

    empty = {
        "arxiv_id": None,
        "arxiv_version": None,
        "arxiv_category": None,
        "arxiv_id_raw": raw,
    }
    if not raw or not str(raw).strip():
        return {**empty, "arxiv_id_raw": None}
    text = str(raw).strip()
    old = ARXIV_OLD.search(text)
    if old and "/" in text:
        version = old.group("version")
        return {
            "arxiv_id": f"{old.group('category')}/{old.group('id')}",
            "arxiv_version": f"v{version}" if version else None,
            "arxiv_category": old.group("category"),
            "arxiv_id_raw": text,
        }
    new = ARXIV_NEW.search(text)
    if new:
        version = new.group("version")
        return {
            "arxiv_id": new.group("id"),
            "arxiv_version": f"v{version}" if version else None,
            "arxiv_category": new.group("category"),
            "arxiv_id_raw": text,
        }
    return {**empty, "arxiv_id_raw": text}


def quality_flags(
    *,
    abstract: str | None,
    references: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    few_references_max: int,
) -> list[str]:
    flags: list[str] = []
    if not (abstract or "").strip():
        flags.append("abstract_empty")
    if len(references) < few_references_max:
        flags.append("few_references")
    titles = [str(section.get("title") or "") for section in sections]
    texts = [str(item.get("text") or "") for item in sentences]
    if any(OCR_NOISE.search(value) for value in titles + texts):
        flags.append("ocr_noise_suspected")
    if any(FIGURE_TITLE.search(title) or len(title.split()) > 12 for title in titles if title and title != "abstract"):
        flags.append("figure_titles_as_sections")
    return flags


def is_pseudo_section_title(title: str) -> bool:
    """Un titre terminé par ':' ou commençant par '###' n'est pas une vraie section."""

    stripped = title.strip()
    return stripped.endswith(":") or stripped.startswith("###")


def is_appendix_heading(title: str) -> bool:
    """Titre d'annexe : le mot appendix, ou une lettre majuscule puis un titre."""

    stripped = title.strip()
    if stripped.lower().startswith("appendix"):
        return True
    return bool(APPENDIX_TITLE.search(stripped) and "~" not in stripped and "[" not in stripped)


def is_excluded_section(title: str, exclude: list[str]) -> bool:
    stripped = title.strip()
    if is_appendix_heading(stripped):
        return True
    lowered = f" {stripped.lower()} "
    for token in exclude:
        needle = f" {token.lower()} "
        if needle in lowered or stripped.lower() == token.lower() or stripped.lower().startswith(token.lower() + " "):
            return True
        if token.lower() in {"reference", "references", "bibliography"} and re.search(
            rf"\b{re.escape(token.lower())}\b", stripped.lower()
        ):
            return True
    return False
