"""Intégration GROBID : détection d'un PDF sans texte."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rke.ingestion.grobid import GrobidClient, GrobidError
from rke.ingestion.tei_parser import TeiParser


def _blank_pdf(path: Path) -> None:
    path.write_bytes(
        b"%PDF-1.1\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
    )


def _grobid_alive() -> bool:
    try:
        response = httpx.get("http://localhost:8070/api/isalive", timeout=2)
    except httpx.HTTPError:
        return False
    return response.status_code == 200 and response.text.strip().lower() == "true"


@pytest.mark.integration
@pytest.mark.skipif(not _grobid_alive(), reason="GROBID local absent")
def test_scanned_pdf_without_text_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "blank.pdf"
    _blank_pdf(pdf)
    client = GrobidClient("http://localhost:8070", tmp_path / "cache", tmp_path / "tei")
    try:
        processed = client.process_pdf(pdf)
    except GrobidError as error:
        assert "NO_BLOCKS" in str(error) or "empty content" in str(error).lower()
        return
    parsed = TeiParser().parse(processed["tei"])
    assert parsed["scanned_suspected"] is True
    assert parsed["has_text"] is False
