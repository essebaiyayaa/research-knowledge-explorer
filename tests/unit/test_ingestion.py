"""Tests d'ingestion : échec GROBID simulé, identifiants, PDF scanné."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rke.ingestion.grobid import GrobidClient, GrobidError
from rke.ingestion.tei_parser import TeiParser, sentence_identifier
from rke.ingestion.tokenize import sentence_record


ROOT = Path(__file__).resolve().parents[2]
TEI_DIR = ROOT / "data" / "interim" / "ingestion" / "tei"


class _Response:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


def test_grobid_http_failure_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.1\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")

    def fake_post(*_args, **_kwargs):
        return _Response(500, "internal error")

    client = GrobidClient(
        "http://localhost:8070",
        tmp_path / "cache",
        tmp_path / "tei",
        max_retries=2,
        retry_backoff_seconds=0,
        http_post=fake_post,
    )
    with pytest.raises(GrobidError, match="Échec GROBID"):
        client.process_pdf(pdf)


def test_deterministic_sentence_identifier() -> None:
    first = sentence_identifier("Introduction", 0, 1)
    second = sentence_identifier("Introduction", 0, 1)
    other = sentence_identifier("Introduction", 1, 1)
    assert first == second
    assert first != other
    record = sentence_record(
        doc_id="abc",
        source_doc_id="article.pdf",
        sentence_id=first,
        text="A deterministic sentence.",
        section="Introduction",
        page=1,
        source="grobid",
    )
    assert record is not None
    assert record["corpus"] == "ingestion"
    assert record["split"] == "inference"
    assert record["sentence_id"] == first


def test_max_pdf_size_is_enforced(tmp_path: Path) -> None:
    pdf = tmp_path / "big.pdf"
    pdf.write_bytes(b"x" * 32)
    client = GrobidClient(
        "http://localhost:8070",
        tmp_path / "cache",
        tmp_path / "tei",
        max_pdf_bytes=16,
        http_post=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("GROBID ne doit pas être appelé")),
    )
    with pytest.raises(GrobidError, match="trop volumineux"):
        client.process_pdf(pdf)


def _real_tei_files() -> list[Path]:
    if not TEI_DIR.is_dir():
        return []
    return sorted(TEI_DIR.glob("*.tei.xml"))


@pytest.mark.skipif(not _real_tei_files(), reason="TEI GROBID local absent")
def test_parser_reads_real_grobid_tei() -> None:
    tei = _real_tei_files()[0].read_text(encoding="utf-8")
    parsed = TeiParser().parse(tei)
    assert parsed["title"]
    assert parsed["sections"]
    selected = TeiParser().select_sections(parsed["sections"], "key_sections")
    assert all("reason" in section and "included" in section for section in selected)
    first = TeiParser().parse(tei)
    second = TeiParser().parse(tei)
    assert [section["title"] for section in first["sections"]] == [
        section["title"] for section in second["sections"]
    ]
    ids_first = [
        sentence_identifier(section["title"], item["rank"], section["index"])
        for section in first["sections"]
        for item in section["sentences"]
    ]
    ids_second = [
        sentence_identifier(section["title"], item["rank"], section["index"])
        for section in second["sections"]
        for item in section["sentences"]
    ]
    assert ids_first == ids_second
    assert len(ids_first) == len(set(ids_first))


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
        response = httpx.get("http://localhost:8070/api/isalive", timeout=3)
    except httpx.HTTPError:
        return False
    return response.status_code == 200 and response.text.strip().lower() == "true"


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
