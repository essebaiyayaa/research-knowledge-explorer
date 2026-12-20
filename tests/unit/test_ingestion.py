"""Tests d'ingestion : échec GROBID simulé, identifiants, PDF scanné."""

from __future__ import annotations

from pathlib import Path

import pytest

import json

from jsonschema import Draft202012Validator

from rke.ingestion.config import load_ingestion_config
from rke.ingestion.grobid import GrobidClient, GrobidError
from rke.ingestion.metadata import nfkc, parse_arxiv_id
from rke.ingestion.pipeline import ingest_pdf
from rke.ingestion.tei_parser import TeiParser, sentence_identifier
from rke.ingestion.tokenize import sentence_record

SYNTHETIC_TEI = """<?xml version="1.0"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title>Synthetic schema paper</title></titleStmt>
      <sourceDesc><biblStruct><analytic><title>Synthetic schema paper</title></analytic></biblStruct></sourceDesc>
    </fileDesc>
    <profileDesc>
      <abstract><p>This English abstract describes a synthetic extraction experiment for unit testing of schema validation.</p></abstract>
    </profileDesc>
  </teiHeader>
  <text><body>
    <div><head>Experiments</head>
      <p><s>The body sentence stays available for extraction and schema checks.</s></p>
    </div>
  </body></text>
</TEI>
"""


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
    selected, meta = TeiParser().select_sections(parsed["sections"], "key_sections", abstract=parsed["abstract"])
    assert all("reason" in section and "included" in section for section in selected)
    assert "selection_fallback" in meta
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


def test_config_max_pdf_bytes_is_20_mo() -> None:
    config = load_ingestion_config(ROOT / "configs" / "ingestion.yaml")
    assert config["max_pdf_bytes"] == 20971520
    client = GrobidClient(
        str(config["grobid_url"]),
        ROOT / "data" / "interim" / "ingestion" / "cache",
        ROOT / "data" / "interim" / "ingestion" / "tei",
        max_pdf_bytes=int(config["max_pdf_bytes"]),
    )
    assert client.max_pdf_bytes == 20971520


def test_section_selection_modes_reasons_and_fallback() -> None:
    sections = [
        {"kind": "abstract", "title": "abstract", "index": 0, "sentences": [{"text": "A", "rank": 0}]},
        {"kind": "body", "title": "Introduction", "index": 1, "sentences": [{"text": "B", "rank": 0}]},
        {"kind": "body", "title": "Related Work", "index": 2, "sentences": [{"text": "C", "rank": 0}]},
        {"kind": "body", "title": "Model", "index": 3, "sentences": [{"text": "D", "rank": 0}]},
        {"kind": "body", "title": "References", "index": 4, "sentences": [{"text": "E", "rank": 0}]},
        {"kind": "body", "title": "Appendix", "index": 5, "sentences": [{"text": "F", "rank": 0}]},
        {"kind": "body", "title": "Coreference clusters", "index": 6, "sentences": [{"text": "G", "rank": 0}]},
        {"kind": "body", "title": "Method:", "index": 7, "sentences": [{"text": "H", "rank": 0}]},
    ]
    parser = TeiParser()
    abstract_only, meta_abs = parser.select_sections(sections, "abstract_only", abstract="A")
    assert [section["included"] for section in abstract_only] == [True, False, False, False, False, False, False, False]
    assert all(section["reason"] for section in abstract_only)
    assert meta_abs["selection_fallback"] is False

    key, meta_key = parser.select_sections(
        sections, "key_sections", min_selected_sentences=20, abstract="A"
    )
    assert meta_key["selection_fallback"] is True
    assert meta_key["selection_fallback_reason"] == "below_min_selected_sentences"
    included = {section["title"]: section["included"] for section in key}
    assert included["abstract"] is True
    assert included["Introduction"] is True
    assert included["Related Work"] is False
    assert included["References"] is False
    assert included["Appendix"] is False
    assert included["Coreference clusters"] is False
    assert included["Method:"] is False
    assert all(section["reason"].startswith("selection_fallback:") or not section["included"] or section["title"] == "abstract" for section in key)

    full, meta_full = parser.select_sections(sections, "full_text", abstract="A")
    assert meta_full["selection_fallback"] is False
    assert {section["title"]: section["included"] for section in full}["Introduction"] is True
    assert {section["title"]: section["included"] for section in full}["References"] is False

    empty_abs, meta_empty = parser.select_sections(sections, "key_sections", abstract="")
    assert meta_empty["selection_fallback"] is True
    assert meta_empty["selection_fallback_reason"] == "abstract_empty"


def test_arxiv_normalization_cases() -> None:
    versioned = parse_arxiv_id("arXiv:2410.21155v1[cs.CL]")
    assert versioned["arxiv_id"] == "2410.21155"
    assert versioned["arxiv_version"] == "v1"
    assert versioned["arxiv_category"] == "cs.CL"
    assert versioned["arxiv_id_raw"] == "arXiv:2410.21155v1[cs.CL]"
    old = parse_arxiv_id("cs.CL/0101001")
    assert old["arxiv_id"] == "cs.CL/0101001"
    assert old["arxiv_category"] == "cs.CL"
    assert old["arxiv_version"] is None
    missing = parse_arxiv_id(None)
    assert missing["arxiv_id"] is None
    assert missing["arxiv_id_raw"] is None


def test_nfkc_metadata_does_not_change_sentence_text() -> None:
    assert nfkc("Zhĳia Chen") == "Zhijia Chen"
    raw = "A sentence with ligature ĳ stays."
    record = sentence_record(
        doc_id="abc",
        source_doc_id="article.pdf",
        sentence_id="0-abstract-0",
        text=raw,
        section="abstract",
        page=1,
        source="grobid",
    )
    assert record is not None
    assert record["text"] == raw
    assert "ĳ" in record["text"]
    assert record["token_char_offsets"][0][0] == 0


def test_language_detection_english_and_non_english() -> None:
    parser = TeiParser()
    english = parser._language(
        "Scientific information extraction is critical for converting unstructured knowledge from scholarly articles into structured data."
    )
    french = parser._language(
        "Cet article présente une méthode d'extraction d'information scientifique à partir de publications en français."
    )
    assert english == "en"
    assert french == "fr"


def test_cache_reuse_without_http_and_status_transitions(tmp_path: Path) -> None:
    tei_files = _real_tei_files()
    if not tei_files:
        pytest.skip("TEI GROBID local absent")
    pdf = tmp_path / "article.pdf"
    pdf.write_bytes(b"%PDF-1.4 cached-article")
    digest = __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()
    tei = tei_files[0].read_text(encoding="utf-8")
    cache = tmp_path / "cache"
    tei_dir = tmp_path / "tei"
    cache.mkdir()
    (cache / f"{digest}.tei.xml").write_text(tei, encoding="utf-8")

    def fake_get(url, timeout=None):
        if str(url).endswith("/api/version"):
            return _Response(200, '{"version":"0.9.1","revision":"0.9.1"}')
        if str(url).endswith("/api/isalive"):
            return _Response(200, "true")
        raise AssertionError(f"GET inattendu : {url}")

    def boom(*_args, **_kwargs):
        raise AssertionError("POST HTTP ne doit pas être appelé quand le cache existe")

    client = GrobidClient(
        "http://localhost:8070",
        cache,
        tei_dir,
        http_get=fake_get,
        http_post=boom,
    )
    config = load_ingestion_config(ROOT / "configs" / "ingestion.yaml")
    project = tmp_path / "project"
    (project / "schemas").mkdir(parents=True)
    for name in ("document_record", "sentence_record", "entity_record", "relation_record"):
        (project / "schemas" / f"{name}.json").write_text(
            (ROOT / "schemas" / f"{name}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    first = ingest_pdf(project, pdf, config, client=client, run_models=False)
    second = ingest_pdf(project, pdf, config, client=client, run_models=False)
    ids_first = [row["sentence_id"] for row in first["sentences"]]
    ids_second = [row["sentence_id"] for row in second["sentences"]]
    assert ids_first == ids_second
    assert len(ids_first) == len(set(ids_first))
    history = [
        json.loads(line)
        for line in (project / "data" / "interim" / "ingestion" / "status_history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    states = [row["state"] for row in history if row["document_id"] == digest]
    assert states[0] == "downloaded"
    assert "parsed" in states
    latest = [
        json.loads(line)
        for line in (project / "data" / "interim" / "ingestion" / "status.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert latest[-1]["state"] == "parsed"


def test_produced_records_validate_against_schemas(tmp_path: Path) -> None:
    tei = SYNTHETIC_TEI
    pdf = tmp_path / "article.pdf"
    pdf.write_bytes(b"%PDF-1.4 schema-article")
    digest = __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{digest}.tei.xml").write_text(tei, encoding="utf-8")

    def fake_get(url, timeout=None):
        if str(url).endswith("/api/version"):
            return _Response(200, '{"version":"0.9.1","revision":"0.9.1"}')
        raise AssertionError(f"GET inattendu : {url}")

    def boom(*_args, **_kwargs):
        raise AssertionError("aucun appel reseau GROBID n'est autorise dans ce test")

    client = GrobidClient(
        "http://localhost:8070",
        cache,
        tmp_path / "tei",
        http_get=fake_get,
        http_post=boom,
    )
    config = load_ingestion_config(ROOT / "configs" / "ingestion.yaml")
    project = tmp_path / "project"
    (project / "schemas").mkdir(parents=True)
    for name in ("document_record", "sentence_record", "entity_record", "relation_record"):
        (project / "schemas" / f"{name}.json").write_text(
            (ROOT / "schemas" / f"{name}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    result = ingest_pdf(project, pdf, config, client=client, run_models=False)
    doc_schema = json.loads((ROOT / "schemas" / "document_record.json").read_text(encoding="utf-8"))
    sent_schema = json.loads((ROOT / "schemas" / "sentence_record.json").read_text(encoding="utf-8"))
    Draft202012Validator(doc_schema).validate(result["document"])
    for sentence in result["sentences"]:
        Draft202012Validator(sent_schema).validate(sentence)
    parsed = TeiParser().parse(tei)
    assert parsed["title"] == "Synthetic schema paper"
    assert parsed["doi"] is None
    for sentence in parsed["sentences"]:
        assert sentence["text"]
        assert sentence.get("element_type")


def test_pseudo_titles_inherit_and_appendix_excludes_following_sections() -> None:
    sections = [
        {"kind": "abstract", "title": "abstract", "index": 0, "sentences": [{"text": "A", "rank": 0, "element_type": "abstract"}]},
        {"kind": "body", "title": "Experiments", "index": 1, "sentences": [{"text": "B", "rank": 0, "element_type": "body"}]},
        {"kind": "body", "title": "Method:", "index": 2, "sentences": [{"text": "C", "rank": 0, "element_type": "body"}]},
        {"kind": "body", "title": "### Notes:", "index": 3, "sentences": [{"text": "D", "rank": 0, "element_type": "body"}]},
        {"kind": "body", "title": "C More analysis", "index": 4, "sentences": [{"text": "E", "rank": 0, "element_type": "body"}]},
        {"kind": "body", "title": "Ablation Study", "index": 5, "sentences": [{"text": "F", "rank": 0, "element_type": "body"}]},
    ]
    selected, meta = TeiParser().select_sections(sections, "key_sections", min_selected_sentences=1, abstract="A")
    included = {section["title"]: section["included"] for section in selected}
    assert meta["selection_fallback"] is False
    assert included["Experiments"] is True
    assert included["Method:"] is True
    assert included["### Notes:"] is True
    assert included["C More analysis"] is False
    assert included["Ablation Study"] is False


def test_table_content_is_tagged_and_caption_kept() -> None:
    tei = """<?xml version="1.0"?>
    <TEI xmlns="http://www.tei-c.org/ns/1.0">
      <teiHeader><fileDesc><titleStmt><title>Synthetic table paper</title></titleStmt>
      <sourceDesc><biblStruct><analytic><title>Synthetic table paper</title></analytic></biblStruct></sourceDesc>
      </fileDesc><profileDesc><abstract><p>This English abstract describes a synthetic extraction experiment for unit testing.</p></abstract></profileDesc></teiHeader>
      <text><body>
        <div><head>Experiments</head>
          <p><s>The body sentence stays available for extraction.</s></p>
        </div>
        <figure>
            <head>Table 2 :</head>
            <figDesc><s>Details of Key Word Dictionary</s></figDesc>
            <table><row><cell>TypeSizeLocation61</cell></row></table>
        </figure>
      </body></text>
    </TEI>
    """
    parsed = TeiParser().parse(tei)
    types = {item["element_type"] for section in parsed["sections"] for item in section["sentences"]}
    texts = [item["text"] for section in parsed["sections"] for item in section["sentences"]]
    assert "table" in types
    assert "caption" in types
    assert any("TypeSizeLocation61" in text for text in texts)
    selected, _ = TeiParser().select_sections(parsed["sections"], "full_text", abstract=parsed["abstract"])
    kept = [
        item
        for section in selected
        if section["included"]
        for item in section["sentences"]
        if item.get("element_type") != "table"
    ]
    assert all(item.get("element_type") != "table" for item in kept)
    assert any("body sentence" in item["text"] for item in kept)
