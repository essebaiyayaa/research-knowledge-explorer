"""Branchement de prédicteurs externes, sans réseau ni GROBID."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.inference.loading import PredictorLoadError, load_ner_predictor, load_relation_predictor
from rke.inference.validation import PredictorOutputError
from rke.ingestion.config import load_ingestion_config
from rke.ingestion.grobid import GrobidClient
from rke.ingestion.pipeline import ingest_pdf
from tests.fixtures.external_predictors import (
    FakeNerPredictor,
    FakeRelationPredictor,
    MissingScoreNerPredictor,
)

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_TEI = """<?xml version="1.0"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title>Synthetic predictor paper</title></titleStmt>
      <sourceDesc><biblStruct><analytic><title>Synthetic predictor paper</title></analytic></biblStruct></sourceDesc>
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


class _Response:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


def _client(tmp_path: Path, pdf: Path) -> GrobidClient:
    digest = __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{digest}.tei.xml").write_text(SYNTHETIC_TEI, encoding="utf-8")

    def fake_get(url, timeout=None):
        if str(url).endswith("/api/version"):
            return _Response(200, '{"version":"0.9.1"}')
        raise AssertionError(f"GET inattendu : {url}")

    def boom(*_args, **_kwargs):
        raise AssertionError("aucun appel reseau GROBID n'est autorise dans ce test")

    return GrobidClient(
        "http://localhost:8070",
        cache,
        tmp_path / "tei",
        http_get=fake_get,
        http_post=boom,
    )


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "schemas").mkdir(parents=True)
    for name in (
        "document_record",
        "sentence_record",
        "entity_record",
        "relation_record",
        "ner_prediction",
        "re_pair_prediction",
    ):
        (project / "schemas" / f"{name}.json").write_text(
            (ROOT / "schemas" / f"{name}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    return project


def test_import_path_loads_fake_predictors_and_valid_output(tmp_path: Path) -> None:
    ner = load_ner_predictor(
        "tests.fixtures.external_predictors:FakeNerPredictor",
        {"model_path": "artifacts/models/fake"},
        project=ROOT,
    )
    relations = load_relation_predictor(
        "tests.fixtures.external_predictors:FakeRelationPredictor",
        {"model_path": "artifacts/models/fake"},
        project=ROOT,
    )
    assert isinstance(ner, FakeNerPredictor)
    assert isinstance(relations, FakeRelationPredictor)
    pdf = tmp_path / "article.pdf"
    pdf.write_bytes(b"%PDF-1.4 predictor-article")
    config = load_ingestion_config(ROOT / "configs" / "ingestion.yaml")
    result = ingest_pdf(
        _project(tmp_path),
        pdf,
        config,
        client=_client(tmp_path, pdf),
        ner=ner,
        relations=relations,
        interim_root=tmp_path / "interim",
    )
    assert result["state"]["state"] == "parsed"
    assert result["entities"]
    assert all(row["score"] is not None for row in result["entities"])
    assert all(row["model_name"] == "fake_ner" for row in result["entities"])
    assert all(row["model_version"] == "fixture-1" for row in result["entities"])
    assert result["relations"]
    assert all(row["model_name"] == "fake_re" for row in result["relations"])
    written = [
        json.loads(line)
        for line in (tmp_path / "interim" / result["document"]["document_id"] / "entities.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert written[0]["model_name"] == "fake_ner"


def test_missing_score_stops_ingestion(tmp_path: Path) -> None:
    pdf = tmp_path / "article.pdf"
    pdf.write_bytes(b"%PDF-1.4 missing-score")
    config = load_ingestion_config(ROOT / "configs" / "ingestion.yaml")
    with pytest.raises(PredictorOutputError, match="score manquant"):
        ingest_pdf(
            _project(tmp_path),
            pdf,
            config,
            client=_client(tmp_path, pdf),
            ner=MissingScoreNerPredictor(),
            relations=FakeRelationPredictor(),
            interim_root=tmp_path / "interim",
        )


def test_class_must_inherit_predictor_interface() -> None:
    with pytest.raises(PredictorLoadError, match="n'hérite pas de NerPredictor"):
        load_ner_predictor("tests.fixtures.external_predictors:NotAPredictor", project=ROOT)
    with pytest.raises(PredictorLoadError, match="n'hérite pas de RelationPredictor"):
        load_relation_predictor("tests.fixtures.external_predictors:NotAPredictor", project=ROOT)
