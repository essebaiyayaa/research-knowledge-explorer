from __future__ import annotations

import pytest

from rke.api.explore import _aggregate_edges, _is_informative, clean_label
from rke.api.ingest_service import _ProgressNer, _ProgressRelations
from rke.api.paper_fetch import PaperFetchError, _acl_urls, _openalex_pdf_urls, parse_identifier


@pytest.mark.parametrize(
    ("raw", "kind", "value"),
    [
        ("2410.21155", "arxiv", "2410.21155"),
        ("arXiv:1903.10676v3", "arxiv", "1903.10676v3"),
        ("https://arxiv.org/abs/1808.09602", "arxiv", "1808.09602"),
        ("https://arxiv.org/pdf/2001.08361.pdf", "arxiv", "2001.08361"),
        ("hep-th/9901001", "arxiv", "hep-th/9901001"),
        ("doi:10.48550/arXiv.1810.04805", "arxiv", "1810.04805"),
        ("10.18653/v1/D18-1360", "doi", "10.18653/v1/D18-1360"),
        ("https://doi.org/10.18653/v1/2024.emnlp-main.726", "doi", "10.18653/v1/2024.emnlp-main.726"),
        ("w2963718112", "openalex", "W2963718112"),
        ("https://example.org/paper.pdf", "url", "https://example.org/paper.pdf"),
    ],
)
def test_parse_identifier(raw: str, kind: str, value: str) -> None:
    parsed = parse_identifier(raw)
    assert (parsed.kind, parsed.value) == (kind, value)


@pytest.mark.parametrize("raw", ["", "hello world", "12345"])
def test_parse_identifier_rejects_garbage(raw: str) -> None:
    with pytest.raises(PaperFetchError):
        parse_identifier(raw)


def test_openalex_and_acl_pdf_candidates() -> None:
    work = {
        "title": "Multi-Task Identification",
        "ids": {"doi": "https://doi.org/10.18653/v1/d18-1360"},
        "best_oa_location": {"pdf_url": "https://www.aclweb.org/anthology/D18-1360.pdf"},
        "locations": [{"landing_page_url": "https://arxiv.org/abs/1808.09602"}],
        "open_access": {"oa_url": "https://www.aclweb.org/anthology/D18-1360.pdf"},
    }
    urls, title = _openalex_pdf_urls(work)
    assert title == "Multi-Task Identification"
    assert urls[0] == "https://www.aclweb.org/anthology/D18-1360.pdf"
    assert "https://arxiv.org/pdf/1808.09602" in urls
    assert "https://aclanthology.org/D18-1360.pdf" in urls
    assert len(urls) == len(set(urls))
    assert _acl_urls("10.1000/xyz") == []


def test_clean_label_and_generic_filter() -> None:
    assert clean_label("SCIB - ERT") == "SCIB-ERT"
    assert clean_label("left - to - right language modeling") == "left-to-right language modeling"
    assert clean_label("( NE )") == "(NE)"
    assert clean_label("F1 %") == "F1%"
    assert not _is_informative("method")
    assert not _is_informative("-")
    assert _is_informative("BERT")


def test_symmetric_relations_are_merged_and_counted_by_sentence() -> None:
    rows = [
        # The model predicts a symmetric pair in both directions from the same sentence.
        {"source": "a", "target": "b", "label": "COMPARE", "count": 1, "papers": ["d1"], "sentences": ["d1/s1"], "best_score": 0.9, "mean_score": 0.9},
        {"source": "b", "target": "a", "label": "COMPARE", "count": 1, "papers": ["d1"], "sentences": ["d1/s1"], "best_score": 0.8, "mean_score": 0.8},
        {"source": "a", "target": "c", "label": "USED_FOR", "count": 2, "papers": ["d1", "d2"], "sentences": ["d1/s2", "d2/s1"], "best_score": 0.95, "mean_score": 0.9},
        {"source": "c", "target": "a", "label": "USED_FOR", "count": 1, "papers": ["d3"], "sentences": ["d3/s1"], "best_score": 0.7, "mean_score": 0.7},
    ]
    edges = {(e["source"], e["target"], e["relation"]): e for e in _aggregate_edges(rows)}
    compare = edges[("a", "b", "COMPARE")]
    assert compare["symmetric"] is True
    assert compare["count"] == 1  # one sentence, not two directions
    assert compare["best_score"] == 0.9
    # Directed relations keep both directions apart.
    assert edges[("a", "c", "USED_FOR")]["papers"] == 2
    assert edges[("c", "a", "USED_FOR")]["count"] == 1


class _FakeNer:
    model_name = "fake-ner"

    def predict(self, sentences):
        return [{"sentence_id": s["sentence_id"]} for s in sentences]


class _FakeRe:
    model_version = "v1"

    def predict(self, sentence, entities):
        return [{"sentence_id": sentence["sentence_id"], "n": len(entities)}]


def test_progress_wrappers_keep_outputs_and_report() -> None:
    reports: list[tuple[int, int]] = []
    sentences = [{"sentence_id": str(i)} for i in range(19)]
    ner = _ProgressNer(_FakeNer(), lambda done, total: reports.append((done, total)), chunk=8)
    out = ner.predict(sentences)
    assert [o["sentence_id"] for o in out] == [s["sentence_id"] for s in sentences]
    assert reports[0] == (0, 19) and reports[-1] == (19, 19)
    assert ner.model_name == "fake-ner"  # attributes pass through (used to stamp outputs)

    re_reports: list[tuple[int, int]] = []
    rel = _ProgressRelations(_FakeRe(), 2, lambda done, total: re_reports.append((done, total)))
    assert rel.predict({"sentence_id": "0"}, [{}, {}]) == [{"sentence_id": "0", "n": 2}]
    rel.predict({"sentence_id": "1"}, [])
    assert re_reports == [(1, 2), (2, 2)]
    assert rel.model_version == "v1"
    assert not hasattr(rel, "bundle")  # baseline-only path stays disabled for BERT predictors
