from __future__ import annotations

import json
from pathlib import Path

from rke.data.audit import audit_scier_documents, audit_scierc_documents


ROOT = Path(__file__).resolve().parents[2]


def _synthetic_documents() -> list[dict[str, object]]:
    fixture = ROOT / "tests" / "fixtures" / "synthetic_scier_plm.jsonl"
    return [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line]


def test_audit_detects_global_inclusive_offsets() -> None:
    audit = audit_scier_documents(_synthetic_documents()[:1])
    hypotheses = audit["index_hypotheses"]["entities"]
    assert hypotheses["global_inclusive"] == {"valid": 3, "total": 3}
    assert hypotheses["global_exclusive"]["valid"] == 1
    assert audit["relations_missing_entity_in_same_sentence"] == 0
    assert audit["relations_inter_sentence"] == 0


def test_audit_counts_invalid_spans_duplicates_and_missing_relation_entities() -> None:
    audit = audit_scier_documents(_synthetic_documents()[1:])
    assert audit["spans_out_of_bounds"] == 1
    assert audit["overlap_pairs"] == 3
    assert audit["duplicate_entities"] == 1
    assert audit["relations_missing_entity_in_same_sentence"] == 1


def test_scierc_audit_counts_clusters_and_global_inclusive_offsets() -> None:
    fixture = ROOT / "tests" / "fixtures" / "synthetic_scierc_dygie.jsonl"
    documents = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line]
    audit = audit_scierc_documents(documents)
    assert audit["coreference_clusters"] == 1
    assert audit["index_hypotheses"]["entities"]["global_inclusive"] == {"valid": 3, "total": 3}
    assert audit["relations_by_type"] == {"USED-FOR": 1}
