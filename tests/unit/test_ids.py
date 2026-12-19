from __future__ import annotations

import pytest

from rke.ids import build_entity_id, build_example_id, build_pair_id, build_relation_id, safe_source_id


def test_builds_stable_ids() -> None:
    example_id = build_example_id("scierc", "train", "doc-1", "0")
    assert example_id == "scierc/train/doc-1/0"
    assert build_entity_id("scierc", "train", "doc-1", "0", 2) == f"{example_id}#e2"
    assert build_relation_id("scierc", "train", "doc-1", "0", 3) == f"{example_id}#r3"
    assert build_pair_id("scierc", "train", "doc-1", "0", 2, 3) == f"{example_id}#p2-3"
    assert build_pair_id("scierc", "train", "doc-1", "0", 2, 3) != build_pair_id(
        "scierc", "train", "doc-1", "0", 3, 2
    )


def test_same_document_id_in_two_corpora_does_not_collide() -> None:
    assert build_example_id("scierc", "train", "same", "0") != build_example_id(
        "scier", "train", "same", "0"
    )


def test_normalizes_document_component_with_reserved_characters() -> None:
    identifier = build_example_id("scierc", "train", "10.1000/example", "0")
    assert identifier.startswith("scierc/train/10-1000-example-")
    assert "/" not in identifier.split("/")[2]


def test_safe_source_id_removes_reserved_characters_stably() -> None:
    source_id = safe_source_id("10.1000/example#1.pdf")
    assert "/" not in source_id
    assert "#" not in source_id
    assert source_id == safe_source_id("10.1000/example#1.pdf")


def test_document_id_with_spaces_and_parentheses_is_hashed() -> None:
    identifier = build_example_id("scier", "test_ood", "AAAI2024 (2)", "0")
    assert identifier.startswith("scier/test_ood/aaai2024-2-")
    assert identifier.endswith("/0")
