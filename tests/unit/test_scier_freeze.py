"""Gel SciER et lectures protégées, sur une mini-fixture synthétique."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.baselines.freeze import (
    authorize_protected_read,
    freeze_path,
    log_protected_read,
    reads_log_path,
)


HEAD = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def _write_freeze(project: Path, commit: str = HEAD) -> None:
    path = freeze_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"commit": commit, "corpus": "scier"}) + "\n", encoding="utf-8")


def _clean(_project: Path) -> str:
    return ""


def _dirty(_project: Path) -> str:
    return " M src/rke/cli.py\n"


def test_protected_read_refuses_when_freeze_is_absent(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="absent"):
        authorize_protected_read(tmp_path, "test", head_reader=lambda _p: HEAD, status_reader=_clean)


def test_protected_read_refuses_when_commit_hash_differs(tmp_path: Path) -> None:
    _write_freeze(tmp_path, commit=HEAD)
    with pytest.raises(PermissionError, match="HEAD"):
        authorize_protected_read(tmp_path, "test", head_reader=lambda _p: OTHER, status_reader=_clean)


def test_protected_read_refuses_when_tracked_repo_is_dirty(tmp_path: Path) -> None:
    _write_freeze(tmp_path)
    with pytest.raises(PermissionError, match="propre"):
        authorize_protected_read(tmp_path, "test_ood", head_reader=lambda _p: HEAD, status_reader=_dirty)


def test_protected_read_logs_file_hash_and_refuses_second_read(tmp_path: Path) -> None:
    _write_freeze(tmp_path)
    gold = tmp_path / "ner_test.jsonl"
    gold.write_text('{"example_id":"synthetic/test/paper/0"}\n', encoding="utf-8")
    authorize_protected_read(tmp_path, "test", head_reader=lambda _p: HEAD, status_reader=_clean)
    first = log_protected_read(tmp_path, "test", "python -m rke.cli predict-baselines --corpus scier --split test", gold)
    logged = json.loads(reads_log_path(tmp_path).read_text(encoding="utf-8").splitlines()[0])
    assert logged["split"] == "test"
    assert logged["sha256"] == first["sha256"]
    assert logged["allow_reread"] is False
    with pytest.raises(PermissionError, match="déjà été lu"):
        authorize_protected_read(tmp_path, "test", head_reader=lambda _p: HEAD, status_reader=_clean)
    authorize_protected_read(
        tmp_path, "test", allow_reread=True, head_reader=lambda _p: HEAD, status_reader=_clean
    )
    second = log_protected_read(
        tmp_path,
        "test",
        "python -m rke.cli predict-baselines --corpus scier --split test --allow-reread",
        gold,
        allow_reread=True,
    )
    lines = reads_log_path(tmp_path).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["allow_reread"] is True
    assert second["sha256"] == first["sha256"]
