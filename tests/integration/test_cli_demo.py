from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from rke.cli import main


ROOT = Path(__file__).resolve().parents[2]


def test_demo_creates_prediction_and_empty_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["evaluate", "--demo", "--output-dir", str(tmp_path)]) == 0

    prediction = json.loads((tmp_path / "predictions.jsonl").read_text(encoding="utf-8"))
    entity_schema = json.loads((ROOT / "schemas" / "entity_record.json").read_text(encoding="utf-8"))
    assert list(Draft202012Validator(entity_schema).iter_errors(prediction)) == []
    assert (tmp_path / "metrics.json").read_text(encoding="utf-8") == "{}\n"
    assert (tmp_path / "errors.jsonl").read_text(encoding="utf-8") == ""
    assert (tmp_path / "summary.md").exists()
