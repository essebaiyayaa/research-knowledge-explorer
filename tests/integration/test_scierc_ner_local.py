from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.data.ner import bio_to_spans


ROOT = Path(__file__).resolve().parents[2]
NER_DIR = ROOT / "data" / "processed" / "scierc" / "v1" / "ner"


@pytest.mark.skipif(not NER_DIR.is_dir(), reason="Données SciERC locales absentes.")
def test_scierc_ner_round_trip_and_expected_drop_counts() -> None:
    expected_drops = {"train": 61, "dev": 7, "test": 20}
    for split, expected in expected_drops.items():
        examples = [json.loads(line) for line in (NER_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line]
        dropped = [json.loads(line) for line in (NER_DIR / f"dropped_entities_{split}.jsonl").read_text(encoding="utf-8").splitlines() if line]
        for example in examples:
            decoded = bio_to_spans(example["bio_tags"])
            expected_entities = [
                {"token_start": entity["token_start"], "token_end": entity["token_end"], "type": entity["type"]}
                for entity in example["entities"]
            ]
            assert decoded == expected_entities
        assert len(dropped) == expected
    declared = json.loads((ROOT / "configs" / "datasets" / "scierc_labels.json").read_text(encoding="utf-8"))
    label_map = json.loads((NER_DIR / "label_map.json").read_text(encoding="utf-8"))
    assert label_map["types"] == sorted(declared["entity_types"])
