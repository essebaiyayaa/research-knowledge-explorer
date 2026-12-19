from __future__ import annotations

import json
from pathlib import Path

import pytest

from rke.data.graph import convert_graph_label


ROOT = Path(__file__).resolve().parents[2]


def test_graph_mapping_uses_only_the_versioned_fixture_configuration() -> None:
    type_map = json.loads((ROOT / "configs" / "graph" / "scierc_type_map.json").read_text(encoding="utf-8"))
    relation_map = json.loads((ROOT / "configs" / "graph" / "scierc_relation_map.json").read_text(encoding="utf-8"))
    assert convert_graph_label("Material", type_map, "type") == {
        "graph_type": "Dataset",
        "display_name": "Dataset",
    }
    assert convert_graph_label("USED-FOR", relation_map, "relation") == "USED_FOR"
    with pytest.raises(ValueError, match="absent"):
        convert_graph_label("UNKNOWN", relation_map, "relation")
