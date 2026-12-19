from __future__ import annotations

from rke.inference import NerPredictor, RelationPredictor


def test_predictor_interfaces_are_abstract() -> None:
    assert NerPredictor.__abstractmethods__ == {"predict"}
    assert RelationPredictor.__abstractmethods__ == {"predict"}
