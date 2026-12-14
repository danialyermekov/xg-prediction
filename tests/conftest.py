from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from xg_prediction.api import app, get_predictor


class SpyPredictor:
    def __init__(self, value: float = 0.5) -> None:
        self.calls: list[dict[str, Any]] = []
        self.value = value

    def predict_proba(self, features: dict[str, Any]) -> float:
        self.calls.append(dict(features))
        return self.value


@pytest.fixture
def spy_predictor() -> SpyPredictor:
    return SpyPredictor()


@pytest.fixture
def client(spy_predictor: SpyPredictor) -> Iterator[TestClient]:
    app.dependency_overrides[get_predictor] = lambda: spy_predictor
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
