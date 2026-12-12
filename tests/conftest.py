from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from xg_prediction.api import app, get_predictor


class FakePredictor:
    def predict_proba(self, features: dict[str, Any]) -> float:
        return 0.5


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_predictor] = lambda: FakePredictor()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def fake_predictor() -> FakePredictor:
    return FakePredictor()
