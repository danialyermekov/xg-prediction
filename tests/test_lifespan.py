from typing import Any

import pytest
from fastapi.testclient import TestClient

from xg_prediction import api


def test_lifespan_without_model_is_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_model() -> None:
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api, "XGPredictor", missing_model)

    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.json() == {"status": "degraded", "model_loaded": False}


class FakePredictor:
    def predict_proba(self, features: dict[str, Any]) -> float:
        return 0.5


def test_lifespan_loads_model_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "XGPredictor", FakePredictor)

    with TestClient(api.app) as client:
        response = client.get("/health")

        assert response.json() == {"status": "ok", "model_loaded": True}
        assert isinstance(api.app.state.predictor, FakePredictor)

    assert api.app.state.predictor is None
