from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from xg_prediction.api import app


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="default_shot"),
        pytest.param({"x": 0.0, "y": 0.0}, id="min_coordinates"),
        pytest.param({"x": 100.0, "y": 100.0}, id="max_coordinates"),
        pytest.param({"body_part": "left_foot"}, id="left_foot"),
        pytest.param({"body_part": "head_body"}, id="head_body"),
        pytest.param({"body_part": "other"}, id="other_body_part"),
        pytest.param({"is_penalty": 1, "is_free_kick": 0}, id="penalty_shot"),
        pytest.param({"is_penalty": 0, "is_free_kick": 1}, id="freekick_shot"),
    ],
)
def test_predict_valid(
    client: TestClient,
    overrides: dict[str, Any],
    make_shot: Callable[..., dict[str, Any]],
) -> None:
    shot = make_shot(**overrides)
    response = client.post("/predict", json=shot)
    assert response.status_code == 200
    data = response.json()
    assert "xg" in data
    assert isinstance(data["xg"], float)
    assert 0.0 <= data["xg"] <= 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"x": -1.0}, id="x_below_min"),
        pytest.param({"x": 101.0}, id="x_above_max"),
        pytest.param({"y": -1.0}, id="y_below_min"),
        pytest.param({"y": 101.0}, id="y_above_max"),
        pytest.param({"body_part": "invalid_part"}, id="invalid_body_part"),
        pytest.param({"is_penalty": 2}, id="invalid_is_penalty"),
        pytest.param({"is_free_kick": 2}, id="invalid_is_free_kick"),
        pytest.param(
            {"is_penalty": 1, "is_free_kick": 1},
            id="penalty_and_freekick",
        ),
        pytest.param({"extra_field": "not_allowed"}, id="extra_field"),
    ],
)
def test_predict_validation_error(
    client: TestClient,
    overrides: dict[str, Any],
    make_shot: Callable[..., dict[str, Any]],
) -> None:
    shot = make_shot(**overrides)
    response = client.post("/predict", json=shot)
    assert response.status_code == 422


@pytest.mark.parametrize("missing_field", ["x", "body_part"])
def test_predict_missing_field(
    client: TestClient,
    make_shot: Callable[..., dict[str, Any]],
    missing_field: str,
) -> None:
    shot = make_shot()
    del shot[missing_field]

    response = client.post("/predict", json=shot)

    assert response.status_code == 422


def test_health_ok(monkeypatch: pytest.MonkeyPatch, spy_predictor: Any) -> None:
    monkeypatch.setattr(app.state, "predictor", spy_predictor, raising=False)
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_health_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app.state, "predictor", None, raising=False)
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


def test_predict_service_unavailable(
    monkeypatch: pytest.MonkeyPatch, make_shot: Callable[..., dict[str, Any]]
) -> None:
    monkeypatch.setattr(app.state, "predictor", None, raising=False)
    shot = make_shot()
    response = TestClient(app).post("/predict", json=shot)

    assert response.status_code == 503


def test_predict_passes_features_to_predictor(
    client: TestClient, spy_predictor: Any, make_shot: Callable[..., dict[str, Any]]
) -> None:
    shot = make_shot()
    response = client.post("/predict", json=shot)

    assert response.status_code == 200
    assert len(spy_predictor.calls) == 1
    assert spy_predictor.calls[0] == shot


def test_predict_uses_predictor_from_app_state(
    monkeypatch: pytest.MonkeyPatch,
    spy_predictor: Any,
    make_shot: Callable[..., dict[str, Any]],
) -> None:
    monkeypatch.setattr(app.state, "predictor", spy_predictor, raising=False)
    shot = make_shot()
    response = TestClient(app).post("/predict", json=shot)

    assert response.status_code == 200
    assert len(spy_predictor.calls) == 1


@pytest.mark.parametrize("model_output", [0.0, 0.37, 1.0])
def test_predict_returns_model_output(
    client: TestClient,
    spy_predictor: Any,
    model_output: float,
    make_shot: Callable[..., dict[str, Any]],
) -> None:
    spy_predictor.value = model_output
    shot = make_shot()
    response = client.post("/predict", json=shot)

    assert response.status_code == 200
    assert response.json() == {"xg": model_output}


@pytest.mark.usefixtures("client")
def test_predict_invalid_model_output(
    spy_predictor: Any, make_shot: Callable[..., dict[str, Any]]
) -> None:
    spy_predictor.value = 1.5
    shot = make_shot()
    response = TestClient(app, raise_server_exceptions=False).post(
        "/predict", json=shot
    )

    assert response.status_code == 500
