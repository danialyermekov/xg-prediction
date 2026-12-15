from collections.abc import Callable, Iterator
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from xg_prediction.api import app, get_predictor

BODY_PARTS = ["left_foot", "right_foot", "head_body", "other"]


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


@pytest.fixture
def make_shot() -> Callable[..., dict[str, Any]]:
    def _make(**overrides: Any) -> dict[str, Any]:
        base = {
            "x": 85.0,
            "y": 50.0,
            "body_part": "right_foot",
            "is_penalty": 0,
            "is_free_kick": 0,
        }
        return {**base, **overrides}

    return _make


@pytest.fixture
def shots_df() -> pd.DataFrame:
    rows = []
    shot_id = 0
    for block in range(5):
        for match in range(4):
            match_id = block * 10 + match
            match_date = pd.Timestamp("2018-01-01") + pd.Timedelta(
                days=30 * block + match
            )
            for shot in range(6):
                rows.append(
                    {
                        "id": shot_id,
                        "matchId": match_id,
                        "match_date": match_date,
                        "split": "train" if block < 4 else "holdout",
                        "time_block": block,
                        "x": 70.0 + shot,
                        "y": 40.0 + match,
                        "body_part": BODY_PARTS[shot % 4],
                        "is_penalty": 0,
                        "is_free_kick": 0,
                        "is_goal": shot % 2,
                    }
                )
                shot_id += 1
    return pd.DataFrame(rows)
