import re
from pathlib import Path

import pandas as pd
import pytest
from catboost import CatBoostClassifier

from xg_prediction.config import BASELINE_CAT_FEATURES, BASELINE_FEATURES
from xg_prediction.predictor import XGPredictor


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    body_parts = ["left_foot", "right_foot", "head_body", "other"]
    X = pd.DataFrame(
        {
            "x": [70.0 + i for i in range(20)],
            "y": [30.0 + i for i in range(20)],
            "body_part": [body_parts[i % 4] for i in range(20)],
            "is_penalty": [0] * 20,
            "is_free_kick": [0] * 20,
        }
    )
    y = [i % 2 for i in range(20)]

    model = CatBoostClassifier(iterations=10, verbose=False, allow_writing_files=False)
    model.fit(X[BASELINE_FEATURES], y, cat_features=BASELINE_CAT_FEATURES)

    path = tmp_path_factory.mktemp("models") / "model.cbm"
    model.save_model(path)
    return path


def test_missing_model_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.cbm"

    with pytest.raises(
        FileNotFoundError, match=re.escape(f"Model file not found: {missing}")
    ):
        XGPredictor(missing)


def test_loads_model_from_file(model_path: Path) -> None:
    predictor = XGPredictor(model_path)

    assert predictor.model_path == model_path
