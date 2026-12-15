import mlflow
import pandas as pd
import pytest

from xg_prediction.tracking import evaluate_catboost_with_mlflow


def test_raises_when_run_already_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlflow, "active_run", lambda: True)

    with pytest.raises(RuntimeError, match="активный MLflow"):
        evaluate_catboost_with_mlflow(
            pd.DataFrame(), features=["x"], cat_features=[], run_name="test"
        )
