from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from xg_prediction import tracking
from xg_prediction.config import BASELINE_CAT_FEATURES, BASELINE_FEATURES
from xg_prediction.tracking import evaluate_catboost_with_mlflow


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_raises_when_run_already_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlflow, "active_run", lambda: True)

    with pytest.raises(RuntimeError, match="активный MLflow"):
        evaluate_catboost_with_mlflow(
            pd.DataFrame(), features=["x"], cat_features=[], run_name="test"
        )


@pytest.mark.slow
def test_logs_run_to_local_mlflow(
    shots_df: pd.DataFrame,
    mlflow_uri: str,
) -> None:

    results = evaluate_catboost_with_mlflow(
        shots_df,
        features=BASELINE_FEATURES,
        cat_features=BASELINE_CAT_FEATURES,
        run_name="test-run",
        model_params={"iterations": 10},
        tracking_uri=mlflow_uri,
        experiment_name="test",
    )

    client = MlflowClient(tracking_uri=mlflow_uri)
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])

    assert len(runs) == 1
    run = runs[0]
    assert run.info.run_name == "test-run"
    assert run.data.params["iterations"] == "10"
    assert run.data.metrics["cv_mean_log_loss"] == pytest.approx(
        results.loc[3, "log_loss"]
    )


def test_passes_params_and_logs_summary(
    mlflow_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_evaluate(**kwargs: Any) -> pd.DataFrame:
        calls.append(kwargs)
        return pd.DataFrame(
            [
                {"fold": "=== CV MEAN ===", "log_loss": 0.3},
                {"fold": "=== CV STD ===", "log_loss": 0.01},
            ]
        )

    monkeypatch.setattr(tracking, "evaluate_catboost", fake_evaluate)

    evaluate_catboost_with_mlflow(
        pd.DataFrame(),
        features=["x"],
        cat_features=[],
        run_name="fake-run",
        model_params={"depth": 3},
        tracking_uri=mlflow_uri,
        experiment_name="test",
    )

    assert len(calls) == 1
    assert calls[0]["model_params"] == {"depth": 3}

    client = MlflowClient(tracking_uri=mlflow_uri)
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    run = client.search_runs([experiment.experiment_id])[0]

    assert run.data.params["depth"] == "3"
    assert run.data.metrics["cv_mean_log_loss"] == pytest.approx(0.3)
    assert run.data.metrics["cv_std_log_loss"] == pytest.approx(0.01)
