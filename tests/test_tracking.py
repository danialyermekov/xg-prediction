from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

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
