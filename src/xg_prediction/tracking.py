"""MLflow tracking for the existing temporal CatBoost evaluation."""

import json
from collections.abc import Mapping
from typing import Any

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from xg_prediction.config import (
    BASELINE_PARAMS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    TARGET_COL,
)
from xg_prediction.evaluation import evaluate_catboost


def evaluate_catboost_with_mlflow(
    df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    run_name: str,
    target: str = TARGET_COL,
    model_params: Mapping[str, Any] | None = None,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> pd.DataFrame:
    """Один run на эксперимент: сводные метрики, детали и модели трёх фолдов."""
    if mlflow.active_run() is not None:
        raise RuntimeError("Завершите активный MLflow run перед запуском эксперимента.")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    params = {**BASELINE_PARAMS, **(model_params or {})}
    # CatBoost не поддерживает autolog: его модели и метрики пишем явно.
    mlflow.autolog(log_models=False, log_datasets=False, exclusive=True)

    def log_fold(model: CatBoostClassifier, row: dict[str, Any]) -> None:
        fold = int(row["val_block"])
        mlflow.log_metrics(
            {
                f"fold_{fold}_{key}": float(value)
                for key, value in row.items()
                if isinstance(value, (int, float, np.number)) and np.isfinite(value)
            }
        )
        mlflow.catboost.log_model(model, name=f"fold_{fold}_model")

    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    **params,
                    "features": json.dumps(features),
                    "cat_features": json.dumps(cat_features),
                    "target": target,
                    "cv_scheme": "0->1; 0+1->2; 0+1+2->3",
                }
            )
            mlflow.set_tags(
                {"evaluation": "development_cv", "holdout_evaluated": "false"}
            )
            mlflow.log_dict(
                {"features": features, "cat_features": cat_features}, "features.json"
            )
            results = evaluate_catboost(
                df=df,
                features=features,
                cat_features=cat_features,
                target=target,
                model_params=model_params,
                on_fold_end=log_fold,
            )
            for label, prefix in [
                ("=== CV MEAN ===", "cv_mean"),
                ("=== CV STD ===", "cv_std"),
            ]:
                summary = results.loc[results["fold"].eq(label)].iloc[0]
                mlflow.log_metrics(
                    {
                        f"{prefix}_{key}": float(value)
                        for key, value in summary.items()
                        if isinstance(value, (int, float, np.number))
                        and np.isfinite(value)
                    }
                )
            mean = results.loc[results["fold"].eq("=== CV MEAN ===")].iloc[0]
            # Имена без префикса показывают среднее CV в стандартных колонках UI.
            mlflow.log_metrics(
                {
                    str(key): float(value)
                    for key, value in mean.items()
                    if isinstance(value, (int, float, np.number)) and np.isfinite(value)
                }
            )
            mlflow.log_text(results.to_csv(index=False), "cv_results.csv")
            print(f"MLflow run: {run.info.run_id}")
            return results
    finally:
        mlflow.autolog(disable=True)
