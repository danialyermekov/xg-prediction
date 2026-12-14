"""Temporal cross-validation for shot-level CatBoost models."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from xg_prediction.config import BASELINE_PARAMS, TARGET_COL


def evaluate_catboost(
    df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    target: str = TARGET_COL,
    model_params: Mapping[str, Any] | None = None,
    on_fold_end: Callable[[CatBoostClassifier, dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    """Три expanding-window фолда, среднее и SD; без оценки блока 4.

    CV MEAN — невзвешенное среднее метрик фолдов, CV STD — выборочное
    стандартное отклонение (ddof=1), а не доверительный интервал.
    Early stopping использует тот же validation: это оценка для разработки,
    окончательное качество проверяется один раз на отдельном holdout.
    """
    forbidden = {target, "tags", "positions", "split", "time_block"}
    if forbidden.intersection(features):
        raise ValueError(
            "Target, исходы и метки разбиения нельзя использовать как признаки."
        )
    if not features or len(features) != len(set(features)):
        raise ValueError("Нужен непустой список уникальных признаков.")
    if not set(cat_features).issubset(features):
        raise ValueError("Категориальные признаки должны входить в features.")

    params = BASELINE_PARAMS.copy()
    if model_params:
        params.update(model_params)

    train_df = df.loc[df["split"].eq("train")].copy()
    if set(train_df["time_block"].unique()) != {0, 1, 2, 3}:
        raise ValueError("В train должны быть ровно блоки 0, 1, 2, 3.")
    if not train_df[target].isin([0, 1]).all():
        raise ValueError("Target должен содержать только 0 и 1 без пропусков.")
    if train_df["id"].isna().any() or train_df["id"].duplicated().any():
        raise ValueError("ID ударов должны быть заполнены и уникальны.")
    if (
        df["matchId"].isna().any()
        or df.groupby("matchId")["split"].nunique().gt(1).any()
    ):
        raise ValueError("Матч не может пересекать train и holdout.")
    if train_df.groupby("matchId")["time_block"].nunique().gt(1).any():
        raise ValueError("Матч не может пересекать временные блоки.")

    dates = pd.to_datetime(train_df["match_date"], utc=True, errors="raise")
    if dates.isna().any():
        raise ValueError("Дата матча не должна быть пустой.")
    train_df["match_date"] = dates
    if train_df.groupby(dates.dt.normalize())["time_block"].nunique().gt(1).any():
        raise ValueError("Календарный день не может пересекать временные блоки.")

    results = []
    for fold, val_block in enumerate([1, 2, 3], start=1):
        train_blocks = list(range(val_block))
        train_data = train_df.loc[train_df["time_block"].isin(train_blocks)]
        val_data = train_df.loc[train_df["time_block"].eq(val_block)]
        if (
            train_data["match_date"].max().normalize()
            >= val_data["match_date"].min().normalize()
        ):
            raise ValueError(f"Fold {fold}: обучение должно предшествовать validation.")
        if train_data[target].nunique() != 2 or val_data[target].nunique() != 2:
            raise ValueError(
                f"Fold {fold}: train и validation должны содержать оба класса."
            )

        X_train, y_train = train_data[features], train_data[target]
        X_val, y_val = val_data[features], val_data[target]
        print(
            f"Fold {fold}: train {train_blocks} ({len(X_train)}), "
            f"validation [{val_block}] ({len(X_val)})",
            flush=True,
        )

        model = CatBoostClassifier(**params, cat_features=cat_features)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
        val_preds = model.predict_proba(X_val)[:, 1]
        # Константа оценивается только на train текущего фолда.
        constant_preds = np.full(len(y_val), y_train.mean())

        results.append(
            {
                "fold": f"Fold {fold} (Val: Block {val_block})",
                "train_blocks": str(train_blocks),
                "val_block": val_block,
                "train_start": train_data["match_date"].min(),
                "train_end": train_data["match_date"].max(),
                "val_start": val_data["match_date"].min(),
                "val_end": val_data["match_date"].max(),
                "train_size": len(X_train),
                "val_size": len(X_val),
                "train_matches": train_data["matchId"].nunique(),
                "val_matches": val_data["matchId"].nunique(),
                "best_iter": model.get_best_iteration(),  # индекс с нуля
                "tree_count": model.tree_count_,
                "log_loss": log_loss(y_val, val_preds),
                "roc_auc": roc_auc_score(y_val, val_preds),
                "pr_auc_ap": average_precision_score(y_val, val_preds),
                "brier_score": brier_score_loss(y_val, val_preds),
                "mean_pred_xg": val_preds.mean(),
                "actual_goal_rate": y_val.mean(),
                "calibration_bias": val_preds.mean() - y_val.mean(),
                "constant_log_loss": log_loss(y_val, constant_preds),
                "constant_brier_score": brier_score_loss(y_val, constant_preds),
            }
        )

        if on_fold_end is not None:
            on_fold_end(model, results[-1])

    cv_df = pd.DataFrame(results)
    metric_cols = [
        "log_loss",
        "roc_auc",
        "pr_auc_ap",
        "brier_score",
        "mean_pred_xg",
        "actual_goal_rate",
        "calibration_bias",
        "constant_log_loss",
        "constant_brier_score",
    ]
    summary = pd.DataFrame(
        [
            {"fold": "=== CV MEAN ===", **cv_df[metric_cols].mean().to_dict()},
            {"fold": "=== CV STD ===", **cv_df[metric_cols].std(ddof=1).to_dict()},
        ]
    )
    # Размеры выборок, даты и число деревьев имеют смысл только для фолдов.
    return pd.concat([cv_df, summary], ignore_index=True)
