"""Global configuration for xG prediction experiments.

Contains fixed baseline features, categorical features, model parameters,
and standard path definitions.
"""

from pathlib import Path
from typing import Any

# 1. Системные пути
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SHOTS_DATASET_PATH = PROCESSED_DIR / "shots.parquet"

# 2. Целевая переменная
TARGET_COL: str = "is_goal"

# 3. Признаки базовой модели (Baseline)
BASELINE_FEATURES: list[str] = [
    "x",
    "y",
    "body_part",
    "is_penalty",
    "is_free_kick",
]

BASELINE_CAT_FEATURES: list[str] = [
    "body_part",
]

# 4. Фиксированные гиперпараметры базового CatBoost
BASELINE_PARAMS: dict[str, Any] = {
    "iterations": 5000,
    "learning_rate": 0.03,
    "depth": 5,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "early_stopping_rounds": 100,
    "random_seed": 42,
    "verbose": False,
    "use_best_model": True,
    "allow_writing_files": False,
}

# Локальный MLflow Tracking Server
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_NAME = "xg-prediction"
