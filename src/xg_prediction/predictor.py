from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier

from xg_prediction.config import (
    BASELINE_FEATURES,
    PROJECT_ROOT,
)

DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "baseline_catboost.cbm"


class XGPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.model = CatBoostClassifier()
        self.model.load_model(self.model_path)

    def predict_proba(self, features: dict[str, Any]) -> float:
        row = [features[name] for name in BASELINE_FEATURES]
        proba = self.model.predict_proba([row])
        return float(proba[0, 1])
