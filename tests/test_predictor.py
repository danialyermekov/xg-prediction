import re
from pathlib import Path

import pytest

from xg_prediction.predictor import XGPredictor


def test_missing_model_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.cbm"

    with pytest.raises(
        FileNotFoundError, match=re.escape(f"Model file not found: {missing}")
    ):
        XGPredictor(missing)
