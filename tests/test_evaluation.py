from collections.abc import Callable

import pandas as pd
import pytest

from xg_prediction.config import BASELINE_CAT_FEATURES, BASELINE_FEATURES
from xg_prediction.evaluation import evaluate_catboost

BODY_PARTS = ["left_foot", "right_foot", "head_body", "other"]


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


@pytest.mark.slow
def test_evaluate_returns_folds_and_summary(shots_df: pd.DataFrame) -> None:
    results = evaluate_catboost(
        shots_df,
        features=BASELINE_FEATURES,
        cat_features=BASELINE_CAT_FEATURES,
        model_params={"iterations": 10},
    )

    assert len(results) == 5
    assert list(results["val_block"].iloc[:3]) == [1.0, 2.0, 3.0]
    assert list(results["fold"].iloc[3:]) == ["=== CV MEAN ===", "=== CV STD ==="]


@pytest.mark.parametrize(
    ("features", "cat_features", "message"),
    [
        pytest.param(
            [*BASELINE_FEATURES, "is_goal"],
            [],
            "нельзя использовать",
            id="target_in_features",
        ),
        pytest.param(
            [*BASELINE_FEATURES, "split"],
            [],
            "нельзя использовать",
            id="split_in_features",
        ),
        pytest.param([], [], "непустой список", id="empty_features"),
        pytest.param(["x", "x"], [], "список уникальных", id="duplicate_features"),
        pytest.param(
            ["x", "y"], ["body_part"], "должны входить", id="cat_not_in_features"
        ),
    ],
)
def test_evaluate_rejects_invalid_features(
    shots_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_catboost(shots_df, features=features, cat_features=cat_features)


def set_invalid_target(df: pd.DataFrame) -> None:
    df.loc[0, "is_goal"] = 2


def duplicate_shot_id(df: pd.DataFrame) -> None:
    df.loc[1, "id"] = 0


def drop_train_block(df: pd.DataFrame) -> None:
    df.loc[df["time_block"].eq(3), "time_block"] = 2


def match_in_train_and_holdout(df: pd.DataFrame) -> None:
    df.loc[96, "matchId"] = 0


def empty_match_date(df: pd.DataFrame) -> None:
    df.loc[0, "match_date"] = pd.NaT


def day_in_two_blocks(df: pd.DataFrame) -> None:
    df.loc[24, "match_date"] = pd.Timestamp("2018-01-01")


def validation_before_train(df: pd.DataFrame) -> None:
    block_1 = df["time_block"].eq(1)
    df.loc[block_1, "match_date"] -= pd.Timedelta(days=60)


def match_in_two_blocks(df: pd.DataFrame) -> None:
    df.loc[24, "matchId"] = 0


def single_class_in_fold(df: pd.DataFrame) -> None:
    block_1 = df["time_block"].eq(1)
    df.loc[block_1, "is_goal"] = 0


@pytest.mark.parametrize(
    ("break_data", "message"),
    [
        pytest.param(set_invalid_target, "Target должен", id="target_not_binary"),
        pytest.param(
            duplicate_shot_id, "должны быть заполнены и уникальны", id="duplicate_id"
        ),
        pytest.param(
            drop_train_block, "ровно блоки 0, 1, 2, 3", id="missing_train_block"
        ),
        pytest.param(
            match_in_train_and_holdout,
            "пересекать train и holdout",
            id="train_holdout_intercept",
        ),
        pytest.param(empty_match_date, "не должна быть пустой", id="empty_match_date"),
        pytest.param(
            day_in_two_blocks,
            "пересекать временные блоки",
            id="nonunique_day_in_blocks",
        ),
        pytest.param(
            validation_before_train,
            "обучение должно предшествовать validation",
            id="validation_first",
        ),
        pytest.param(
            match_in_two_blocks,
            "пересекать временные блоки",
            id="match_duplicate",
        ),
        pytest.param(
            single_class_in_fold,
            "train и validation должны содержать оба класса",
            id="one_class",
        ),
    ],
)
def test_evaluate_rejects_invalid_data(
    shots_df: pd.DataFrame,
    break_data: Callable[[pd.DataFrame], None],
    message: str,
) -> None:
    break_data(shots_df)

    with pytest.raises(ValueError, match=message):
        evaluate_catboost(
            shots_df, features=BASELINE_FEATURES, cat_features=BASELINE_CAT_FEATURES
        )
