import pandas as pd
import pytest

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


def test_shots_df_is_valid(shots_df: pd.DataFrame) -> None:
    assert len(shots_df) == 120
    assert shots_df["id"].is_unique
    assert set(shots_df["time_block"]) == {0, 1, 2, 3, 4}
