import pandas as pd
import pytest

from cinematch.data import display_title, load
from cinematch.split import tags_known_before, temporal_user_split


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Matrix, The (1999)", "The Matrix (1999)"),
        ("American President, The (1995)", "The American President (1995)"),
        ("Few Good Men, A (1992)", "A Few Good Men (1992)"),
        ("Heat (1995)", "Heat (1995)"),
        ("Untitled", "Untitled"),
    ],
)
def test_display_title(raw, expected):
    assert display_title(raw) == expected


def test_load_reads_csvs(tmp_path, ml):
    ml.ratings.to_csv(tmp_path / "ratings.csv", index=False)
    ml.movies[["movieId", "title", "genres"]].to_csv(tmp_path / "movies.csv", index=False)
    ml.tags.to_csv(tmp_path / "tags.csv", index=False)
    loaded = load(tmp_path)
    assert len(loaded.ratings) == len(ml.ratings)
    assert loaded.movies.loc[20, "display_title"] == "The Love Story 21 (2001)"
    assert loaded.movies["year"].notna().all()


def test_load_explains_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load(tmp_path)


def test_split_holds_out_each_users_latest_ratings(ml):
    split = temporal_user_split(ml.ratings, test_frac=0.2, min_ratings=10)
    last_train = split.train.groupby("userId")["timestamp"].max()
    first_test = split.test.groupby("userId")["timestamp"].min()
    assert (first_test > last_train.loc[first_test.index]).all()
    assert len(split.train) + len(split.test) == len(ml.ratings)
    sizes = split.test.groupby("userId").size()
    assert (sizes == round(13 * 0.2)).all()


def test_split_keeps_light_users_in_train():
    ratings = pd.DataFrame(
        {"userId": [1] * 3, "movieId": [1, 2, 3], "rating": [4.0] * 3, "timestamp": [1, 2, 3]}
    )
    split = temporal_user_split(ratings, min_ratings=10)
    assert split.test.empty and len(split.train) == 3


def test_split_rejects_bad_fraction(ml):
    with pytest.raises(ValueError):
        temporal_user_split(ml.ratings, test_frac=1.5)


def test_tags_from_the_test_period_are_dropped():
    tags = pd.DataFrame(
        {
            "userId": [1, 1, 2],
            "movieId": [5, 6, 7],
            "tag": ["a", "b", "c"],
            "timestamp": [10, 30, 99],
        }
    )
    cutoffs = pd.Series({1: 20})
    kept = tags_known_before(tags, cutoffs)
    assert kept["movieId"].tolist() == [5, 7]
