"""Time-aware train/test splitting.

Each user's ratings are sorted by time and the most recent fraction is held
out. A random split would let the model "see the future": it would train on
ratings a user gave after the ones it is asked to predict, which inflates
offline scores well above what a live system achieves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    cutoffs: pd.Series  # userId -> timestamp of that user's first held-out rating


def temporal_user_split(
    ratings: pd.DataFrame, test_frac: float = 0.2, min_ratings: int = 10
) -> Split:
    """Hold out the latest ``test_frac`` of every user's ratings.

    Users with fewer than ``min_ratings`` ratings stay entirely in train.
    """
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")

    ordered = ratings.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    position = ordered.groupby("userId").cumcount().to_numpy()
    size = ordered.groupby("userId")["movieId"].transform("size").to_numpy()
    n_test = np.where(size >= min_ratings, np.maximum(1, np.round(size * test_frac)), 0)
    is_test = position >= (size - n_test)

    train = ordered[~is_test].reset_index(drop=True)
    test = ordered[is_test].reset_index(drop=True)
    cutoffs = test.groupby("userId")["timestamp"].min()
    return Split(train=train, test=test, cutoffs=cutoffs)


def tags_known_before(tags: pd.DataFrame, cutoffs: pd.Series) -> pd.DataFrame:
    """Drop tags a user applied at or after their own cutoff.

    A tag reveals that the user watched the movie, so a tag from the
    held-out period would leak test information into content features.
    """
    limit = tags["userId"].map(cutoffs)
    keep = limit.isna() | (tags["timestamp"] < limit)
    return tags[keep.to_numpy()].reset_index(drop=True)
